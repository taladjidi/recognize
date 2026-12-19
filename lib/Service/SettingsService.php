<?php

declare(strict_types=1);

/*
 * Copyright (c) 2022 The Recognize contributors.
 * This file is licensed under the Affero General Public License version 3 or later. See the COPYING file.
 */

namespace OCA\Recognize\Service;

use OCA\Recognize\AuditLog\AuditEventFactory;
use OCA\Recognize\AuditLog\Operation;
use OCA\Recognize\BackgroundJobs\SchedulerJob;
use OCA\Recognize\Constants;
use OCA\Recognize\Exception\Exception;
use OCP\AppFramework\Services\IAppConfig;
use OCP\BackgroundJob\IJobList;
use OCP\DB\Exception as DBException;
use OCP\EventDispatcher\IEventDispatcher;
use OCP\IDBConnection;

final class SettingsService {
	/** @var array<string,string>  */
	private const DEFAULTS = [
		'geo.enabled' => 'false',
		'imagenet.enabled' => 'false',
		'landmarks.enabled' => 'false',
		'faces.enabled' => 'false',
		'musicnn.enabled' => 'false',
		'movinet.enabled' => 'false',
		'clusterFaces.status' => 'null',
		'faces.status' => 'null',
		'imagenet.status' => 'null',
		'landmarks.status' => 'null',
		'movinet.status' => 'null',
		'musicnn.status' => 'null',
		'clusterFaces.lastRun' => '0',
		'faces.lastFile' => '0',
		'imagenet.lastFile' => '0',
		'landmarks.lastFile' => '0',
		'movinet.lastFile' => '0',
		'musicnn.lastFile' => '0',
		'faces.batchSize' => '500',
		'imagenet.batchSize' => '100',
		'landmarks.batchSize' => '100',
		'movinet.batchSize' => '20',
		'musicnn.batchSize' => '100',
		'ffmpeg_binary' => '',
		'imagenet.model' => 'auto',
	];

	/**
	 * Stored lazily since Version011000002Date20260129094821, which converts exactly these keys:
	 * every PHP reader must pass lazy: true. Keys this fork no longer uses stay listed so the
	 * migration still converts them.
	 */
	public const LAZY_SETTINGS = [
		'tensorflow.purejs',
		'node_binary',
		'nice_binary',
		'nice_value',
		'ffmpeg_binary',
		'clusterFaces.status',
		'faces.status',
		'imagenet.status',
		'landmarks.status',
		'movinet.status',
		'musicnn.status',
		'faces.lastFile',
		'imagenet.lastFile',
		'landmarks.lastFile',
		'movinet.lastFile',
		'musicnn.lastFile',
		'clusterFaces.lastRun',
		'faces.batchSize',
		'imagenet.batchSize',
		'landmarks.batchSize',
		'movinet.batchSize',
		'musicnn.batchSize',
		'concurrency.enabled',
		'clusterFaces.concurrency',
	];

	/**
	 * Progress state, not configuration: changes are not audit-logged
	 */
	private const STATE_SETTINGS = [
		'clusterFaces.status',
		'faces.status',
		'imagenet.status',
		'landmarks.status',
		'movinet.status',
		'musicnn.status',
		'clusterFaces.lastRun',
		'faces.lastFile',
		'imagenet.lastFile',
		'landmarks.lastFile',
		'movinet.lastFile',
		'musicnn.lastFile',
	];

	private IAppConfig $config;
	private IJobList $jobList;
	private IEventDispatcher $eventDispatcher;
	private IDBConnection $db;

	public function __construct(IAppConfig $config, IJobList $jobList, IEventDispatcher $eventDispatcher, IDBConnection $db) {
		$this->config = $config;
		$this->jobList = $jobList;
		$this->eventDispatcher = $eventDispatcher;
		$this->db = $db;
	}

	/**
	 * @param string $key
	 * @return string
	 */
	public function getSetting(string $key): string {
		return $this->config->getAppValueString($key, self::DEFAULTS[$key], lazy: in_array($key, self::LAZY_SETTINGS, true));
	}

	/**
	 * Dimensionality of the most recently stored face embedding, or null if there are no face detections.
	 * The daemon stores 512; detections left over from upstream's face model have 128 and cannot be clustered with them.
	 */
	public function getFaceEmbeddingDimensions(): ?int {
		try {
			$qb = $this->db->getQueryBuilder();
			$qb->select('face_vector')
				->from('recognize_face_detections')
				->orderBy('id', 'DESC')
				->setMaxResults(1);
			$result = $qb->executeQuery();
			/** @var string|false|null $vector */
			$vector = $result->fetchOne();
			$result->closeCursor();
		} catch (DBException $e) {
			return null;
		}
		if (!is_string($vector) || $vector === '') {
			return null;
		}
		try {
			/** @var array|string|int|float|bool|null $decoded */
			$decoded = json_decode($vector, true, 512, JSON_THROW_ON_ERROR);
		} catch (\JsonException $e) {
			return null;
		}
		return is_array($decoded) ? count($decoded) : null;
	}

	/**
	 * @param string $key
	 * @param string $value
	 * @return void
	 * @throws \OCA\Recognize\Exception\Exception
	 */
	public function setSetting(string $key, string $value): void {
		if (!array_key_exists($key, self::DEFAULTS)) {
			throw new Exception('Unknown settings key '.$key);
		}
		$isConfiguration = !in_array($key, self::STATE_SETTINGS, true);
		$oldValue = $isConfiguration ? $this->getSetting($key) : null;
		if ($value === 'true' && $this->config->getAppValueString($key, 'false') === 'false') {
			// Additional model enabled: Schedule new crawl run for the affected mime types
			switch ($key) {
				case Constants::MODEL_FACES . '.enabled':
					$this->jobList->add(SchedulerJob::class, ['models' => [Constants::MODEL_FACES]]);
					break;
				case Constants::MODEL_IMAGENET . '.enabled':
					$this->jobList->add(SchedulerJob::class, ['models' => [Constants::MODEL_IMAGENET]]);
					break;
				case Constants::MODEL_LANDMARKS . '.enabled':
					$this->jobList->add(SchedulerJob::class, ['models' => [Constants::MODEL_LANDMARKS]]);
					break;
				case Constants::MODEL_MOVINET . '.enabled':
					$this->jobList->add(SchedulerJob::class, ['models' => [Constants::MODEL_MOVINET]]);
					break;
				case Constants::MODEL_MUSICNN . '.enabled':
					$this->jobList->add(SchedulerJob::class, ['models' => [Constants::MODEL_MUSICNN]]);
					break;
				default:
					break;
			}
		}
		$this->config->setAppValueString($key, $value, lazy: in_array($key, self::LAZY_SETTINGS, true));

		// The admin UI saves all settings at once, so only actual changes are logged
		if ($isConfiguration && $oldValue !== $value) {
			$this->eventDispatcher->dispatchTyped(AuditEventFactory::create(
				Operation::SettingChanged,
				'Recognize setting "%s" was changed to "%s"',
				['key' => $key, 'value' => $value, 'oldValue' => $oldValue],
			));
		}
	}

	/**
	 * @return array
	 */
	public function getAll(): array {
		$settings = [];
		foreach (array_keys(self::DEFAULTS) as $key) {
			$settings[$key] = $this->getSetting($key);
		}
		return $settings;
	}
}
