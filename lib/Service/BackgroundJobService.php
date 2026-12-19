<?php

/*
 * Copyright (c) 2026 The Recognize contributors.
 * This file is licensed under the Affero General Public License version 3 or later. See the COPYING file.
 */
declare(strict_types=1);
namespace OCA\Recognize\Service;

use OCA\Recognize\AuditLog\AuditEventFactory;
use OCA\Recognize\AuditLog\Operation;
use OCA\Recognize\BackgroundJobs\ClusterFacesJob;
use OCA\Recognize\BackgroundJobs\SchedulerJob;
use OCA\Recognize\BackgroundJobs\StorageCrawlJob;
use OCA\Recognize\Constants;
use OCP\BackgroundJob\IJobList;
use OCP\EventDispatcher\IEventDispatcher;

/**
 * Removes and schedules the crawl jobs that feed recognize_pending. Rows already in
 * recognize_pending are left alone: the daemon owns them.
 */
final class BackgroundJobService {
	public function __construct(
		private IJobList $jobList,
		private IEventDispatcher $eventDispatcher,
	) {
	}

	public function clearAllJobs(): void {
		$this->removeAllJobs();
		$this->eventDispatcher->dispatchTyped(AuditEventFactory::create(
			Operation::QueuesCleared,
			'Removed all scheduled Recognize background jobs',
		));
	}

	public function scheduleRecrawl(): void {
		$this->removeAllJobs();
		$this->jobList->add(SchedulerJob::class);
		$this->eventDispatcher->dispatchTyped(AuditEventFactory::create(
			Operation::RecrawlScheduled,
			'Scheduled a Recognize recrawl of all files',
		));
	}

	private function removeAllJobs(): void {
		// TensorFlow-era jobs: the classes are gone, so they are removed by name.
		foreach (Constants::LEGACY_JOB_CLASSES as $legacy) {
			$this->jobList->remove($legacy);
		}
		$this->jobList->remove(ClusterFacesJob::class);
		$this->jobList->remove(SchedulerJob::class);
		$this->jobList->remove(StorageCrawlJob::class);
	}
}
