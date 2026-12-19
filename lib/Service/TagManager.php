<?php

/*
 * Copyright (c) 2022 The Recognize contributors.
 * This file is licensed under the Affero General Public License version 3 or later. See the COPYING file.
 */
declare(strict_types=1);
namespace OCA\Recognize\Service;

use OCA\Recognize\AuditLog\AuditEventFactory;
use OCA\Recognize\AuditLog\Operation;
use OCP\EventDispatcher\IEventDispatcher;
use OCP\IUser;
use OCP\SystemTag\ISystemTag;
use OCP\SystemTag\ISystemTagManager;
use OCP\SystemTag\ISystemTagObjectMapper;
use OCP\SystemTag\TagNotFoundException;

final class TagManager {
	public const RECOGNIZED_TAG = 'Tagged by recognize v3.0.0';

	private ISystemTagManager $tagManager;
	private ISystemTagObjectMapper $objectMapper;
	private IEventDispatcher $eventDispatcher;

	public function __construct(ISystemTagManager $systemTagManager, ISystemTagObjectMapper $objectMapper, IEventDispatcher $eventDispatcher) {
		$this->tagManager = $systemTagManager;
		$this->objectMapper = $objectMapper;
		$this->eventDispatcher = $eventDispatcher;
	}

	/**
	 * @param string $name
	 * @return \OCP\SystemTag\ISystemTag
	 */
	/**
	 * @param IUser|null $creator user to create a missing tag as. Nextcloud 34
	 *                            refuses createTag() without a user outside the CLI
	 *                            (TagCreationForbiddenException), which is every
	 *                            daemon results request.
	 */
	public function getTag(string $name, ?IUser $creator = null) : ISystemTag {
		try {
			$tag = $this->tagManager->getTag($name, true, true);
		} catch (TagNotFoundException $e) {
			$tag = $this->tagManager->createTag($name, true, true, $creator);
		}
		return $tag;
	}

	/**
	 * @return \OCP\SystemTag\ISystemTag
	 */
	public function getProcessedTag(?IUser $creator = null): ISystemTag {
		try {
			$tag = $this->tagManager->getTag(self::RECOGNIZED_TAG, false, false);
		} catch (TagNotFoundException $e) {
			$tag = $this->tagManager->createTag(self::RECOGNIZED_TAG, false, false, $creator);
		}
		return $tag;
	}

	/**
	 * @param int $fileId
	 * @param string $name
	 * @param string $oldName
	 * @return void
	 */
	public function assignFace(int $fileId, string $name, string $oldName = '') {
		if ($oldName) {
			$this->getTag($oldName);
			$this->objectMapper->unassignTags((string)$fileId, 'files', [$this->getTag($oldName)->getId()]);
		}
		$this->assignTags($fileId, [$name]);
	}

	/**
	 * @param int $fileId
	 * @param array<string> $tags
	 * @return void
	 */
	public function assignTags(int $fileId, array $tags, ?IUser $creator = null): void {
		$tags = array_map(function ($tag) use ($creator) : string {
			return $this->getTag($tag, $creator)->getId();
		}, $tags);
		$tags[] = $this->getProcessedTag($creator)->getId();
		/** @var array<string, string[]> $tagsByFile */
		$tagsByFile = $this->objectMapper->getTagIdsForObjects([(string)$fileId], 'files');
		$oldTags = $tagsByFile[(string) $fileId];
		$this->objectMapper->assignTags((string)$fileId, 'files', array_values(array_unique(array_merge($tags, $oldTags))));
	}

	/**
	 * @param array $fileIds
	 * @return array<array-key, array<array-key,ISystemTag>>
	 */
	public function getTagsForFiles(array $fileIds): array {
		/** @var array<string, string[]> $tagsByFile */
		$tagsByFile = $this->objectMapper->getTagIdsForObjects($fileIds, 'files');
		return array_map(function ($tags) : array {
			return $this->tagManager->getTagsByIds($tags);
		}, $tagsByFile);
	}

	/**
	 * @return array<string>
	 */
	public function findClassifiedFiles(): array {
		return $this->objectMapper->getObjectIdsForTags($this->getProcessedTag()->getId(), 'files');
	}

	/**
	 * @return array
	 */
	public function findMissedClassifications(): array {
		$classified = $this->findClassifiedFiles();
		$classifiedChunks = array_chunk($classified, 999, true);
		$missed = [];
		$processedId = $this->getProcessedTag()->getId();
		foreach ($classifiedChunks as $classifiedChunk) {
			/** @var array<string,string[]> $tagIdsByFile */
			$tagIdsByFile = $this->objectMapper->getTagIdsForObjects(array_values($classifiedChunk), 'files');
			$missedChunk = array_keys(array_filter($tagIdsByFile, function ($tags) use ($processedId) : bool {
				return count($tags) === 1 && $tags[0] !== $processedId;
			}));
			$missed = array_merge($missed, $missedChunk);
		}
		return $missed;
	}

	/**
	 * @return void
	 * @throws \JsonException
	 */
	public function resetClassifications(): void {
		$tags = $this->getClassifierTags();
		$tags[] = $this->getProcessedTag();
		$tagIds = array_map(static fn (ISystemTag $tag) => $tag->getId(), $tags);
		$fileIds = $this->findClassifiedFiles();
		foreach ($fileIds as $id) {
			$this->objectMapper->unassignTags($id, 'files', $tagIds);
		}
		if (count($fileIds) > 0) {
			$this->eventDispatcher->dispatchTyped(AuditEventFactory::create(
				Operation::ClassificationsReset,
				'Removed Recognize classification tags from %s files',
				['fileCount' => count($fileIds)],
			));
		}
	}

	/**
	 * Existing system tags named like an image classifier label (src/things.json).
	 *
	 * @return list<ISystemTag>
	 * @throws \JsonException
	 */
	private function getClassifierTags(): array {
		$json = file_get_contents(__DIR__.'/../../src/things.json');
		/** @var string[] $things */
		$things = json_decode($json, true, 512, JSON_THROW_ON_ERROR | JSON_OBJECT_AS_ARRAY);
		$tags = [];
		foreach ($things as $tagName) {
			try {
				$tags[] = $this->tagManager->getTag($tagName, true, true);
			} catch (TagNotFoundException $e) {
				// noop
			}
		}
		return $tags;
	}

	/**
	 * Delete recognize's empty tags, never the users' or other apps' own.
	 *
	 * shortcut: only the image labels in things.json; empty landmark, music and video tags stay. Upgrade by listing those label files too.
	 *
	 * @throws \JsonException
	 */
	public function removeEmptyTags(): void {
		$deletedTagIds = [];
		foreach ($this->getClassifierTags() as $tag) {
			$files = $this->objectMapper->getObjectIdsForTags($tag->getId(), 'files', 1);
			if (empty($files)) {
				$this->tagManager->deleteTags($tag->getId());
				$deletedTagIds[] = $tag->getId();
			}
		}
		$this->logDeletedTags(Operation::EmptyTagsDeleted, 'Deleted %s empty system tags', $deletedTagIds);
	}

	public function removeTags(array $tagNames) :void {
		$tags = $this->tagManager->getAllTags();
		$deletedTagIds = [];
		foreach ($tags as $tag) {
			if (in_array($tag->getName(), $tagNames)) {
				$this->tagManager->deleteTags($tag->getId());
				$deletedTagIds[] = $tag->getId();
			}
		}
		$this->logDeletedTags(Operation::LegacyTagsDeleted, 'Deleted %s legacy Recognize system tags', $deletedTagIds);
	}

	/**
	 * @param list<string> $tagIds
	 */
	private function logDeletedTags(Operation $operation, string $message, array $tagIds): void {
		if (count($tagIds) === 0) {
			return;
		}
		$this->eventDispatcher->dispatchTyped(AuditEventFactory::create(
			$operation,
			$message,
			['count' => count($tagIds), 'tagIds' => $tagIds],
		));
	}
}
