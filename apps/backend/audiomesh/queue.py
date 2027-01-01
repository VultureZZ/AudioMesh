"""Redis-backed job queue with durable claims, retries, and dead-lettering."""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict, deque
from typing import Any, Optional


class InMemoryQueue:
    def __init__(self) -> None:
        self._queues: dict[str, deque[str]] = defaultdict(deque)
        self._processing: dict[str, deque[str]] = defaultdict(deque)
        self._dead: dict[str, list[str]] = defaultdict(list)
        self._payloads: dict[str, dict[str, Any]] = {}

    def enqueue(self, queue_name: str, job_id: str, payload: dict[str, Any]) -> None:
        self._payloads[job_id] = payload
        self._queues[queue_name].append(job_id)

    def dequeue(self, queue_name: str) -> Optional[str]:
        if not self._queues[queue_name]:
            return None
        job_id = self._queues[queue_name].popleft()
        self._processing[queue_name].append(job_id)
        return job_id

    def ack(self, queue_name: str, job_id: str) -> None:
        try:
            self._processing[queue_name].remove(job_id)
        except ValueError:
            pass

    def dead_letter(self, queue_name: str, job_id: str) -> None:
        self.ack(queue_name, job_id)
        self._dead[queue_name].append(job_id)

    def depth(self, queue_name: str) -> int:
        return len(self._queues[queue_name])

    def ping(self) -> bool:
        return True


class RedisQueue:
    def __init__(self, url: str) -> None:
        import redis

        self._client = redis.Redis.from_url(url, decode_responses=True)

    def enqueue(self, queue_name: str, job_id: str, payload: dict[str, Any]) -> None:
        self._client.hset("audiomesh:jobs", job_id, json.dumps(payload))
        self._client.rpush(f"audiomesh:queue:{queue_name}", job_id)

    def dequeue(self, queue_name: str) -> Optional[str]:
        return self._client.brpoplpush(
            f"audiomesh:queue:{queue_name}",
            f"audiomesh:processing:{queue_name}",
            timeout=1,
        )

    def ack(self, queue_name: str, job_id: str) -> None:
        self._client.lrem(f"audiomesh:processing:{queue_name}", 1, job_id)

    def dead_letter(self, queue_name: str, job_id: str) -> None:
        self.ack(queue_name, job_id)
        self._client.rpush(f"audiomesh:dlq:{queue_name}", job_id)

    def depth(self, queue_name: str) -> int:
        return int(self._client.llen(f"audiomesh:queue:{queue_name}"))

    def ping(self) -> bool:
        return bool(self._client.ping())


def get_queue():
    url = os.getenv("REDIS_URL", "").strip()
    if not url:
        if os.getenv("AUDIOMESH_REQUIRE_REDIS", "").strip().lower() in {"1", "true", "yes"}:
            raise RuntimeError("REDIS_URL is required")
        return InMemoryQueue()
    queue = RedisQueue(url)
    queue.ping()
    return queue


QUEUE = None
MAX_ATTEMPTS = int(os.getenv("JOB_MAX_ATTEMPTS", "3"))
RETRY_BACKOFF_SECONDS = float(os.getenv("JOB_RETRY_BACKOFF_SECONDS", "1"))


def current_queue():
    global QUEUE
    if QUEUE is None:
        QUEUE = get_queue()
    return QUEUE


def retry_or_dead_letter(queue_name: str, job_id: str, payload: dict[str, Any], attempts: int) -> str:
    queue = current_queue()
    queue.ack(queue_name, job_id)
    if attempts < MAX_ATTEMPTS:
        if RETRY_BACKOFF_SECONDS:
            time.sleep(RETRY_BACKOFF_SECONDS)
        queue.enqueue(queue_name, job_id, payload)
        return "queued"
    queue.dead_letter(queue_name, job_id)
    return "failed"
