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
        self._claimed_at: dict[str, float] = {}

    def enqueue(self, queue_name: str, job_id: str, payload: dict[str, Any]) -> None:
        self._payloads[job_id] = payload
        self._queues[queue_name].append(job_id)

    def dequeue(self, queue_name: str) -> Optional[str]:
        if not self._queues[queue_name]:
            return None
        job_id = self._queues[queue_name].popleft()
        self._processing[queue_name].append(job_id)
        self._claimed_at[job_id] = time.time()
        return job_id

    def ack(self, queue_name: str, job_id: str) -> None:
        try:
            self._processing[queue_name].remove(job_id)
        except ValueError:
            pass
        self._claimed_at.pop(job_id, None)

    def remove(self, queue_name: str, job_id: str) -> None:
        try:
            self._queues[queue_name].remove(job_id)
        except ValueError:
            pass
        self.ack(queue_name, job_id)

    def requeue_stale(self, queue_name: str, max_age_seconds: float) -> list[str]:
        now = time.time()
        stale = [
            job_id
            for job_id in list(self._processing[queue_name])
            if now - self._claimed_at.get(job_id, now) >= max_age_seconds
        ]
        for job_id in stale:
            self.ack(queue_name, job_id)
            self._queues[queue_name].appendleft(job_id)
        return stale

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
        job_id = self._client.rpoplpush(
            f"audiomesh:queue:{queue_name}",
            f"audiomesh:processing:{queue_name}",
        )
        if job_id:
            self._client.hset("audiomesh:claims", job_id, str(time.time()))
        return job_id

    def ack(self, queue_name: str, job_id: str) -> None:
        self._client.lrem(f"audiomesh:processing:{queue_name}", 1, job_id)
        self._client.hdel("audiomesh:claims", job_id)

    def remove(self, queue_name: str, job_id: str) -> None:
        self._client.lrem(f"audiomesh:queue:{queue_name}", 0, job_id)
        self.ack(queue_name, job_id)

    def requeue_stale(self, queue_name: str, max_age_seconds: float) -> list[str]:
        now = time.time()
        stale: list[str] = []
        for job_id in self._client.lrange(f"audiomesh:processing:{queue_name}", 0, -1):
            claimed = self._client.hget("audiomesh:claims", job_id)
            claimed_at = float(claimed) if claimed else 0.0
            if now - claimed_at >= max_age_seconds:
                self.ack(queue_name, job_id)
                self._client.lpush(f"audiomesh:queue:{queue_name}", job_id)
                stale.append(job_id)
        return stale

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
