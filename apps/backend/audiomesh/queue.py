"""Redis-backed job queue with retries, dead-letter, and an in-memory fallback."""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict, deque
from typing import Any, Optional


class InMemoryQueue:
    def __init__(self) -> None:
        self._queues: dict[str, deque[str]] = defaultdict(deque)
        self._dead: dict[str, list[str]] = defaultdict(list)
        self._payloads: dict[str, dict[str, Any]] = {}

    def enqueue(self, queue_name: str, job_id: str, payload: dict[str, Any]) -> None:
        self._payloads[job_id] = payload
        self._queues[queue_name].append(job_id)

    def dequeue(self, queue_name: str) -> Optional[str]:
        if not self._queues[queue_name]:
            return None
        return self._queues[queue_name].popleft()

    def dead_letter(self, queue_name: str, job_id: str) -> None:
        self._dead[queue_name].append(job_id)

    def depth(self, queue_name: str) -> int:
        return len(self._queues[queue_name])


class RedisQueue:
    def __init__(self, url: str) -> None:
        import redis

        self._client = redis.Redis.from_url(url, decode_responses=True)

    def enqueue(self, queue_name: str, job_id: str, payload: dict[str, Any]) -> None:
        self._client.hset("audiomesh:jobs", job_id, json.dumps(payload))
        self._client.rpush(f"audiomesh:queue:{queue_name}", job_id)

    def dequeue(self, queue_name: str) -> Optional[str]:
        return self._client.lpop(f"audiomesh:queue:{queue_name}")

    def dead_letter(self, queue_name: str, job_id: str) -> None:
        self._client.rpush(f"audiomesh:dlq:{queue_name}", job_id)

    def depth(self, queue_name: str) -> int:
        return int(self._client.llen(f"audiomesh:queue:{queue_name}"))


def get_queue():
    url = os.getenv("REDIS_URL", "").strip()
    if url:
        try:
            queue = RedisQueue(url)
            queue._client.ping()
            return queue
        except Exception:
            pass
    return InMemoryQueue()


QUEUE = get_queue()
MAX_ATTEMPTS = int(os.getenv("JOB_MAX_ATTEMPTS", "3"))
RETRY_BACKOFF_SECONDS = float(os.getenv("JOB_RETRY_BACKOFF_SECONDS", "0"))


def retry_or_dead_letter(queue_name: str, job_id: str, payload: dict[str, Any], attempts: int) -> str:
    if attempts < MAX_ATTEMPTS:
        if RETRY_BACKOFF_SECONDS:
            time.sleep(RETRY_BACKOFF_SECONDS)
        QUEUE.enqueue(queue_name, job_id, payload)
        return "queued"
    QUEUE.dead_letter(queue_name, job_id)
    return "failed"
