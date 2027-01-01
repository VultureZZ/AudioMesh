"""Consume queued jobs outside the API event loop."""

from __future__ import annotations

import time

from .job_service import JOB_TYPES, process_next, requeue_abandoned_claims


def main() -> None:
    while True:
        requeue_abandoned_claims()
        ran = False
        for job_type in JOB_TYPES:
            if process_next(job_type):
                ran = True
        if not ran:
            time.sleep(0.2)


if __name__ == "__main__":
    main()
