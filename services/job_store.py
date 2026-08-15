"""
In-process job store.
Maps ``job_id`` (UUID str) → ``JobState``.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Iterator

from models.job import JobState, JobStatus

logger = logging.getLogger(__name__)

_jobs: dict[str, JobState] = {}

def create_job() -> tuple[str, JobState]:
    """
    Allocate a new job, register it, and return ``(job_id, state)``.

    The returned ``job_id`` is a random UUID4 string.
    """
    job_id = str(uuid.uuid4())
    state = JobState()
    _jobs[job_id] = state
    logger.debug("Job %s created.", job_id)
    return job_id, state


def get_job(job_id: str) -> JobState:
    """
    Return the ``JobState`` for *job_id*.

    Raises
    ------
    KeyError
        If the job does not exist.
    """
    if job_id not in _jobs:
        raise KeyError(f"Job '{job_id}' not found.")
    return _jobs[job_id]


def all_jobs() -> Iterator[tuple[str, JobState]]:
    """Yield ``(job_id, state)`` pairs — mainly useful for diagnostics."""
    yield from _jobs.items()


def remove_job(job_id: str) -> None:
    """
    Remove a completed or failed job from the store to free memory.

    Silent no-op if the job does not exist.
    """
    removed = _jobs.pop(job_id, None)
    if removed is not None:
        logger.debug("Job %s removed from store.", job_id)


def pending_count() -> int:
    return sum(1 for s in _jobs.values() if s.status == JobStatus.PENDING)


def running_count() -> int:
    return sum(1 for s in _jobs.values() if s.status == JobStatus.RUNNING)


def purge_stale_jobs(ttl_seconds: int) -> int:
    """
    Remove jobs that have been in a terminal state (``COMPLETE`` or
    ``FAILED``) for longer than *ttl_seconds*.

    Returns the number of jobs removed.

    This should be called periodically (e.g. every minute via an asyncio
    background task) to prevent unbounded memory growth.
    """
    terminal = {JobStatus.COMPLETE, JobStatus.FAILED}
    now = time.monotonic()
    stale = [
        job_id
        for job_id, state in list(_jobs.items())
        if state.status in terminal
        and (now - state.finished_at) > ttl_seconds
    ]
    for job_id in stale:
        _jobs.pop(job_id, None)
    if stale:
        logger.info(
            "Purged %d stale job(s) (TTL=%ds): %s",
            len(stale),
            ttl_seconds,
            ", ".join(stale),
        )
    return len(stale)
