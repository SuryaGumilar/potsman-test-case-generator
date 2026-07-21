"""
In-process job store.

Maps ``job_id`` (UUID str) → ``JobState``.

This implementation uses a plain Python dict + asyncio.Queue and therefore
only works correctly in a single-worker deployment. It is intentionally kept
simple; swap for a Redis-backed store when multi-worker support is required.
"""

from __future__ import annotations

import logging
import uuid
from typing import Iterator

from models.job import JobState, JobStatus

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level store (singleton pattern via module import)
# ---------------------------------------------------------------------------

_jobs: dict[str, JobState] = {}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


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
