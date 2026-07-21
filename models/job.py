"""
Job-tracking models for the SSE-based status notification system.

StatusEvent  – the JSON payload streamed to the frontend for every SSE event.
JobStatus    – lifecycle states a job moves through.
JobState     – runtime state held in the in-process job store.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class EventType(str, Enum):
    """Every distinct event type the pipeline can emit."""

    # Pipeline-phase events
    STEP_STARTED = "step_started"
    STEP_DONE = "step_done"

    # Per-endpoint LLM events
    ENDPOINT_STARTED = "endpoint_started"
    ENDPOINT_RETRYING = "endpoint_retrying"
    ENDPOINT_DONE = "endpoint_done"
    ENDPOINT_SKIPPED = "endpoint_skipped"

    # Terminal events
    FATAL_ERROR = "fatal_error"
    COMPLETE = "complete"


class PipelineStep(str, Enum):
    """Named phases of the generation pipeline."""

    PARSE_FILE = "parse_file"
    VALIDATE = "validate"
    PARSE_SPEC = "parse_spec"
    SORT = "sort"
    ENVIRONMENT = "environment"
    LLM_LOOP = "llm_loop"
    BUILD_COLLECTION = "build_collection"
    PACKAGE = "package"


class JobStatus(str, Enum):
    """High-level lifecycle state of a job."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# SSE event envelope
# ---------------------------------------------------------------------------


class Progress(BaseModel):
    """Optional progress counter attached to LLM-loop events."""

    current: int = Field(..., ge=0, description="Endpoints processed so far.")
    total: int = Field(..., ge=1, description="Total endpoints to process.")


class StatusEvent(BaseModel):
    """
    JSON payload emitted for every Server-Sent Event.

    The frontend should key on ``event`` to decide how to display the update.
    """

    event: EventType = Field(..., description="Type of status event.")
    step: PipelineStep | None = Field(
        default=None,
        description="Pipeline phase this event belongs to, if applicable.",
    )
    detail: str | None = Field(
        default=None,
        description="Human-readable detail message.",
    )
    progress: Progress | None = Field(
        default=None,
        description="Filled only during the LLM loop to show per-endpoint progress.",
    )
    download_url: str | None = Field(
        default=None,
        description="Relative download URL; only present on 'complete' events.",
    )
    extra: dict[str, Any] | None = Field(
        default=None,
        description="Additional structured data for specific event types.",
    )
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO-8601 UTC timestamp of when this event was emitted.",
    )

    # ------------------------------------------------------------------
    # Convenience factory methods
    # ------------------------------------------------------------------

    @classmethod
    def step_started(cls, step: PipelineStep, detail: str | None = None) -> "StatusEvent":
        return cls(event=EventType.STEP_STARTED, step=step, detail=detail)

    @classmethod
    def step_done(cls, step: PipelineStep, detail: str | None = None) -> "StatusEvent":
        return cls(event=EventType.STEP_DONE, step=step, detail=detail)

    @classmethod
    def endpoint_started(
        cls,
        method: str,
        path: str,
        current: int,
        total: int,
        attempt: int = 1,
    ) -> "StatusEvent":
        return cls(
            event=EventType.ENDPOINT_STARTED,
            step=PipelineStep.LLM_LOOP,
            detail=f"{method.upper()} {path}",
            progress=Progress(current=current, total=total),
            extra={"attempt": attempt},
        )

    @classmethod
    def endpoint_retrying(
        cls,
        method: str,
        path: str,
        current: int,
        total: int,
        attempt: int,
        reason: str,
    ) -> "StatusEvent":
        return cls(
            event=EventType.ENDPOINT_RETRYING,
            step=PipelineStep.LLM_LOOP,
            detail=f"Retrying {method.upper()} {path} (attempt {attempt}): {reason}",
            progress=Progress(current=current, total=total),
            extra={"attempt": attempt},
        )

    @classmethod
    def endpoint_done(
        cls,
        method: str,
        path: str,
        current: int,
        total: int,
    ) -> "StatusEvent":
        return cls(
            event=EventType.ENDPOINT_DONE,
            step=PipelineStep.LLM_LOOP,
            detail=f"{method.upper()} {path}",
            progress=Progress(current=current, total=total),
        )

    @classmethod
    def endpoint_skipped(
        cls,
        method: str,
        path: str,
        current: int,
        total: int,
        reason: str,
    ) -> "StatusEvent":
        return cls(
            event=EventType.ENDPOINT_SKIPPED,
            step=PipelineStep.LLM_LOOP,
            detail=f"Skipped {method.upper()} {path}: {reason}",
            progress=Progress(current=current, total=total),
        )

    @classmethod
    def fatal_error(cls, detail: str, step: PipelineStep | None = None) -> "StatusEvent":
        return cls(event=EventType.FATAL_ERROR, step=step, detail=detail)

    @classmethod
    def complete(cls, job_id: str, detail: str | None = None) -> "StatusEvent":
        return cls(
            event=EventType.COMPLETE,
            detail=detail,
            download_url=f"/api/v1/generate-tests/{job_id}/download",
        )


# ---------------------------------------------------------------------------
# In-process job state
# ---------------------------------------------------------------------------

_SENTINEL = object()  # placed in the queue to signal stream end


class JobState:
    """
    Mutable runtime state for a single generation job.

    Holds the asyncio Queue used to pipe events from the background pipeline
    task to the SSE streaming endpoint, plus the finished ZIP bytes once the
    job completes.
    """

    def __init__(self) -> None:
        self.status: JobStatus = JobStatus.PENDING
        # Events are pushed here by the pipeline and consumed by the SSE endpoint.
        self.queue: asyncio.Queue[StatusEvent | object] = asyncio.Queue()
        # Written once the job finishes successfully.
        self.zip_bytes: bytes | None = None
        self.zip_filename: str | None = None
        # Written on failure.
        self.error: str | None = None

    # ------------------------------------------------------------------
    # Helpers called by the pipeline background task
    # ------------------------------------------------------------------

    async def push(self, event: StatusEvent) -> None:
        """Enqueue an event for the SSE consumer."""
        await self.queue.put(event)

    async def finish_ok(self, zip_bytes: bytes, zip_filename: str, job_id: str) -> None:
        """Mark job successful and signal stream end."""
        self.zip_bytes = zip_bytes
        self.zip_filename = zip_filename
        self.status = JobStatus.COMPLETE
        await self.push(StatusEvent.complete(job_id))
        await self.queue.put(_SENTINEL)

    async def finish_error(self, detail: str, step: PipelineStep | None = None) -> None:
        """Mark job failed and signal stream end."""
        self.error = detail
        self.status = JobStatus.FAILED
        await self.push(StatusEvent.fatal_error(detail, step=step))
        await self.queue.put(_SENTINEL)

    # ------------------------------------------------------------------
    # Helper called by the SSE consumer
    # ------------------------------------------------------------------

    def is_sentinel(self, item: object) -> bool:
        return item is _SENTINEL
