"""Single-slot background job controller with cooperative cancellation."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
import math
import threading
from typing import Any

from oar.render import RenderCancelled


class JobState(str, Enum):
    """Lifecycle states for a background restoration or export job."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


_ACTIVE_STATES = frozenset({JobState.QUEUED, JobState.RUNNING})
_RECOVERABLE_ERRORS = (OSError, ValueError, FileNotFoundError)


@dataclass(frozen=True)
class JobStatus:
    """Immutable snapshot of a job's current or terminal state."""

    job_id: str
    state: JobState
    stage: str = ""
    progress: float = 0.0
    message: str = ""
    recoverable: bool = False
    error: str | None = None
    provider: str | None = None
    result: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.state, JobState):
            object.__setattr__(self, "state", JobState(self.state))
        try:
            raw_progress = float(self.progress)
        except (TypeError, ValueError):
            raw_progress = 0.0
        if not math.isfinite(raw_progress):
            raw_progress = 0.0
        clamped = max(0.0, min(1.0, raw_progress))
        object.__setattr__(self, "progress", clamped)


class JobController:
    """Runs at most one background worker thread at a time with cooperative cancellation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counter = 0
        self._status: JobStatus | None = None
        self._active_job_id: str | None = None
        self._cancel_event: threading.Event | None = None
        self._thread: threading.Thread | None = None

    @property
    def status(self) -> JobStatus | None:
        """Return the latest JobStatus snapshot, or None if no job has been submitted."""
        with self._lock:
            return self._status

    def submit(
        self,
        fn: Callable[[Callable[[dict[str, Any]], None], Callable[[], bool]], Any],
        *,
        on_event: Callable[[JobStatus], None] | None = None,
    ) -> str:
        """Submit a job to run on a single daemon worker thread.

        Raises RuntimeError if another job is currently queued or running.
        """
        with self._lock:
            if self._status is not None and self._status.state in _ACTIVE_STATES:
                raise RuntimeError("A job is already running.")

            self._counter += 1
            job_id = f"job-{self._counter}"
            cancel_event = threading.Event()
            queued_status = JobStatus(job_id=job_id, state=JobState.QUEUED)

            self._status = queued_status
            self._active_job_id = job_id
            self._cancel_event = cancel_event

            thread = threading.Thread(
                target=self._run_worker,
                args=(job_id, fn, cancel_event, on_event),
                name=f"oar-{job_id}",
                daemon=True,
            )
            self._thread = thread

        if on_event is not None:
            on_event(queued_status)

        thread.start()
        return job_id

    def cancel(self, job_id: str | None = None) -> bool:
        """Request cooperative cancellation of the active job.

        Returns True if an active matching job was signaled, False otherwise.
        """
        with self._lock:
            if self._status is None or self._status.state not in _ACTIVE_STATES:
                return False
            if job_id is not None and self._active_job_id != job_id:
                return False
            if self._cancel_event is None:
                return False
            self._cancel_event.set()
            return True

    def wait(self, timeout: float | None = None) -> JobStatus | None:
        """Wait for the current worker thread to finish and return the latest JobStatus."""
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)
        return self.status

    def _run_worker(
        self,
        job_id: str,
        fn: Callable[[Callable[[dict[str, Any]], None], Callable[[], bool]], Any],
        cancel_event: threading.Event,
        on_event: Callable[[JobStatus], None] | None,
    ) -> None:
        stage = ""
        progress = 0.0
        message = ""
        provider: str | None = None

        def _publish(new_status: JobStatus) -> None:
            with self._lock:
                self._status = new_status
            if on_event is not None:
                on_event(new_status)

        def emit_progress(event: dict[str, Any]) -> None:
            nonlocal stage, progress, message, provider
            if not isinstance(event, Mapping):
                return
            if "stage" in event and event["stage"] is not None:
                stage = str(event["stage"])
            if "progress" in event and event["progress"] is not None:
                progress = float(event["progress"])
            if "message" in event and event["message"] is not None:
                message = str(event["message"])
            if "provider" in event:
                raw_provider = event["provider"]
                provider = None if raw_provider is None else str(raw_provider)

            if cancel_event.is_set():
                return

            _publish(
                JobStatus(
                    job_id=job_id,
                    state=JobState.RUNNING,
                    stage=stage,
                    progress=progress,
                    message=message,
                    provider=provider,
                )
            )

        if cancel_event.is_set():
            _publish(
                JobStatus(
                    job_id=job_id,
                    state=JobState.CANCELLED,
                    stage=stage,
                    progress=progress,
                    message=message,
                    provider=provider,
                    result=None,
                )
            )
            return

        _publish(
            JobStatus(
                job_id=job_id,
                state=JobState.RUNNING,
                stage=stage,
                progress=progress,
                message=message,
                provider=provider,
            )
        )

        try:
            value = fn(emit_progress, cancel_event.is_set)
        except RenderCancelled:
            _publish(
                JobStatus(
                    job_id=job_id,
                    state=JobState.CANCELLED,
                    stage=stage,
                    progress=progress,
                    message=message,
                    provider=provider,
                    result=None,
                )
            )
            return
        except Exception as exc:
            _publish(
                JobStatus(
                    job_id=job_id,
                    state=JobState.FAILED,
                    stage=stage,
                    progress=progress,
                    message=message,
                    recoverable=isinstance(exc, _RECOVERABLE_ERRORS),
                    error=str(exc),
                    provider=provider,
                    result=None,
                )
            )
            return

        if cancel_event.is_set():
            _publish(
                JobStatus(
                    job_id=job_id,
                    state=JobState.CANCELLED,
                    stage=stage,
                    progress=progress,
                    message=message,
                    provider=provider,
                    result=None,
                )
            )
            return

        _publish(
            JobStatus(
                job_id=job_id,
                state=JobState.SUCCEEDED,
                stage=stage,
                progress=1.0,
                message=message,
                provider=provider,
                result=value,
            )
        )
