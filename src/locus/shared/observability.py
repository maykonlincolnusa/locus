"""Shared observability: structured logging, latency metrics, circuit breaker.

Every service reuses this module. Logging is strictly metadata-only: the
sanitizer enforces a fixed field allowlist so event payloads and PII can
never reach a log sink (Requirement 11.4).
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from typing import Any

import structlog

# Fixed log field set (design: ts, level, service, event, trace_id,
# latency_ms, error_kind). Anything else is redacted before rendering.
ALLOWED_LOG_FIELDS: frozenset[str] = frozenset(
    {
        "event",
        "level",
        "level_name",
        "ts",
        "timestamp",
        "logger",
        "name",
        "service",
        "trace_id",
        "latency_ms",
        "error_kind",
        "reason",  # DLQ routing reason (a label, never payload content)
        "dropped_field_count",  # a count, values are never persisted
    }
)

REDACTED = "[redacted]"

# trace context, propagated by the middleware
trace_id_var: ContextVar[str | None] = ContextVar("locus_trace_id", default=None)


def get_trace_id() -> str | None:
    """Return the trace id bound to the current context, if any."""
    return trace_id_var.get()


def _sanitize_value(value: Any) -> Any:
    """Recursively redact non-allowlisted keys inside nested containers."""
    if isinstance(value, dict):
        return {
            k: (_sanitize_value(v) if k in ALLOWED_LOG_FIELDS else REDACTED)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_value(item) for item in value]
    return value


def sanitize_metadata(logger: Any, method_name: str, event_dict: dict[str, Any]) -> dict[str, Any]:
    """structlog processor: keep only allowlisted metadata fields.

    Any key outside the fixed field set is replaced with a redaction marker,
    so payloads and PII can never leak into log output (Requirement 11.4).
    """
    sanitized: dict[str, Any] = {}
    for key, value in event_dict.items():
        if key in ALLOWED_LOG_FIELDS:
            sanitized[key] = _sanitize_value(value) if isinstance(value, (dict, list)) else value
        else:
            sanitized[key] = REDACTED
    return sanitized


def configure_logging(
    service: str = "locus",
    output: Any = None,
    level: str = "info",
) -> structlog.stdlib.BoundLogger:
    """Configure structlog for JSON logging with the metadata allowlist.

    Returns a logger bound to the given service name. `output` accepts any
    file-like object (defaults to stdout) so tests can capture log output.
    """
    import sys

    sink = output if output is not None else sys.stdout
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", key="ts"),
            sanitize_metadata,
            structlog.processors.JSONRenderer(),
        ],
        logger_factory=structlog.WriteLoggerFactory(file=sink),
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(structlog._log_levels, level.upper(), 20)
        ),
        cache_logger_on_first_use=True,
    )
    return structlog.get_logger(service=service)  # type: ignore[return-value]


class LatencyMetrics:
    """Thread-safe per-operation latency histogram (ring buffer).

    Keeps the last `buffer_size` samples per operation label for percentile
    estimation, plus cumulative counts, error counters, and throughput.
    """

    def __init__(self, buffer_size: int = 1024, clock: Callable[[], float] = time.perf_counter):
        if buffer_size < 1:
            raise ValueError("buffer_size must be >= 1")
        self._buffer_size = buffer_size
        self._clock = clock
        self._lock = threading.Lock()
        self._samples: dict[str, deque[float]] = {}
        self._counts: dict[str, int] = {}
        self._errors: dict[str, int] = {}
        self._first_ts: dict[str, float] = {}
        self._last_ts: dict[str, float] = {}

    def record(self, label: str, ms: float, *, error: bool = False) -> None:
        """Record one operation sample (milliseconds) for `label`."""
        now = self._clock()
        with self._lock:
            samples = self._samples.get(label)
            if samples is None:
                samples = self._samples[label] = deque(maxlen=self._buffer_size)
                self._first_ts[label] = now
            samples.append(float(ms))
            self._counts[label] = self._counts.get(label, 0) + 1
            self._last_ts[label] = now
            if error:
                self._errors[label] = self._errors.get(label, 0) + 1

    def record_error(self, label: str) -> None:
        """Bump the error counter for `label` without a latency sample."""
        with self._lock:
            self._errors[label] = self._errors.get(label, 0) + 1

    @staticmethod
    def _percentile(sorted_values: list[float], pct: float) -> float | None:
        if not sorted_values:
            return None
        rank = max(0, math.ceil(pct / 100.0 * len(sorted_values)) - 1)
        return sorted_values[rank]

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of all operations."""
        with self._lock:
            operations: dict[str, Any] = {}
            for label, samples in self._samples.items():
                ordered = sorted(samples)
                count = self._counts.get(label, 0)
                elapsed = self._last_ts.get(label, 0.0) - self._first_ts.get(label, 0.0)
                throughput = (
                    round(count / elapsed, 3) if count > 1 and elapsed > 0 else float(count)
                )
                operations[label] = {
                    "count": count,
                    "errors": self._errors.get(label, 0),
                    "p50_ms": self._percentile(ordered, 50),
                    "p95_ms": self._percentile(ordered, 95),
                    "throughput_rps": throughput,
                }
            return {
                "operations": operations,
                "total_count": sum(self._counts.values()),
                "total_errors": sum(self._errors.values()),
            }

    def p95(self, label: str) -> float | None:
        """Convenience accessor: p95 latency in ms for one label."""
        with self._lock:
            samples = sorted(self._samples.get(label, ()))
        return self._percentile(samples, 95)

    def p50(self, label: str) -> float | None:
        """Convenience accessor: p50 latency in ms for one label."""
        with self._lock:
            samples = sorted(self._samples.get(label, ()))
        return self._percentile(samples, 50)


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(RuntimeError):
    """Raised when a call is attempted on an open (or probe-saturated) circuit."""

    def __init__(self, name: str, state: BreakerState) -> None:
        self.circuit = name
        self.state = state
        super().__init__(f"circuit '{name}' is {state.value}; failing fast")


class CircuitBreaker:
    """Base circuit breaker (extended in Phase 3 for inter-service use).

    CLOSED -> OPEN after `failure_threshold` consecutive failures; OPEN ->
    HALF_OPEN after `reset_timeout_s`; HALF_OPEN admits exactly one probe:
    success closes the circuit, failure reopens it.
    """

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        reset_timeout_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self.name = name
        self.failure_threshold = failure_threshold
        self.reset_timeout_s = reset_timeout_s
        self._clock = clock
        self._lock = threading.Lock()
        self._state = BreakerState.CLOSED
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._probe_in_flight = False

    @property
    def state(self) -> BreakerState:
        return self._state

    @property
    def failure_count(self) -> int:
        return self._consecutive_failures

    def _transition_to_half_open(self, now: float) -> None:
        if (
            self._state is BreakerState.OPEN
            and self._opened_at is not None
            and now - self._opened_at >= self.reset_timeout_s
        ):
            self._state = BreakerState.HALF_OPEN
            self._probe_in_flight = False

    def _on_success(self) -> None:
        with self._lock:
            self._state = BreakerState.CLOSED
            self._consecutive_failures = 0
            self._opened_at = None

    def _on_failure(self) -> None:
        now = self._clock()
        with self._lock:
            self._consecutive_failures += 1
            if self._state is BreakerState.HALF_OPEN or (
                self._consecutive_failures >= self.failure_threshold
            ):
                self._state = BreakerState.OPEN
                self._opened_at = now

    def call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Invoke `fn` under circuit protection.

        Raises CircuitOpenError when the circuit is open (fail fast, the
        dependency is not contacted) or when the single half-open probe is
        already in flight.
        """
        now = self._clock()
        with self._lock:
            self._transition_to_half_open(now)
            if self._state is BreakerState.OPEN:
                raise CircuitOpenError(self.name, self._state)
            if self._state is BreakerState.HALF_OPEN:
                if self._probe_in_flight:
                    raise CircuitOpenError(self.name, self._state)
                self._probe_in_flight = True
        try:
            result = fn(*args, **kwargs)
        except Exception:
            self._on_failure()
            raise
        else:
            self._on_success()
            return result
        finally:
            with self._lock:
                if self._state is not BreakerState.HALF_OPEN:
                    self._probe_in_flight = False

    async def call_async(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Async variant of `call` for awaitable dependencies."""
        now = self._clock()
        with self._lock:
            self._transition_to_half_open(now)
            if self._state is BreakerState.OPEN:
                raise CircuitOpenError(self.name, self._state)
            if self._state is BreakerState.HALF_OPEN:
                if self._probe_in_flight:
                    raise CircuitOpenError(self.name, self._state)
                self._probe_in_flight = True
        try:
            result = await fn(*args, **kwargs)
        except Exception:
            self._on_failure()
            raise
        else:
            self._on_success()
            return result
        finally:
            with self._lock:
                if self._state is not BreakerState.HALF_OPEN:
                    self._probe_in_flight = False

    def wrap(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Decorator: run `fn` through this breaker."""

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return self.call(fn, *args, **kwargs)

        wrapper.__name__ = getattr(fn, "__name__", "wrapped")
        return wrapper

    @contextmanager
    def guard(self):
        """Context manager exposing the same state machine for inline code."""
        token = None
        # Reuse call() by wrapping a trivial function is not possible for
        # inline blocks, so drive the state machine directly.
        now = self._clock()
        with self._lock:
            self._transition_to_half_open(now)
            if self._state is BreakerState.OPEN:
                raise CircuitOpenError(self.name, self._state)
            if self._state is BreakerState.HALF_OPEN:
                if self._probe_in_flight:
                    raise CircuitOpenError(self.name, self._state)
                self._probe_in_flight = True
                token = True
        try:
            yield self
        except Exception:
            self._on_failure()
            raise
        else:
            self._on_success()
        finally:
            if token is not None:
                with self._lock:
                    if self._state is not BreakerState.HALF_OPEN:
                        self._probe_in_flight = False


def new_trace_id() -> str:
    """Generate a fresh trace id (UUIDv4 hex)."""
    return uuid.uuid4().hex
