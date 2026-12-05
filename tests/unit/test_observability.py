"""Unit tests for shared observability: metrics, breaker, redaction, tracing."""

from __future__ import annotations

import io
import json

import httpx
import pytest
from fastapi import FastAPI

from locus.shared.middleware import ObservabilityMiddleware, register_metrics_endpoint
from locus.shared.observability import (
    BreakerState,
    CircuitBreaker,
    CircuitOpenError,
    LatencyMetrics,
    configure_logging,
    get_trace_id,
)


class FakeClock:
    """Monotonic fake clock advanced by explicit ticks."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# ---------------------------------------------------------------------------
# LatencyMetrics: p50/p95 ordering
# ---------------------------------------------------------------------------


def test_p95_orders_samples_correctly() -> None:
    """p95 must be the 95th order statistic of the recorded samples."""
    metrics = LatencyMetrics()
    for i in range(1, 101):  # 1..100 ms, shuffled order
        metrics.record("op", float(101 - i))
    assert metrics.p50("op") == 50.0
    assert metrics.p95("op") == 95.0


def test_p95_single_and_empty_label() -> None:
    metrics = LatencyMetrics()
    assert metrics.p95("missing") is None
    assert metrics.p50("missing") is None
    metrics.record("solo", 12.5)
    assert metrics.p50("solo") == 12.5
    assert metrics.p95("solo") == 12.5


def test_snapshot_counts_errors_and_throughput() -> None:
    metrics = LatencyMetrics(buffer_size=16)
    for i in range(10):
        metrics.record("r", 1.0, error=(i == 9))
    snap = metrics.snapshot()
    op = snap["operations"]["r"]
    assert op["count"] == 10
    assert op["errors"] == 1
    assert op["p50_ms"] == 1.0
    assert snap["total_count"] == 10
    assert snap["total_errors"] == 1


# ---------------------------------------------------------------------------
# CircuitBreaker state transitions
# ---------------------------------------------------------------------------


def test_breaker_opens_after_threshold_failures() -> None:
    breaker = CircuitBreaker("dep", failure_threshold=3, reset_timeout_s=10.0)
    assert breaker.state is BreakerState.CLOSED
    for _ in range(2):
        with pytest.raises(RuntimeError):
            breaker.call(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        assert breaker.state is BreakerState.CLOSED
    with pytest.raises(RuntimeError):
        breaker.call(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert breaker.state is BreakerState.OPEN
    with pytest.raises(CircuitOpenError):
        breaker.call(lambda: "unreachable")


def test_breaker_half_open_after_timeout_then_closes_on_success() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker("dep", failure_threshold=1, reset_timeout_s=5.0, clock=clock)
    with pytest.raises(RuntimeError):
        breaker.call(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert breaker.state is BreakerState.OPEN
    clock.advance(4.9)
    with pytest.raises(CircuitOpenError):  # not yet past the timeout
        breaker.call(lambda: 1)
    clock.advance(0.2)
    assert breaker.call(lambda: "ok") == "ok"
    assert breaker.state is BreakerState.CLOSED
    assert breaker.failure_count == 0


def test_breaker_half_open_probe_failure_reopens() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker("dep", failure_threshold=1, reset_timeout_s=5.0, clock=clock)
    with pytest.raises(RuntimeError):
        breaker.call(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    clock.advance(6.0)
    # probe fails -> reopen
    with pytest.raises(RuntimeError):
        breaker.call(lambda: (_ for _ in ()).throw(RuntimeError("probe fails")))
    assert breaker.state is BreakerState.OPEN
    # still open before the new timeout elapses
    clock.advance(4.0)
    with pytest.raises(CircuitOpenError):
        breaker.call(lambda: 1)


def test_breaker_consecutive_successes_reset_the_streak() -> None:
    breaker = CircuitBreaker("dep", failure_threshold=3, reset_timeout_s=10.0)
    for _ in range(2):
        with pytest.raises(RuntimeError):
            breaker.call(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    breaker.call(lambda: "ok")  # success resets the streak
    with pytest.raises(RuntimeError):
        breaker.call(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert breaker.state is BreakerState.CLOSED  # only 1 failure since reset


# ---------------------------------------------------------------------------
# Log redaction
# ---------------------------------------------------------------------------


def test_log_redaction_blocks_non_allowlisted_fields() -> None:
    sink = io.StringIO()
    logger = configure_logging("test-redaction", output=sink, level="info")
    logger.info(
        "signal_received",
        h3_cell_id="89112a34bfffff",  # NOT allowlisted -> redacted
        caller_phone="+15550001111",  # PII-shaped -> redacted
        trace_id="abc123",
        event_kind="ignored",
    )
    line = json.loads(sink.getvalue().strip())
    assert line["h3_cell_id"] == "[redacted]"
    assert line["caller_phone"] == "[redacted]"
    assert line["event_kind"] == "[redacted]"
    assert line["trace_id"] == "abc123"
    assert line["service"] == "test-redaction"


# ---------------------------------------------------------------------------
# Middleware: trace-id propagation and metrics (httpx ASGI transport)
# ---------------------------------------------------------------------------


def build_app() -> tuple[FastAPI, LatencyMetrics]:
    app = FastAPI()
    metrics = LatencyMetrics()
    app.add_middleware(ObservabilityMiddleware, metrics=metrics)
    register_metrics_endpoint(app, metrics)

    @app.get("/echo-trace")
    async def echo_trace() -> dict[str, str | None]:
        # the handler reads the contextvar the middleware set
        return {"trace_id": get_trace_id()}

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("handler exploded")

    return app, metrics


def client(app: FastAPI) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


async def test_trace_id_propagated_from_request_header() -> None:
    app, _ = build_app()
    async with client(app) as c:
        response = await c.get("/echo-trace", headers={"X-Trace-Id": "deadbeef42"})
    assert response.status_code == 200
    assert response.headers["X-Trace-Id"] == "deadbeef42"
    assert response.json()["trace_id"] == "deadbeef42"


async def test_trace_id_generated_when_absent() -> None:
    app, _ = build_app()
    async with client(app) as c:
        response = await c.get("/echo-trace")
    trace_id = response.headers["X-Trace-Id"]
    assert len(trace_id) == 32  # uuid4 hex
    assert int(trace_id, 16) >= 0
    assert response.json()["trace_id"] == trace_id


async def test_latency_recorded_per_route_label() -> None:
    app, metrics = build_app()
    async with client(app) as c:
        for _ in range(3):
            await c.get("/echo-trace")
    assert metrics.p50("GET /echo-trace") is not None
    assert metrics.snapshot()["operations"]["GET /echo-trace"]["count"] == 3


async def test_error_counter_on_500() -> None:
    app, metrics = build_app()
    async with client(app) as c:
        response = await c.get("/boom")
        assert response.status_code == 500
        snap = metrics.snapshot()
    op = snap["operations"]["GET /boom"]
    assert op["count"] == 1
    assert op["errors"] == 1


async def test_metrics_endpoint_reports_latencies_and_throughput() -> None:
    app, _ = build_app()
    async with client(app) as c:
        for _ in range(4):
            await c.get("/echo-trace")
        body = (await c.get("/metrics")).json()
    op = body["operations"]["GET /echo-trace"]
    assert op["count"] == 4
    assert op["p50_ms"] is not None
    assert op["p95_ms"] is not None
    assert op["throughput_rps"] > 0
    # the metrics endpoint itself is excluded from recording
    assert "GET /metrics" not in body["operations"]
