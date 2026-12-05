"""Reusable FastAPI observability middleware: trace context + latency metrics.

Shared by all three Phase 3 services. Two concerns, one ASGI middleware:

- **Trace context** (Phase 3 design, "Trace propagation"): the trace id is
  taken from the ``X-Trace-Id`` request header when present, else generated
  as a UUIDv4 hex. It is echoed on the response, set on the shared
  contextvar (``trace_id_var``) and bound to structlog contextvars, so every
  handler and log line inside the request carries it. Services never invent
  a new trace id mid-chain.
- **Latency metrics**: per-route-label samples land in ``LatencyMetrics``
  (p50/p95, throughput, error counters), exposed via a JSON ``GET /metrics``
  helper.
"""

from __future__ import annotations

import time
from typing import Any

import structlog
from fastapi import FastAPI
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from locus.shared.observability import LatencyMetrics, new_trace_id, trace_id_var

TRACE_HEADER = "x-trace-id"
DEFAULT_EXCLUDE_PATHS: frozenset[str] = frozenset({"/metrics", "/health", "/healthz"})


def _header(scope: Scope, name: str) -> str | None:
    raw = scope.get("headers") or ()
    for key, value in raw:
        if key.decode("latin-1").lower() == name:
            return value.decode("latin-1")
    return None


class ObservabilityMiddleware:
    """ASGI middleware: trace-id extraction/generation + latency recording.

    Route label format: ``"{method} {path}"`` (raw path, not the route
    template, so unmatched 404s are also measurable). Responses carry the
    resolved trace id in ``X-Trace-Id``.
    """

    def __init__(
        self,
        app: ASGIApp,
        metrics: LatencyMetrics | None = None,
        *,
        trace_header: str = TRACE_HEADER,
        exclude_paths: frozenset[str] = DEFAULT_EXCLUDE_PATHS,
        clock: Any = time.perf_counter,
    ) -> None:
        self.app = app
        self.metrics = metrics if metrics is not None else LatencyMetrics()
        self.trace_header = trace_header
        self.exclude_paths = exclude_paths
        self.clock = clock

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        trace_id = _header(scope, self.trace_header) or new_trace_id()
        token = trace_id_var.set(trace_id)
        structlog.contextvars.bind_contextvars(trace_id=trace_id)

        status_holder: dict[str, int] = {"status": 500}

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                status_holder["status"] = message["status"]
                headers = list(message.get("headers") or [])
                headers.append(
                    (
                        self.trace_header.encode("latin-1"),
                        trace_id.encode("latin-1"),
                    )
                )
                message = {**message, "headers": headers}
            await send(message)

        label = f"{scope.get('method', '?')} {path}"
        excluded = path in self.exclude_paths
        start = self.clock()
        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            if not excluded:
                elapsed_ms = (self.clock() - start) * 1000.0
                is_error = status_holder["status"] >= 500
                self.metrics.record(label, elapsed_ms, error=is_error)
            structlog.contextvars.unbind_contextvars(trace_id)
            trace_id_var.reset(token)


def register_metrics_endpoint(app: FastAPI, metrics: LatencyMetrics) -> None:
    """Add ``GET /metrics`` returning the JSON snapshot of `metrics`."""

    @app.get("/metrics")
    async def metrics_endpoint() -> dict[str, Any]:
        return metrics.snapshot()
