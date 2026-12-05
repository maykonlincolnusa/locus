"""Cascade TriageRouter orchestrating Stage 1 fast filter and Stage 2 autoencoder."""

from __future__ import annotations

import time
from typing import Protocol

import numpy as np
import structlog
from pydantic import BaseModel, ConfigDict

from locus.data_pipeline.features import FeatureVector
from locus.ml.stage1_sklearn import Stage1Model, Stage1Result
from locus.ml.stage2_autoencoder import Stage2Autoencoder, Stage2Result
from locus.shared.schemas import Severity

logger = structlog.get_logger("locus.triage_router")


class _Stage1Like(Protocol):
    def predict(self, vector: FeatureVector | np.ndarray) -> Stage1Result: ...
    def predict_batch(self, matrix: np.ndarray) -> list[Stage1Result]: ...


class _Stage2Like(Protocol):
    def score(self, vector: FeatureVector | np.ndarray) -> Stage2Result: ...
    def score_batch(self, matrix: np.ndarray) -> list[Stage2Result]: ...


class TriageDecision(BaseModel):
    """Final cascade decision for a single feature vector."""

    model_config = ConfigDict(frozen=True)

    severity: Severity
    stage1: Stage1Result
    stage2: Stage2Result | None
    resolved_at_stage1: bool
    degraded: bool = False
    total_latency_ms: float


class TriageRouter:
    """Two-stage cascade router with fail-safe MEDIUM degradation on Stage 2 errors."""

    def __init__(
        self,
        stage1: Stage1Model | _Stage1Like,
        stage2: Stage2Autoencoder | _Stage2Like | None,
        *,
        routine_confidence_threshold: float = 0.9,
    ) -> None:
        self.stage1 = stage1
        self.stage2 = stage2
        self.routine_confidence_threshold = float(routine_confidence_threshold)
        self.stage2_invocations: int = 0
        self.stage2_degraded_total: int = 0
        self.last_batch_stage2_invocations: int = 0

    def _should_resolve_stage1(self, s1: Stage1Result) -> bool:
        return s1.classification == "routine" and s1.confidence >= self.routine_confidence_threshold

    def _degrade_medium(self, s1: Stage1Result, t0: float, error_kind: str) -> TriageDecision:
        self.stage2_degraded_total += 1
        logger.warning(
            "stage2_degraded_failsafe",
            service="triage-ml-service",
            error_kind=error_kind,
        )
        return TriageDecision(
            severity=Severity.MEDIUM,
            stage1=s1,
            stage2=None,
            resolved_at_stage1=False,
            degraded=True,
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def route(self, vector: FeatureVector | np.ndarray) -> TriageDecision:
        """Route a single FeatureVector through Stage 1 and conditionally Stage 2."""
        t0 = time.perf_counter()
        s1 = self.stage1.predict(vector)
        if self._should_resolve_stage1(s1):
            return TriageDecision(
                severity=Severity.LOW,
                stage1=s1,
                stage2=None,
                resolved_at_stage1=True,
                degraded=False,
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        self.stage2_invocations += 1
        if self.stage2 is None:
            return self._degrade_medium(s1, t0, "stage2_missing")
        try:
            s2 = self.stage2.score(vector)
        except Exception as exc:
            return self._degrade_medium(s1, t0, type(exc).__name__)

        return TriageDecision(
            severity=s2.severity_band,
            stage1=s1,
            stage2=s2,
            resolved_at_stage1=False,
            degraded=False,
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def route_batch(self, matrix: np.ndarray) -> list[TriageDecision]:
        """Route a 2D feature matrix with exact cascade accounting."""
        x = np.asarray(matrix, dtype=np.float64)
        s1_results = self.stage1.predict_batch(x)

        need_s2_indices: list[int] = []
        for idx, s1 in enumerate(s1_results):
            if not self._should_resolve_stage1(s1):
                need_s2_indices.append(idx)

        self.last_batch_stage2_invocations = len(need_s2_indices)
        self.stage2_invocations += len(need_s2_indices)

        s2_by_idx: dict[int, Stage2Result] = {}
        batch_degraded_error: str | None = None
        if need_s2_indices:
            if self.stage2 is None:
                batch_degraded_error = "stage2_missing"
            else:
                try:
                    sub_matrix = x[need_s2_indices]
                    s2_results = self.stage2.score_batch(sub_matrix)
                    for idx, s2 in zip(need_s2_indices, s2_results, strict=True):
                        s2_by_idx[idx] = s2
                except Exception as exc:
                    batch_degraded_error = type(exc).__name__

        decisions: list[TriageDecision] = []
        for idx, s1 in enumerate(s1_results):
            if self._should_resolve_stage1(s1):
                decisions.append(
                    TriageDecision(
                        severity=Severity.LOW,
                        stage1=s1,
                        stage2=None,
                        resolved_at_stage1=True,
                        degraded=False,
                        total_latency_ms=s1.latency_ms,
                    )
                )
            elif batch_degraded_error is not None or idx not in s2_by_idx:
                self.stage2_degraded_total += 1
                logger.warning(
                    "stage2_degraded_failsafe",
                    service="triage-ml-service",
                    error_kind=batch_degraded_error or "stage2_missing",
                )
                decisions.append(
                    TriageDecision(
                        severity=Severity.MEDIUM,
                        stage1=s1,
                        stage2=None,
                        resolved_at_stage1=False,
                        degraded=True,
                        total_latency_ms=s1.latency_ms,
                    )
                )
            else:
                s2 = s2_by_idx[idx]
                decisions.append(
                    TriageDecision(
                        severity=s2.severity_band,
                        stage1=s1,
                        stage2=s2,
                        resolved_at_stage1=False,
                        degraded=False,
                        total_latency_ms=s1.latency_ms + s2.latency_ms,
                    )
                )
        return decisions
