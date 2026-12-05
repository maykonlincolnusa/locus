"""Unified deterministic feature extraction for offline and online Gold stores.

A single pure function (:func:`extract_features`) is the sole producer of
:class:`FeatureVector` instances across training (Gold Parquet) and inference
(DynamoDB / in-memory online store), preventing training-serving skew.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from datetime import UTC, datetime
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from locus.shared.schemas import SignalType

FEATURE_NAMES: tuple[str, ...] = (
    "rate_5m",
    "rate_15m",
    "acceleration",
    "type_entropy",
    "report_count",
    "hour_sin",
    "hour_cos",
    "weekday",
    "cell_density",
)


def make_incident_id(h3_cell_id: str, signal_type: SignalType, bucket_start: datetime) -> str:
    """Compute deterministic blake2b canonical incident identifier."""
    ts = int(bucket_start.astimezone(UTC).timestamp())
    raw = f"{h3_cell_id}|{signal_type.value}|{ts}".encode()
    return hashlib.blake2b(raw, digest_size=12).hexdigest()


class CanonicalIncident(BaseModel):
    """Deduplicated Silver-layer incident aggregated per (cell, type, 180s bucket)."""

    model_config = ConfigDict(frozen=True)

    incident_id: str = Field(min_length=1)
    h3_cell_id: str = Field(pattern=r"^[0-9a-f]{15}$")
    signal_type: SignalType
    bucket_start: datetime
    first_event_time: datetime
    last_event_time: datetime
    report_count: int = Field(ge=1)
    mean_sensor_value: float | None = None
    severity_hint_max: int | None = None
    label: int | None = None


class CellHistory:
    """Per-cell causal event history for identical offline and online features."""

    def __init__(self) -> None:
        self._observations: list[tuple[float, SignalType, int]] = []
        self._total_reports: int = 0
        self._active_hours: set[int] = set()

    def observe(self, incident: CanonicalIncident) -> None:
        """Record a canonical incident into the cell's causal history."""
        ts = incident.last_event_time.astimezone(UTC).timestamp()
        self._observations.append((ts, incident.signal_type, incident.report_count))
        self._total_reports += incident.report_count
        self._active_hours.add(int(ts // 3600))

    def window_counts(self, t_s: float, window_s: float) -> tuple[int, dict[SignalType, int]]:
        """Return (total_reports, per_type_counts) in ``[t_s - window_s, t_s]``."""
        lo = t_s - window_s
        total = 0
        by_type: dict[SignalType, int] = Counter()
        for obs_ts, sig_type, count in self._observations:
            if lo <= obs_ts <= t_s:
                total += count
                by_type[sig_type] += count
        return total, dict(by_type)

    def density(self) -> float:
        """Average reports per active hour observed for this cell."""
        if not self._active_hours:
            return 0.0
        return float(self._total_reports) / float(len(self._active_hours))


class FeatureVector(BaseModel):
    """Canonical Gold feature vector shared between Parquet and online stores."""

    model_config = ConfigDict(frozen=True)

    incident_id: str = Field(min_length=1)
    h3_cell_id: str = Field(pattern=r"^[0-9a-f]{15}$")
    bucket_start: datetime
    values: dict[str, float]
    label: int | None = None

    @field_validator("values")
    @classmethod
    def _validate_feature_keys(cls, v: dict[str, float]) -> dict[str, float]:
        if tuple(v.keys()) != FEATURE_NAMES:
            if set(v.keys()) != set(FEATURE_NAMES):
                raise ValueError(f"feature keys must match {FEATURE_NAMES}")
            v = {name: float(v[name]) for name in FEATURE_NAMES}
        for name, val in v.items():
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"feature {name!r} must be finite, got {val!r}")
            v[name] = fval
        return v

    def to_array(self) -> np.ndarray:
        """Return feature values as a 1D float64 numpy array in FEATURE_NAMES order."""
        return np.array([self.values[name] for name in FEATURE_NAMES], dtype=np.float64)


def _shannon_entropy_bits(counts: dict[Any, int]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    entropy = 0.0
    for cnt in counts.values():
        if cnt > 0:
            p = cnt / total
            entropy -= p * math.log2(p)
    return float(max(0.0, entropy))


def extract_features(
    incident: CanonicalIncident,
    cell_history: CellHistory,
    now: datetime | None = None,
) -> FeatureVector:
    """Extract deterministic Gold features without mutating ``cell_history``.

    ``now`` defaults to ``incident.last_event_time`` and never reads wall clock.
    """
    ref_time = (now or incident.last_event_time).astimezone(UTC)
    t_s = ref_time.timestamp()

    count_5m, _ = cell_history.window_counts(t_s, 300.0)
    count_15m, types_15m = cell_history.window_counts(t_s, 900.0)

    # Ensure current incident contributes at least its own report_count when
    # extract_features is invoked directly on an unobserved incident.
    if count_5m == 0:
        count_5m = incident.report_count
    if count_15m == 0:
        count_15m = incident.report_count
        types_15m = {incident.signal_type: incident.report_count}

    rate_5m = float(count_5m) / 5.0
    rate_15m = float(count_15m) / 15.0
    acceleration = rate_5m - rate_15m
    type_entropy = _shannon_entropy_bits(types_15m)

    hour_frac = float(ref_time.hour) + float(ref_time.minute) / 60.0
    angle = 2.0 * math.pi * hour_frac / 24.0
    hour_sin = math.sin(angle)
    hour_cos = math.cos(angle)
    weekday = float(ref_time.weekday())
    cell_density = cell_history.density()
    if cell_density == 0.0:
        cell_density = float(incident.report_count)

    values = {
        "rate_5m": float(rate_5m),
        "rate_15m": float(rate_15m),
        "acceleration": float(acceleration),
        "type_entropy": float(type_entropy),
        "report_count": float(incident.report_count),
        "hour_sin": float(hour_sin),
        "hour_cos": float(hour_cos),
        "weekday": float(weekday),
        "cell_density": float(cell_density),
    }

    return FeatureVector(
        incident_id=incident.incident_id,
        h3_cell_id=incident.h3_cell_id,
        bucket_start=incident.bucket_start,
        values=values,
        label=incident.label,
    )
