"""Shared Pydantic v2 contracts for the Locus engine.

Privacy by design: every model defined here carries only anonymized,
H3-aggregated telemetry. The only shape that crosses the ingestion trust
boundary is :class:`AnonymizedSignal`, and its field set is fixed by
:data:`PRIVACY_ALLOWLIST` (Requirement 3.1/3.2).
"""

from __future__ import annotations

import math
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator

# H3 resolution-9 cell indexes are 15-character base-16 strings.
_H3_CELL_PATTERN = r"^[0-9a-f]{15}$"


class SignalType(str, Enum):
    """Closed enum of ingested urban signal types (Requirement 2.4)."""

    emergency_call = "emergency_call"
    traffic_sensor = "traffic_sensor"
    urban_alert = "urban_alert"


class Severity(str, Enum):
    """Canonical triage severity labels.

    The legacy Phase 1 labels (``routine``/``elevated``/``critical``) are
    accepted on input via :data:`LEGACY_SEVERITY_ALIASES` and
    :func:`resolve_severity`, but only canonical LOW/MEDIUM/CRITICAL values
    are ever emitted.
    """

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    CRITICAL = "CRITICAL"


LEGACY_SEVERITY_ALIASES: dict[str, Severity] = {
    "routine": Severity.LOW,
    "elevated": Severity.MEDIUM,
    "critical": Severity.CRITICAL,
}


def resolve_severity(value: str) -> Severity:
    """Map a legacy or canonical severity label to the canonical enum.

    Raises ``ValueError`` for unknown labels.
    """
    if isinstance(value, Severity):
        return value
    canonical = value.upper() if value.upper() in Severity.__members__ else value
    if canonical in Severity.__members__:
        return Severity(canonical)
    alias = LEGACY_SEVERITY_ALIASES.get(value.lower())
    if alias is not None:
        return alias
    msg = f"unknown severity label: {value!r}"
    raise ValueError(msg)


#: The only field names permitted on the anonymized side of the ingestion
#: trust boundary. Anything else in a raw event is dropped (values are
#: never persisted; only an aggregate drop count may be recorded).
PRIVACY_ALLOWLIST: frozenset[str] = frozenset(
    {
        "id",
        "h3_cell_id",
        "signal_type",
        "event_time",
        "magnitude",
        "source",
    }
)


class AnonymizedSignal(BaseModel):
    """The only shape that crosses the ingestion trust boundary.

    Carries the allowlisted fields and nothing else: no coordinates, no
    free text, no caller/device identifiers (Requirements 2.1, 3.1, 3.2).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1, description="Unique signal identifier")
    h3_cell_id: str = Field(pattern=_H3_CELL_PATTERN, description="H3 res-9 cell")
    signal_type: SignalType
    event_time: datetime
    magnitude: float = Field(ge=0.0, description="Coarse magnitude/severity reading")
    source: str = Field(min_length=1, description="Coarse origin tag, never a device id")

    @field_validator("magnitude")
    @classmethod
    def _magnitude_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            msg = "magnitude must be finite"
            raise ValueError(msg)
        return v


class SignalAccepted(BaseModel):
    """Response returned by the ingestion endpoint on successful publish."""

    model_config = ConfigDict(frozen=True)

    signal_id: str


class WindowStats(BaseModel):
    """Per-cell sliding-window statistics (Requirement 6.1)."""

    model_config = ConfigDict(frozen=True)

    h3_cell_id: str = Field(pattern=_H3_CELL_PATTERN)
    window_start: datetime
    window_end: datetime
    window_seconds: int = Field(gt=0)
    count: int = Field(ge=0)
    growth_rate: float = Field(
        ge=0.0,
        description="recent half-window count / older half-window count; 0.0 when the "
        "older half is empty",
    )
    entropy: float = Field(
        ge=0.0,
        description="Shannon entropy over signal-type proportions, in bits",
    )

    @field_validator("window_end")
    @classmethod
    def _bounds_ordered(cls, v: datetime, info) -> datetime:
        start = info.data.get("window_start")
        if start is not None and v < start:
            msg = "window_end must not precede window_start"
            raise ValueError(msg)
        return v


class IncidentRecord(BaseModel):
    """Canonical, deduplicated incident (Requirements 4.2, 7.4)."""

    model_config = ConfigDict(frozen=True)

    incident_id: str = Field(min_length=1)
    h3_cell_id: str = Field(pattern=_H3_CELL_PATTERN)
    window_start: datetime
    window_end: datetime
    first_event_time: datetime
    last_event_time: datetime
    report_count: int = Field(ge=1)
    signal_mix: dict[str, int] = Field(
        description="per-signal-type report counts within the window"
    )
    severity: Severity

    @field_validator("signal_mix")
    @classmethod
    def _mix_keys(cls, v: dict[str, int]) -> dict[str, int]:
        unknown = set(v) - {t.value for t in SignalType}
        if unknown:
            msg = f"unknown signal types in mix: {sorted(unknown)}"
            raise ValueError(msg)
        if any(c < 0 for c in v.values()):
            msg = "signal mix counts must be non-negative"
            raise ValueError(msg)
        return v

    @field_validator("window_end", "last_event_time")
    @classmethod
    def _time_order(cls, v: datetime, info) -> datetime:
        start = info.data.get("window_start")
        if start is not None and v < start:
            msg = "end timestamps must not precede window_start"
            raise ValueError(msg)
        return v


class Briefing(BaseModel):
    """Structured situational briefing for a CRITICAL incident.

    Decision support only: ``decision_required_by_human`` is always set and
    the system provides no dispatch or autonomous action capability
    (Requirements 9.1, 9.5).
    """

    model_config = ConfigDict(frozen=True)

    incident_id: str = Field(min_length=1)
    h3_cell_id: str = Field(pattern=_H3_CELL_PATTERN)
    window_stats: WindowStats
    signal_mix: dict[str, int]
    model_scores: dict[str, float]
    summary_lines: list[str] = Field(min_length=5, max_length=5)
    generated_by: str = Field(description='"bedrock" | "deterministic_fallback"')
    decision_required_by_human: bool = True

    @field_validator("generated_by")
    @classmethod
    def _generator_known(cls, v: str) -> str:
        allowed = {"bedrock", "deterministic_fallback"}
        if v not in allowed:
            msg = f"generated_by must be one of {sorted(allowed)}"
            raise ValueError(msg)
        return v

    @field_validator("decision_required_by_human")
    @classmethod
    def _always_human(cls, v: bool) -> bool:
        if v is not True:
            msg = "briefings always require a human decision; autonomy is not supported"
            raise ValueError(msg)
        return v
