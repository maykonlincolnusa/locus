"""Ingestion-edge anonymization: the single trust boundary.

Projects a raw urban event onto the privacy allowlist, converts coordinates
to an H3 cell id (resolution 9 by default) and discards the coordinates,
and drops every non-allowlisted field. Dropped field *names* may be
collected for an aggregate count; dropped *values* are never persisted
(Requirements 2.1, 3.1, 3.4, 3.5).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from uuid import uuid4

import h3

from locus.shared.schemas import PRIVACY_ALLOWLIST, AnonymizedSignal, SignalType

#: Default H3 resolution for cell assignment (design: res 9, 15-char ids).
DEFAULT_H3_RESOLUTION = 9

#: Keys consumed from the raw event that are not part of the emitted
#: allowlist (they are used to derive an allowlisted field, then dropped).
_INPUT_ONLY_KEYS = frozenset({"lat", "lon", "timestamp"})


@dataclass(frozen=True)
class BoundingBox:
    """Configurable geographic validity envelope for raw coordinates."""

    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float

    def contains(self, lat: float, lon: float) -> bool:
        return self.lat_min <= lat <= self.lat_max and self.lon_min <= lon <= self.lon_max


#: Default operational bounding box (Sao Paulo metropolitan area). Raw
#: coordinates outside this envelope are rejected as invalid.
DEFAULT_BBOX = BoundingBox(
    lat_min=-24.05,
    lat_max=-23.35,
    lon_min=-46.90,
    lon_max=-46.30,
)


class InvalidSignalError(ValueError):
    """Raised when a raw event cannot be projected onto the allowlist.

    ``reason`` is a machine-readable snake_case code; ``detail`` adds
    structured context and never includes raw payload values.
    """

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}" if detail else reason)


def _parse_event_time(raw: Mapping[str, object]) -> datetime:
    value = raw.get("event_time", raw.get("timestamp"))
    if value is None:
        raise InvalidSignalError("missing_event_time", "event_time is required")
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value))
    except ValueError as exc:
        raise InvalidSignalError(
            "invalid_event_time", f"unparseable ISO-8601 event_time: {exc}"
        ) from exc


def _parse_signal_type(raw: Mapping[str, object]) -> SignalType:
    value = raw.get("signal_type")
    if value is None:
        raise InvalidSignalError("missing_signal_type", "signal_type is required")
    try:
        return SignalType(value)
    except ValueError as exc:
        raise InvalidSignalError(
            "invalid_signal_type",
            f"signal_type must be one of {[t.value for t in SignalType]}",
        ) from exc


def _parse_magnitude(raw: Mapping[str, object]) -> float:
    value = raw.get("magnitude", 1.0)
    try:
        magnitude = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise InvalidSignalError("invalid_magnitude", "magnitude must be numeric") from exc
    if not math.isfinite(magnitude) or magnitude < 0.0:
        raise InvalidSignalError("invalid_magnitude", "magnitude must be finite and >= 0")
    return magnitude


def _resolve_h3_cell_id(
    raw: Mapping[str, object],
    bbox: BoundingBox,
    h3_resolution: int,
) -> str:
    existing = raw.get("h3_cell_id")
    if isinstance(existing, str) and existing:
        if len(existing) != 15:
            raise InvalidSignalError(
                "invalid_h3_cell_id", "h3_cell_id must be a 15-character res-9 index"
            )
        return existing

    lat = raw.get("lat")
    lon = raw.get("lon")
    if lat is None or lon is None:
        raise InvalidSignalError("invalid_coordinates", "lat/lon or h3_cell_id is required")
    try:
        lat_f = float(lat)  # type: ignore[arg-type]
        lon_f = float(lon)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise InvalidSignalError("invalid_coordinates", "lat/lon must be numeric") from exc

    if lat_f == 0 or lon_f == 0:
        # Null-island sentinel coordinates are never valid urban telemetry.
        raise InvalidSignalError(
            "invalid_coordinates", "lat=0 and/or lon=0 are rejected as null coordinates"
        )
    if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
        raise InvalidSignalError("invalid_coordinates", "lat/lon outside geographic range")
    if not bbox.contains(lat_f, lon_f):
        raise InvalidSignalError(
            "invalid_coordinates",
            "lat/lon outside the configured bounding box",
        )
    try:
        cell = h3.latlng_to_cell(lat_f, lon_f, h3_resolution)
    except Exception as exc:  # h3 raises H3Error subclasses
        raise InvalidSignalError("invalid_coordinates", f"h3 conversion failed: {exc}") from exc
    return cell


def anonymize(
    raw_event: Mapping[str, object],
    *,
    h3_resolution: int = DEFAULT_H3_RESOLUTION,
    bbox: BoundingBox = DEFAULT_BBOX,
    dropped_fields: list[str] | None = None,
    signal_id: str | None = None,
) -> AnonymizedSignal:
    """Project a raw event onto the privacy allowlist.

    Only allowlisted fields survive; coordinates are converted to an
    ``h3_cell_id`` at ``h3_resolution`` and discarded. ``dropped_fields``,
    when provided, receives the *names* of dropped input fields (values are
    never recorded). ``signal_id`` overrides any raw id (used by the
    ingestion service to assign the accepted-signal identifier).

    Raises :class:`InvalidSignalError` on schema violations (bad signal
    type, missing/unparseable event time, invalid or out-of-bbox
    coordinates).
    """
    if not isinstance(raw_event, Mapping):
        raise InvalidSignalError("invalid_payload", "raw event must be a mapping")

    signal_type = _parse_signal_type(raw_event)
    event_time = _parse_event_time(raw_event)
    h3_cell_id = _resolve_h3_cell_id(raw_event, bbox, h3_resolution)
    magnitude = _parse_magnitude(raw_event)

    raw_id = raw_event.get("id")
    event_id = signal_id or (
        str(raw_id) if isinstance(raw_id, (str, int)) and str(raw_id) else uuid4().hex
    )

    source = _parse_source(raw_event)

    signal = AnonymizedSignal(
        id=event_id,
        h3_cell_id=h3_cell_id,
        signal_type=signal_type,
        event_time=event_time,
        magnitude=magnitude,
        source=source,
    )

    if dropped_fields is not None:
        allowed_input = PRIVACY_ALLOWLIST | _INPUT_ONLY_KEYS
        dropped_fields.extend(sorted(str(key) for key in raw_event if key not in allowed_input))
    return signal


def _parse_source(raw: Mapping[str, object]) -> str:
    value = raw.get("source", "unknown")
    if not isinstance(value, str) or not value:
        raise InvalidSignalError("invalid_source", "source must be a non-empty string")
    return value


def anonymize_with_dropped(
    raw_event: Mapping[str, object],
    *,
    h3_resolution: int = DEFAULT_H3_RESOLUTION,
    bbox: BoundingBox = DEFAULT_BBOX,
    signal_id: str | None = None,
) -> tuple[AnonymizedSignal, int]:
    """Convenience wrapper returning the signal and the dropped-field count."""
    dropped: list[str] = []
    signal = anonymize(
        raw_event,
        h3_resolution=h3_resolution,
        bbox=bbox,
        dropped_fields=dropped,
        signal_id=signal_id,
    )
    return signal, len(dropped)
