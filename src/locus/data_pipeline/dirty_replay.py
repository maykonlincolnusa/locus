"""Synthetic dirty urban-telemetry replay generator.

Generates deterministic, PII-free raw urban telemetry with realistic normal
and anomalous spatio-temporal patterns, plus five controlled dirt classes for
testing Medallion cleaning, watermarking, and ML spatial generalization.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

import h3
import numpy as np
from pydantic import BaseModel, Field

from locus.ingestion.anonymize import DEFAULT_BBOX, DEFAULT_H3_RESOLUTION
from locus.shared.schemas import SignalType

_SOURCES = ("dispatch_gateway", "traffic_loop", "municipal_alert")
_SIGNAL_TYPES = tuple(t.value for t in SignalType)


class DirtClass(str, Enum):
    """Controlled data-quality fault categories injected into raw streams."""

    INVALID_COORDS = "invalid_coords"
    DUPLICATE_BURST = "duplicate_burst"
    LATE_OUT_OF_ORDER = "late_out_of_order"
    NULL_FIELD = "null_field"
    SENSOR_OUTLIER = "sensor_outlier"


def _default_dirt_rates() -> dict[DirtClass, float]:
    return {
        DirtClass.INVALID_COORDS: 0.03,
        DirtClass.DUPLICATE_BURST: 0.05,
        DirtClass.LATE_OUT_OF_ORDER: 0.04,
        DirtClass.NULL_FIELD: 0.02,
        DirtClass.SENSOR_OUTLIER: 0.02,
    }


class DirtyReplayConfig(BaseModel):
    """Configuration for deterministic dirty telemetry generation."""

    seed: int = 42
    n_events: int = Field(default=20_000, ge=1)
    format: Literal["json", "csv", "both"] = "both"
    dirt_rates: dict[DirtClass, float] = Field(default_factory=_default_dirt_rates)
    bbox: tuple[float, float, float, float] = (
        DEFAULT_BBOX.lat_min,
        DEFAULT_BBOX.lon_min,
        DEFAULT_BBOX.lat_max,
        DEFAULT_BBOX.lon_max,
    )
    burst_max: int = Field(default=15, ge=2, le=50)
    n_cells: int = Field(default=60, ge=5)
    anomaly_rate: float = Field(default=0.12, ge=0.0, le=0.5)
    horizon_hours: int = Field(default=72, ge=1)
    out_path: Path = Path("data/dirty_replay")


@dataclass(frozen=True)
class DirtyReplayBundle:
    """Generated raw events paired with a sidecar ground-truth manifest."""

    events: list[dict[str, Any]]
    manifest: dict[str, dict[str, Any]]


def _deterministic_uuid(rng: np.random.Generator) -> str:
    raw_bytes = rng.bytes(16)
    return str(UUID(bytes=raw_bytes, version=4))


def _sample_cells(
    rng: np.random.Generator,
    bbox: tuple[float, float, float, float],
    n_cells: int,
) -> list[tuple[str, float, float]]:
    """Sample distinct H3 res-9 cells spread across multiple res-6 parent zones."""
    lat_min, lon_min, lat_max, lon_max = bbox
    pad_lat = (lat_max - lat_min) * 0.05
    pad_lon = (lon_max - lon_min) * 0.05

    cells: dict[str, tuple[float, float]] = {}
    attempts = 0
    while len(cells) < n_cells and attempts < n_cells * 30:
        attempts += 1
        lat = float(rng.uniform(lat_min + pad_lat, lat_max - pad_lat))
        lon = float(rng.uniform(lon_min + pad_lon, lon_max - pad_lon))
        cell_id = h3.latlng_to_cell(lat, lon, DEFAULT_H3_RESOLUTION)
        if cell_id not in cells:
            c_lat, c_lon = h3.cell_to_latlng(cell_id)
            if lat_min <= c_lat <= lat_max and lon_min <= c_lon <= lon_max:
                cells[cell_id] = (c_lat, c_lon)

    return [(cid, coords[0], coords[1]) for cid, coords in sorted(cells.items())]


class DirtyReplay:
    """Deterministic generator and reader for dirty raw urban telemetry."""

    def __init__(self, config: DirtyReplayConfig | None = None) -> None:
        self.config = config or DirtyReplayConfig()

    def generate_bundle(self) -> DirtyReplayBundle:
        """Generate raw events (arrival-ordered) and a separate ground-truth manifest."""
        rng = np.random.default_rng(self.config.seed)
        cells = _sample_cells(rng, self.config.bbox, self.config.n_cells)
        if not cells:
            raise ValueError("Unable to sample valid H3 cells within configured bbox")

        base_start = datetime(2026, 6, 1, 0, 0, 0, tzinfo=UTC)
        horizon_s = self.config.horizon_hours * 3600

        # Assign heterogeneous baseline rates per cell so cell_density varies naturally.
        cell_weights = rng.uniform(0.6, 2.0, size=len(cells))
        cell_probs = cell_weights / cell_weights.sum()

        events_with_arrival: list[tuple[datetime, int, dict[str, Any], dict[str, Any]]] = []
        seq = 0

        rates = self.config.dirt_rates
        p_invalid = rates.get(DirtClass.INVALID_COORDS, 0.0)
        p_burst = rates.get(DirtClass.DUPLICATE_BURST, 0.0)
        p_late = rates.get(DirtClass.LATE_OUT_OF_ORDER, 0.0)
        p_null = rates.get(DirtClass.NULL_FIELD, 0.0)
        p_outlier = rates.get(DirtClass.SENSOR_OUTLIER, 0.0)

        generated_count = 0
        while generated_count < self.config.n_events:
            cell_idx = int(rng.choice(len(cells), p=cell_probs))
            _cell_id, c_lat, c_lon = cells[cell_idx]

            # Diurnal bias: busier during daytime hours
            offset_s = int(rng.integers(0, horizon_s))
            event_time = base_start + timedelta(seconds=offset_s)

            roll_dirt = float(rng.random())
            is_anomaly = float(rng.random()) < self.config.anomaly_rate

            # Decide clean / anomaly cluster vs dirt injection
            if roll_dirt < p_invalid:
                lat, lon = self._corrupt_coords(rng)
                ev = self._make_event(
                    rng=rng,
                    event_time=event_time,
                    processing_time=event_time + timedelta(seconds=2),
                    lat=lat,
                    lon=lon,
                    signal_type=str(rng.choice(_SIGNAL_TYPES)),
                    severity_hint=1,
                    sensor_value=float(rng.uniform(20.0, 80.0)),
                )
                events_with_arrival.append(
                    (
                        event_time + timedelta(seconds=2),
                        seq,
                        ev,
                        {"dirt_class": DirtClass.INVALID_COORDS.value, "label": 0},
                    )
                )
                seq += 1
                generated_count += 1
                continue

            if roll_dirt < p_invalid + p_null:
                null_field = "signal_type" if rng.random() < 0.5 else "event_time"
                ev = self._make_event(
                    rng=rng,
                    event_time=None if null_field == "event_time" else event_time,
                    processing_time=event_time + timedelta(seconds=2),
                    lat=c_lat,
                    lon=c_lon,
                    signal_type=None
                    if null_field == "signal_type"
                    else str(rng.choice(_SIGNAL_TYPES)),
                    severity_hint=1,
                    sensor_value=float(rng.uniform(20.0, 80.0)),
                )
                events_with_arrival.append(
                    (
                        event_time + timedelta(seconds=2),
                        seq,
                        ev,
                        {"dirt_class": DirtClass.NULL_FIELD.value, "label": 0},
                    )
                )
                seq += 1
                generated_count += 1
                continue

            if roll_dirt < p_invalid + p_null + p_outlier:
                outlier_val = float(rng.choice([5000.0, -50.0, 9999.0]))
                ev = self._make_event(
                    rng=rng,
                    event_time=event_time,
                    processing_time=event_time + timedelta(seconds=2),
                    lat=c_lat,
                    lon=c_lon,
                    signal_type=SignalType.traffic_sensor.value,
                    severity_hint=2,
                    sensor_value=outlier_val,
                )
                events_with_arrival.append(
                    (
                        event_time + timedelta(seconds=2),
                        seq,
                        ev,
                        {"dirt_class": DirtClass.SENSOR_OUTLIER.value, "label": 0},
                    )
                )
                seq += 1
                generated_count += 1
                continue

            if roll_dirt < p_invalid + p_null + p_outlier + p_late:
                # 50% beyond 300s watermark (guaranteed behind a later anchor in same cell),
                # 50% within 300s tolerance.
                beyond_wm = bool(rng.random() < 0.5)
                delay_s = int(rng.integers(700, 1800)) if beyond_wm else int(rng.integers(60, 220))
                # Ensure an on-time anchor event exists in this cell after event_time
                anchor_time = event_time + timedelta(seconds=delay_s - 60)
                anchor_ev = self._make_event(
                    rng=rng,
                    event_time=anchor_time,
                    processing_time=anchor_time + timedelta(seconds=1),
                    lat=c_lat,
                    lon=c_lon,
                    signal_type=SignalType.traffic_sensor.value,
                    severity_hint=1,
                    sensor_value=float(rng.uniform(25.0, 75.0)),
                )
                events_with_arrival.append(
                    (
                        anchor_time + timedelta(seconds=1),
                        seq,
                        anchor_ev,
                        {"dirt_class": None, "label": 0},
                    )
                )
                seq += 1

                late_proc = event_time + timedelta(seconds=delay_s)
                late_ev = self._make_event(
                    rng=rng,
                    event_time=event_time,
                    processing_time=late_proc,
                    lat=c_lat,
                    lon=c_lon,
                    signal_type=SignalType.traffic_sensor.value,
                    severity_hint=1,
                    sensor_value=float(rng.uniform(25.0, 75.0)),
                )
                events_with_arrival.append(
                    (
                        late_proc,
                        seq,
                        late_ev,
                        {"dirt_class": DirtClass.LATE_OUT_OF_ORDER.value, "label": 0},
                    )
                )
                seq += 1
                generated_count += 2
                continue

            if roll_dirt < p_invalid + p_null + p_outlier + p_late + p_burst:
                # Duplicate burst: 2..burst_max reports in same (cell, signal_type, 180s bucket)
                bucket_base = datetime.fromtimestamp(
                    (int(event_time.timestamp()) // 180) * 180, tz=UTC
                )
                burst_size = int(rng.integers(2, self.config.burst_max + 1))
                burst_size = min(burst_size, max(2, self.config.n_events - generated_count))
                sig_type = str(rng.choice(_SIGNAL_TYPES))
                burst_label = 1 if burst_size >= 5 else 0
                for b_i in range(burst_size):
                    ev_t = bucket_base + timedelta(
                        seconds=min(170, b_i * 5 + int(rng.integers(0, 5)))
                    )
                    proc_t = ev_t + timedelta(seconds=int(rng.integers(1, 4)))
                    ev = self._make_event(
                        rng=rng,
                        event_time=ev_t,
                        processing_time=proc_t,
                        lat=float(c_lat + rng.normal(0.0, 0.0001)),
                        lon=float(c_lon + rng.normal(0.0, 0.0001)),
                        signal_type=sig_type,
                        severity_hint=4 if burst_label else 2,
                        sensor_value=float(rng.uniform(40.0, 95.0)),
                    )
                    events_with_arrival.append(
                        (
                            proc_t,
                            seq,
                            ev,
                            {"dirt_class": DirtClass.DUPLICATE_BURST.value, "label": burst_label},
                        )
                    )
                    seq += 1
                generated_count += burst_size
                continue

            if is_anomaly:
                n_emitted = self._emit_anomaly_cluster(
                    rng=rng,
                    events_with_arrival=events_with_arrival,
                    seq_start=seq,
                    event_time=event_time,
                    c_lat=c_lat,
                    c_lon=c_lon,
                )
                seq += n_emitted
                generated_count += n_emitted
            else:
                # Normal isolated report (single dominant type per cell-hour)
                proc_t = event_time + timedelta(seconds=int(rng.integers(1, 5)))
                ev = self._make_event(
                    rng=rng,
                    event_time=event_time,
                    processing_time=proc_t,
                    lat=float(c_lat + rng.normal(0.0, 0.0001)),
                    lon=float(c_lon + rng.normal(0.0, 0.0001)),
                    signal_type=SignalType.traffic_sensor.value
                    if rng.random() < 0.80
                    else SignalType.emergency_call.value,
                    severity_hint=int(rng.choice([1, 2], p=[0.8, 0.2])),
                    sensor_value=float(rng.uniform(20.0, 85.0)),
                )
                events_with_arrival.append((proc_t, seq, ev, {"dirt_class": None, "label": 0}))
                seq += 1
                generated_count += 1

        # Sort by processing_time (arrival order) so late events actually trail newer ones.
        events_with_arrival.sort(key=lambda item: (item[0], item[1]))
        events_with_arrival = events_with_arrival[: self.config.n_events]

        events: list[dict[str, Any]] = []
        manifest: dict[str, dict[str, Any]] = {}
        for _, _, ev, meta in events_with_arrival:
            events.append(ev)
            manifest[ev["event_id"]] = meta
        return DirtyReplayBundle(events=events, manifest=manifest)

    def generate(self) -> Iterator[dict[str, Any]]:
        """Yield raw synthetic events in arrival order."""
        return iter(self.generate_bundle().events)

    def _corrupt_coords(self, rng: np.random.Generator) -> tuple[float, float]:
        choice = int(rng.integers(0, 3))
        if choice == 0:
            return 0.0, 0.0
        if choice == 1:
            return -95.0, -46.5  # invalid latitude
        _lat_min, lon_min, lat_max, _lon_max = self.config.bbox
        return lat_max + 5.0, lon_min - 5.0  # outside operational bbox

    def _make_event(
        self,
        *,
        rng: np.random.Generator,
        event_time: datetime | None,
        processing_time: datetime,
        lat: float | None,
        lon: float | None,
        signal_type: str | None,
        severity_hint: int | None,
        sensor_value: float | None,
    ) -> dict[str, Any]:
        return {
            "event_id": _deterministic_uuid(rng),
            "event_time": event_time.isoformat() if event_time is not None else None,
            "processing_time": processing_time.isoformat(),
            "lat": round(lat, 6) if lat is not None else None,
            "lon": round(lon, 6) if lon is not None else None,
            "h3_cell_id": None,
            "signal_type": signal_type,
            "severity_hint": severity_hint,
            "sensor_value": round(sensor_value, 4) if sensor_value is not None else None,
            "source": str(rng.choice(_SOURCES)),
        }

    def _emit_anomaly_cluster(
        self,
        *,
        rng: np.random.Generator,
        events_with_arrival: list[tuple[datetime, int, dict[str, Any], dict[str, Any]]],
        seq_start: int,
        event_time: datetime,
        c_lat: float,
        c_lon: float,
    ) -> int:
        """Emit either a sudden burst, multi-type convergence, or borderline cluster."""
        seq = seq_start
        bucket_base = datetime.fromtimestamp((int(event_time.timestamp()) // 180) * 180, tz=UTC)
        pattern_roll = float(rng.random())

        if pattern_roll < 0.45:
            # Pattern 1: sudden burst in one bucket (high rate_5m, high acceleration, high report_count)
            cluster_size = int(rng.integers(4, 8))
            sig_type = str(
                rng.choice([SignalType.emergency_call.value, SignalType.urban_alert.value])
            )
            for i in range(cluster_size):
                ev_t = bucket_base + timedelta(seconds=int(i * 15 + rng.integers(0, 10)))
                proc_t = ev_t + timedelta(seconds=int(rng.integers(1, 3)))
                ev = self._make_event(
                    rng=rng,
                    event_time=ev_t,
                    processing_time=proc_t,
                    lat=float(c_lat + rng.normal(0.0, 0.0001)),
                    lon=float(c_lon + rng.normal(0.0, 0.0001)),
                    signal_type=sig_type,
                    severity_hint=int(rng.choice([4, 5])),
                    sensor_value=float(rng.uniform(95.0, 180.0)),
                )
                events_with_arrival.append((proc_t, seq, ev, {"dirt_class": None, "label": 1}))
                seq += 1
            return cluster_size

        if pattern_roll < 0.82:
            # Pattern 2: multi-type convergence within 10 min (high type_entropy + elevated rate)
            emitted = 0
            for idx, sig_type in enumerate(_SIGNAL_TYPES):
                reps = int(rng.integers(2, 4))
                for r in range(reps):
                    ev_t = bucket_base + timedelta(seconds=idx * 180 + r * 20)
                    proc_t = ev_t + timedelta(seconds=2)
                    ev = self._make_event(
                        rng=rng,
                        event_time=ev_t,
                        processing_time=proc_t,
                        lat=float(c_lat + rng.normal(0.0, 0.0001)),
                        lon=float(c_lon + rng.normal(0.0, 0.0001)),
                        signal_type=sig_type,
                        severity_hint=int(rng.choice([3, 4, 5])),
                        sensor_value=float(rng.uniform(80.0, 160.0)),
                    )
                    events_with_arrival.append((proc_t, seq, ev, {"dirt_class": None, "label": 1}))
                    seq += 1
                    emitted += 1
            return emitted

        # Pattern 3: borderline / ambiguous anomaly (2 types, moderate count -> exercises Stage 2)
        emitted = 0
        chosen_types = rng.choice(_SIGNAL_TYPES, size=2, replace=False)
        for idx, sig_type in enumerate(chosen_types):
            ev_t = bucket_base + timedelta(seconds=idx * 180 + int(rng.integers(5, 40)))
            proc_t = ev_t + timedelta(seconds=2)
            ev = self._make_event(
                rng=rng,
                event_time=ev_t,
                processing_time=proc_t,
                lat=float(c_lat + rng.normal(0.0, 0.0001)),
                lon=float(c_lon + rng.normal(0.0, 0.0001)),
                signal_type=str(sig_type),
                severity_hint=3,
                sensor_value=float(rng.uniform(70.0, 120.0)),
            )
            events_with_arrival.append((proc_t, seq, ev, {"dirt_class": None, "label": 1}))
            seq += 1
            emitted += 1
        return emitted

    def to_json(self, events: Iterable[dict[str, Any]], path: Path | None = None) -> Path:
        """Write events as NDJSON (one JSON object per line)."""
        target = path or (self.config.out_path / "events.ndjson")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            for ev in events:
                fh.write(json.dumps(ev, separators=(",", ":"), sort_keys=True) + "\n")
        return target

    def to_csv(self, events: Iterable[dict[str, Any]], path: Path | None = None) -> Path:
        """Write events as CSV with explicit header."""
        target = path or (self.config.out_path / "events.csv")
        target.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "event_id",
            "event_time",
            "processing_time",
            "lat",
            "lon",
            "h3_cell_id",
            "signal_type",
            "severity_hint",
            "sensor_value",
            "source",
        ]
        with target.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for ev in events:
                writer.writerow({k: ev.get(k) for k in fieldnames})
        return target

    def read(self, path: Path) -> list[dict[str, Any]]:
        """Read NDJSON or CSV events back into normalized Python dicts."""
        suffix = path.suffix.lower()
        if suffix in {".json", ".ndjson", ".jsonl"}:
            rows: list[dict[str, Any]] = []
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if stripped:
                        rows.append(json.loads(stripped))
            return rows

        if suffix == ".csv":
            rows = []
            with path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    rows.append(
                        {
                            "event_id": row["event_id"],
                            "event_time": row["event_time"] or None,
                            "processing_time": row["processing_time"] or None,
                            "lat": float(row["lat"]) if row["lat"] != "" else None,
                            "lon": float(row["lon"]) if row["lon"] != "" else None,
                            "h3_cell_id": row["h3_cell_id"] or None,
                            "signal_type": row["signal_type"] or None,
                            "severity_hint": int(row["severity_hint"])
                            if row["severity_hint"] != ""
                            else None,
                            "sensor_value": float(row["sensor_value"])
                            if row["sensor_value"] != ""
                            else None,
                            "source": row["source"] or None,
                        }
                    )
            return rows

        raise ValueError(f"Unsupported replay file extension: {path.suffix!r}")
