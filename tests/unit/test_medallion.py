"""Unit & property tests for Medallion Bronze/Silver/Gold and FeatureExtractor."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import h3
import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from locus.data_pipeline.features import (
    FEATURE_NAMES,
    CanonicalIncident,
    CellHistory,
    extract_features,
    make_incident_id,
)
from locus.data_pipeline.medallion import LocalStorageBackend, MedallionPipeline
from locus.shared.schemas import SignalType

SP_LAT, SP_LON = -23.5505, -46.6333
SP_CELL = h3.latlng_to_cell(SP_LAT, SP_LON, 9)
SP_CELL_2 = h3.latlng_to_cell(-23.5605, -46.6433, 9)


def _ev(
    event_id: str,
    event_time: datetime,
    *,
    lat: float | None = SP_LAT,
    lon: float | None = SP_LON,
    signal_type: str | None = SignalType.emergency_call.value,
    sensor_value: float | None = 42.0,
    cell: str | None = None,
) -> dict:
    return {
        "event_id": event_id,
        "event_time": event_time.isoformat() if event_time is not None else None,
        "lat": lat,
        "lon": lon,
        "h3_cell_id": cell,
        "signal_type": signal_type,
        "severity_hint": 2,
        "sensor_value": sensor_value,
        "source": "test_feed",
    }


def test_bronze_append_and_idempotent_replay(tmp_path: Path) -> None:
    backend = LocalStorageBackend(tmp_path)
    pipe = MedallionPipeline(backend)
    t0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    batch = [_ev("e1", t0), _ev("e2", t0 + timedelta(seconds=10))]

    r1 = pipe.bronze_append(batch, source_id="sim")
    assert r1.written is True
    assert r1.replayed is False
    before_bytes = backend.get_bytes(r1.object_key)
    keys_before = backend.list_keys("bronze/")

    r2 = pipe.bronze_append(batch, source_id="sim")
    assert r2.written is False
    assert r2.replayed is True
    assert r2.batch_id == r1.batch_id
    assert backend.get_bytes(r1.object_key) == before_bytes
    assert backend.list_keys("bronze/") == keys_before


def test_silver_dirt_class_dlq_reasons(tmp_path: Path) -> None:
    backend = LocalStorageBackend(tmp_path)
    pipe = MedallionPipeline(backend, dedup_window_s=180, watermark_s=300)
    t0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)

    events = [
        _ev("bad-coords-zero", t0, lat=0.0, lon=0.0),
        _ev("bad-coords-oob", t0, lat=10.0, lon=10.0),
        _ev("null-signal", t0, signal_type=None),
        _ev("outlier", t0, sensor_value=5000.0),
        _ev("anchor", t0 + timedelta(minutes=20)),
        # Bucket [12:00, 12:03) closed once anchor at 12:20 sets watermark = 12:15
        _ev("too-late", t0 + timedelta(seconds=10)),
    ]

    res = pipe.silver_refine(events, write_parquet=False)
    reasons_by_id = {env.event_id: env.reason for env in res.dlq_envelopes}

    assert reasons_by_id["bad-coords-zero"] == "invalid_coordinates"
    assert reasons_by_id["bad-coords-oob"] == "invalid_coordinates"
    assert reasons_by_id["null-signal"] == "null_not_allowed"
    assert reasons_by_id["outlier"] == "sensor_outlier"
    assert reasons_by_id["too-late"] == "late_event_beyond_watermark"
    assert res.n_canonical_incidents == 1
    assert res.incidents[0].report_count == 1


def test_silver_duplicate_burst_conservation_and_watermark_boundary(tmp_path: Path) -> None:
    backend = LocalStorageBackend(tmp_path)
    pipe = MedallionPipeline(backend, dedup_window_s=180, watermark_s=300)
    bucket = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)

    # Burst of 15 events in same (cell, signal_type, 180s bucket)
    burst = [_ev(f"b-{i}", bucket + timedelta(seconds=i * 5)) for i in range(15)]
    # Within-watermark late arrival (anchor at 12:06 -> watermark 12:01; bucket_end is 12:03 -> still open)
    anchor = _ev("anchor-within", bucket + timedelta(minutes=6))
    within_tol = _ev("within-tol", bucket + timedelta(seconds=100))

    res = pipe.silver_refine([*burst, anchor, within_tol], write_parquet=False)
    assert res.n_dlq == 0
    assert sum(inc.report_count for inc in res.incidents) == 17
    burst_inc = next(inc for inc in res.incidents if inc.bucket_start == bucket)
    assert burst_inc.report_count == 16


def test_silver_idempotency_and_cell_interleaving_confluence(tmp_path: Path) -> None:
    t0 = datetime(2026, 6, 1, 14, 0, tzinfo=UTC)
    cell_a = [
        _ev(f"a-{i}", t0 + timedelta(seconds=i * 30), lat=-23.55, lon=-46.63) for i in range(4)
    ]
    cell_b = [
        _ev(f"b-{i}", t0 + timedelta(seconds=i * 45), lat=-23.58, lon=-46.66) for i in range(4)
    ]
    interleaved = [x for pair in zip(cell_a, cell_b, strict=True) for x in pair]

    p1 = MedallionPipeline(LocalStorageBackend(tmp_path / "p1"))
    p2 = MedallionPipeline(LocalStorageBackend(tmp_path / "p2"))

    r1_first = p1.silver_refine(interleaved, write_parquet=False)
    r1_second = p1.silver_refine(interleaved, write_parquet=False)
    assert [(i.incident_id, i.report_count) for i in r1_first.incidents] == [
        (i.incident_id, i.report_count) for i in r1_second.incidents
    ]

    r_a = p2.silver_refine(cell_a, write_parquet=False)
    r_b = p2.silver_refine(cell_b, write_parquet=False)
    combined_isolated = sorted(
        [*r_a.incidents, *r_b.incidents],
        key=lambda inc: (inc.last_event_time, inc.h3_cell_id, inc.incident_id),
    )
    assert [(i.incident_id, i.report_count) for i in r1_first.incidents] == [
        (i.incident_id, i.report_count) for i in combined_isolated
    ]


def test_gold_feature_determinism_and_online_offline_parity(tmp_path: Path) -> None:
    backend = LocalStorageBackend(tmp_path)
    pipe = MedallionPipeline(backend)
    t0 = datetime(2026, 6, 1, 15, 0, tzinfo=UTC)

    incidents = [
        CanonicalIncident(
            incident_id=make_incident_id(SP_CELL, SignalType.traffic_sensor, t0),
            h3_cell_id=SP_CELL,
            signal_type=SignalType.traffic_sensor,
            bucket_start=t0,
            first_event_time=t0,
            last_event_time=t0 + timedelta(seconds=30),
            report_count=3,
            label=0,
        ),
        CanonicalIncident(
            incident_id=make_incident_id(
                SP_CELL, SignalType.emergency_call, t0 + timedelta(minutes=3)
            ),
            h3_cell_id=SP_CELL,
            signal_type=SignalType.emergency_call,
            bucket_start=t0 + timedelta(minutes=3),
            first_event_time=t0 + timedelta(minutes=3),
            last_event_time=t0 + timedelta(minutes=4),
            report_count=5,
            label=1,
        ),
    ]

    gold = pipe.gold_materialize(incidents)
    offline = pipe.read_gold_parquet(gold.parquet_keys)
    by_id_offline = {fv.incident_id: fv for fv in offline}

    for fv in gold.feature_vectors:
        assert tuple(fv.values.keys()) == FEATURE_NAMES
        online = backend.get_online_feature(fv.incident_id)
        assert online is not None
        off = by_id_offline[fv.incident_id]
        assert np.array_equal(off.to_array(), online.to_array())
        assert off.label == online.label


@given(
    reports=st.integers(min_value=1, max_value=20),
    minute_offset=st.integers(min_value=0, max_value=59),
)
@settings(max_examples=25)
def test_extract_features_bit_identical(reports: int, minute_offset: int) -> None:
    t0 = datetime(2026, 6, 1, 10, minute_offset, tzinfo=UTC)
    inc = CanonicalIncident(
        incident_id=make_incident_id(SP_CELL_2, SignalType.urban_alert, t0),
        h3_cell_id=SP_CELL_2,
        signal_type=SignalType.urban_alert,
        bucket_start=t0,
        first_event_time=t0,
        last_event_time=t0,
        report_count=reports,
    )
    hist = CellHistory()
    hist.observe(inc)
    fv1 = extract_features(inc, hist)
    fv2 = extract_features(inc, hist)
    assert fv1 == fv2
    assert np.array_equal(fv1.to_array(), fv2.to_array())
