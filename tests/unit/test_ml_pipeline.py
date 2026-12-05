"""Unit & property tests for Stage 1, Stage 2 Autoencoder, DriftMonitor, TriageRouter, and spatial_split."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import h3
import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from scripts.train_locus_ml import spatial_split

from locus.data_pipeline.features import FEATURE_NAMES, FeatureVector
from locus.ml.drift_monitor import DriftMonitor
from locus.ml.stage1_sklearn import Stage1Model
from locus.ml.stage2_autoencoder import Stage2Autoencoder
from locus.ml.triage_router import TriageRouter
from locus.shared.schemas import Severity


def _synthetic_features(seed: int = 42, n: int = 300) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_norm = int(n * 0.8)
    n_anom = n - n_norm

    norm = rng.normal(
        loc=[0.3, 0.25, 0.05, 0.1, 1.0, 0.0, 0.5, 2.0, 3.0],
        scale=[0.1, 0.08, 0.05, 0.1, 0.2, 0.5, 0.5, 1.5, 1.0],
        size=(n_norm, len(FEATURE_NAMES)),
    )
    anom = rng.normal(
        loc=[2.2, 1.1, 1.1, 1.2, 5.0, 0.0, 0.5, 2.0, 3.0],
        scale=[0.3, 0.2, 0.2, 0.2, 1.0, 0.5, 0.5, 1.5, 1.0],
        size=(n_anom, len(FEATURE_NAMES)),
    )
    x = np.vstack([norm, anom])
    y = np.array([0] * n_norm + [1] * n_anom, dtype=np.int64)
    return x, y


def test_stage1_joblib_roundtrip_and_latency(tmp_path: Path) -> None:
    x, y = _synthetic_features(seed=7, n=250)
    artifact = tmp_path / "stage1.joblib"
    s1 = Stage1Model.train(x, y, seed=7, artifact_path=artifact)
    loaded = Stage1Model.load(artifact)

    orig_preds = s1.predict_batch(x)
    load_preds = loaded.predict_batch(x)
    assert [p.classification for p in orig_preds] == [p.classification for p in load_preds]
    assert np.allclose(
        [p.anomaly_score for p in orig_preds],
        [p.anomaly_score for p in load_preds],
        atol=0.0,
    )

    # Warm up and verify single-event p95 < 5 ms
    for i in range(5):
        loaded.predict(x[i])
    latencies = []
    for i in range(60):
        t0 = time.perf_counter()
        loaded.predict(x[i])
        latencies.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.percentile(latencies, 95)) < 5.0


def test_stage2_keras_sidecar_roundtrip(tmp_path: Path) -> None:
    x, y = _synthetic_features(seed=11, n=320)
    normal = x[y == 0]
    m_path = tmp_path / "s2.keras"
    s_path = tmp_path / "s2.json"

    s2 = Stage2Autoencoder.train(
        normal[:180],
        normal[180:],
        seed=11,
        max_epochs=15,
        patience=3,
        model_path=m_path,
        sidecar_path=s_path,
    )
    loaded = Stage2Autoencoder.load(m_path, s_path)

    orig_scores = s2.score_batch(x[:50])
    load_scores = loaded.score_batch(x[:50])
    assert np.allclose(
        [r.reconstruction_error for r in orig_scores],
        [r.reconstruction_error for r in load_scores],
        atol=1e-6,
    )
    assert [r.severity_band for r in orig_scores] == [r.severity_band for r in load_scores]


def test_triage_router_cascade_accounting_and_failsafe(tmp_path: Path) -> None:
    x, y = _synthetic_features(seed=13, n=260)
    s1 = Stage1Model.train(x, y, seed=13, artifact_path=tmp_path / "s1.joblib")
    s2 = Stage2Autoencoder.train(
        x[y == 0][:140],
        x[y == 0][140:],
        seed=13,
        max_epochs=12,
        model_path=tmp_path / "s2.keras",
        sidecar_path=tmp_path / "s2.json",
    )

    router = TriageRouter(s1, s2, routine_confidence_threshold=0.90)
    d1 = router.route_batch(x[:80])
    d2 = router.route_batch(x[:80])

    resolved_s1 = sum(1 for d in d1 if d.resolved_at_stage1)
    assert router.last_batch_stage2_invocations == len(d1) - resolved_s1
    assert [d.severity for d in d1] == [d.severity for d in d2]

    # Failure injection on Stage 2 -> fail-safe MEDIUM, never dropped
    class _BrokenStage2:
        def score(self, vector: FeatureVector | np.ndarray):
            raise RuntimeError("stage2 corrupted")

        def score_batch(self, matrix: np.ndarray):
            raise RuntimeError("stage2 corrupted")

    degraded_router = TriageRouter(s1, _BrokenStage2(), routine_confidence_threshold=0.90)
    anom_row = x[y == 1][0]
    dec = degraded_router.route(anom_row)
    assert dec.severity is Severity.MEDIUM
    assert dec.degraded is True
    assert degraded_router.stage2_degraded_total == 1


def test_drift_monitor_perm_vs_shift_and_determinism() -> None:
    x, _ = _synthetic_features(seed=21, n=300)
    baseline = {name: x[:, idx] for idx, name in enumerate(FEATURE_NAMES)}
    monitor = DriftMonitor(baseline)

    rng = np.random.default_rng(21)
    perm = rng.permutation(len(x))
    permuted = {name: vals[perm] for name, vals in baseline.items()}
    assert monitor.evaluate(permuted) == []

    shifted = {name: vals.copy() for name, vals in baseline.items()}
    shifted["rate_5m"] = shifted["rate_5m"] + 3.0
    alerts_1 = monitor.evaluate(shifted)
    alerts_2 = monitor.evaluate(shifted)
    assert alerts_1 == alerts_2
    assert any(a.feature == "rate_5m" for a in alerts_1)
    assert all(a.psi >= 0.0 and 0.0 <= a.ks_pvalue <= 1.0 for a in alerts_1)


@given(
    shift=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=20)
def test_psi_always_non_negative(shift: float) -> None:
    rng = np.random.default_rng(99)
    base = rng.normal(0.0, 1.0, size=100)
    actual = base + shift
    val = DriftMonitor.psi(base, actual)
    assert val >= 0.0


def test_spatial_split_zero_zone_leakage() -> None:
    coords = [
        (-23.50, -46.80),
        (-23.52, -46.70),
        (-23.58, -46.60),
        (-23.65, -46.50),
        (-23.72, -46.42),
    ]
    base_t = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    vectors: list[FeatureVector] = []
    for z_idx, (lat, lon) in enumerate(coords):
        cell = h3.latlng_to_cell(lat, lon, 9)
        for j in range(10):
            vectors.append(
                FeatureVector(
                    incident_id=f"inc-{z_idx}-{j}",
                    h3_cell_id=cell,
                    bucket_start=base_t + timedelta(minutes=j * 3),
                    values={name: float(j + 1) for name in FEATURE_NAMES},
                    label=1 if j % 5 == 0 else 0,
                )
            )

    for seed in (1, 7, 42):
        train_v, test_v, report = spatial_split(vectors, seed=seed, holdout_fraction=0.20)
        assert report.zone_overlap == 0
        assert report.holdout_fraction_actual >= 0.20
        assert set(report.train_cells).isdisjoint(set(report.test_cells))
        assert len(train_v) + len(test_v) == len(vectors)
