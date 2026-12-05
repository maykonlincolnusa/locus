"""End-to-end Locus ML training pipeline with leave-one-zone-out spatial validation.

Executes DirtyReplay -> Bronze -> Silver -> Gold -> Spatial Split -> Stage 1
(Sklearn) -> Stage 2 (Keras Autoencoder, normal-only) -> TriageRouter evaluation
on unseen zones -> DriftMonitor check, and prints a structured portfolio report.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import boto3
import h3
import numpy as np
from pydantic import BaseModel, ConfigDict
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from locus.data_pipeline.dirty_replay import DirtyReplay, DirtyReplayConfig
from locus.data_pipeline.features import FEATURE_NAMES, FeatureVector
from locus.data_pipeline.medallion import AwsStorageBackend, LocalStorageBackend, MedallionPipeline
from locus.ml.drift_monitor import DriftMonitor
from locus.ml.stage1_sklearn import Stage1Model
from locus.ml.stage2_autoencoder import Stage2Autoencoder
from locus.ml.triage_router import TriageRouter
from locus.shared.schemas import Severity


class SplitReport(BaseModel):
    """Summary of a leak-free leave-one-zone-out spatial split."""

    model_config = ConfigDict(frozen=True)

    train_rows: int
    test_rows: int
    holdout_fraction_actual: float
    train_cells: list[str]
    test_cells: list[str]
    train_zones: list[str]
    test_zones: list[str]
    zone_overlap: int


def spatial_split(
    vectors: list[FeatureVector],
    *,
    seed: int = 42,
    holdout_fraction: float = 0.20,
    zone_resolution: int = 6,
) -> tuple[list[FeatureVector], list[FeatureVector], SplitReport]:
    """Split Gold FeatureVectors by H3 parent zone so test cells are strictly unseen."""
    if len(vectors) < 2:
        raise ValueError("Need at least 2 FeatureVectors for spatial_split")

    by_zone: dict[str, list[FeatureVector]] = defaultdict(list)
    for fv in vectors:
        zone = h3.cell_to_parent(fv.h3_cell_id, zone_resolution)
        by_zone[zone].append(fv)

    # Fallback to cell-level grouping if all events fall into one coarse parent zone.
    if len(by_zone) < 2:
        by_zone = defaultdict(list)
        for fv in vectors:
            by_zone[fv.h3_cell_id].append(fv)
        if len(by_zone) < 2:
            raise ValueError("Need at least 2 distinct spatial cells/zones for spatial_split")

    zones = sorted(by_zone)
    rng = np.random.default_rng(seed)
    perm_indices = rng.permutation(len(zones))
    shuffled_zones = [zones[int(i)] for i in perm_indices]

    target_test = max(1, int(np.ceil(len(vectors) * holdout_fraction)))
    test_zones: list[str] = []
    test_rows: list[FeatureVector] = []
    train_zones: list[str] = []
    train_rows: list[FeatureVector] = []

    for idx, zone in enumerate(shuffled_zones):
        remaining_zones = len(shuffled_zones) - idx - 1
        if len(test_rows) < target_test and remaining_zones >= 1:
            test_zones.append(zone)
            test_rows.extend(by_zone[zone])
        else:
            train_zones.append(zone)
            train_rows.extend(by_zone[zone])

    train_cells = sorted({v.h3_cell_id for v in train_rows})
    test_cells = sorted({v.h3_cell_id for v in test_rows})
    overlap = set(train_cells) & set(test_cells)
    assert not overlap, f"Spatial zone leakage detected across cells: {overlap}"

    report = SplitReport(
        train_rows=len(train_rows),
        test_rows=len(test_rows),
        holdout_fraction_actual=round(len(test_rows) / len(vectors), 4),
        train_cells=train_cells,
        test_cells=test_cells,
        train_zones=sorted(train_zones),
        test_zones=sorted(test_zones),
        zone_overlap=len(overlap),
    )
    return train_rows, test_rows, report


def _build_localstack_backend() -> AwsStorageBackend:
    endpoint = os.environ.get("AWS_ENDPOINT_URL", "http://localhost:4566")
    region = os.environ.get("AWS_REGION", "us-east-1")
    creds = {
        "aws_access_key_id": os.environ.get("AWS_ACCESS_KEY_ID", "test"),
        "aws_secret_access_key": os.environ.get("AWS_SECRET_ACCESS_KEY", "test"),
    }
    return AwsStorageBackend(
        s3=boto3.client("s3", endpoint_url=endpoint, region_name=region, **creds),
        sqs=boto3.client("sqs", endpoint_url=endpoint, region_name=region, **creds),
        dynamodb=boto3.client("dynamodb", endpoint_url=endpoint, region_name=region, **creds),
    )


def _measure_stage1_latency(
    stage1: Stage1Model, matrix: np.ndarray, n_samples: int = 200
) -> dict[str, float]:
    n = min(n_samples, len(matrix))
    for i in range(min(5, len(matrix))):
        stage1.predict(matrix[i])
    latencies: list[float] = []
    for i in range(n):
        t0 = time.perf_counter()
        stage1.predict(matrix[i % len(matrix)])
        latencies.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(latencies, dtype=np.float64)
    return {
        "samples": n,
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
    }


def _vector_dict(matrix: np.ndarray) -> dict[str, np.ndarray]:
    return {name: matrix[:, idx] for idx, name in enumerate(FEATURE_NAMES)}


def run_training(
    *,
    seed: int = 42,
    n_events: int = 20_000,
    use_localstack: bool = False,
    data_dir: Path = Path("data/training_run"),
    artifacts_dir: Path = Path("artifacts"),
) -> dict[str, Any]:
    """Run the full Medallion + Two-Stage ML + Drift validation pipeline."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dirty replay (JSON + CSV)
    cfg = DirtyReplayConfig(seed=seed, n_events=n_events, out_path=data_dir)
    replay = DirtyReplay(cfg)
    bundle = replay.generate_bundle()
    json_path = replay.to_json(bundle.events, data_dir / "events.ndjson")
    csv_path = replay.to_csv(bundle.events, data_dir / "events.csv")
    json_rows = replay.read(json_path)
    csv_rows = replay.read(csv_path)
    assert len(json_rows) == len(csv_rows) == len(bundle.events)

    # 2. Medallion pipeline: Bronze -> Silver -> Gold
    backend = (
        _build_localstack_backend() if use_localstack else LocalStorageBackend(data_dir / "lake")
    )
    pipeline = MedallionPipeline(backend=backend)

    bronze_first = pipeline.bronze_append(json_rows, source_id="dirty_replay_json")
    bronze_replay = pipeline.bronze_append(json_rows, source_id="dirty_replay_json")
    assert bronze_first.written and not bronze_first.replayed
    assert bronze_replay.replayed and not bronze_replay.written

    labels_by_id = {ev_id: int(meta["label"]) for ev_id, meta in bundle.manifest.items()}
    silver_res = pipeline.silver_refine(json_rows, labels_by_event_id=labels_by_id)
    gold_res = pipeline.gold_materialize(silver_res.incidents)

    # Verify offline Parquet vs online store parity
    offline_vectors = pipeline.read_gold_parquet(gold_res.parquet_keys)
    assert len(offline_vectors) == len(gold_res.feature_vectors)
    sample_check = min(20, len(offline_vectors))
    for fv in offline_vectors[:sample_check]:
        online_fv = backend.get_online_feature(fv.incident_id)
        assert online_fv is not None
        assert np.allclose(fv.to_array(), online_fv.to_array(), atol=0.0)

    # 3. Leak-free leave-one-zone-out spatial split
    labeled_vectors = [fv for fv in gold_res.feature_vectors if fv.label is not None]
    train_vecs, test_vecs, split_report = spatial_split(
        labeled_vectors, seed=seed, holdout_fraction=0.20, zone_resolution=6
    )

    x_train = np.vstack([v.to_array() for v in train_vecs])
    y_train = np.array([int(v.label or 0) for v in train_vecs], dtype=np.int64)
    x_test = np.vstack([v.to_array() for v in test_vecs])
    y_test = np.array([int(v.label or 0) for v in test_vecs], dtype=np.int64)

    # 4. Stage 1 training (fast tabular filter)
    stage1_path = artifacts_dir / "stage1_sklearn.joblib"
    Stage1Model.train(
        x_train,
        y_train,
        training_data_version=f"gold-seed-{seed}",
        seed=seed,
        artifact_path=stage1_path,
    )

    # 5. Stage 2 training (normal-only autoencoder + validation percentile calibration)
    normal_train = x_train[y_train == 0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(normal_train))
    val_count = max(32, int(len(normal_train) * 0.2))
    val_idx = perm[:val_count]
    fit_idx = perm[val_count:]
    if len(fit_idx) < 32:
        fit_idx = perm
        val_idx = perm

    stage2_model_path = artifacts_dir / "stage2_autoencoder.keras"
    stage2_sidecar_path = artifacts_dir / "stage2_threshold.json"
    Stage2Autoencoder.train(
        normal_train[fit_idx],
        normal_train[val_idx],
        training_data_version=f"gold-normal-seed-{seed}",
        percentile=95,
        critical_percentile=99,
        seed=seed,
        max_epochs=80,
        patience=5,
        model_path=stage2_model_path,
        sidecar_path=stage2_sidecar_path,
    )

    # 6. Evaluate reloaded artifacts on held-out unseen zones via TriageRouter
    reloaded_s1 = Stage1Model.load(stage1_path)
    reloaded_s2 = Stage2Autoencoder.load(stage2_model_path, stage2_sidecar_path)
    router = TriageRouter(reloaded_s1, reloaded_s2, routine_confidence_threshold=0.90)

    decisions = router.route_batch(x_test)
    n_test = len(decisions)
    n_resolved_s1 = sum(1 for d in decisions if d.resolved_at_stage1)
    pct_no_stage2 = round(100.0 * n_resolved_s1 / max(n_test, 1), 2)

    s1_scores = np.array([d.stage1.anomaly_score for d in decisions], dtype=np.float64)
    s1_preds = np.array(
        [1 if d.stage1.classification == "suspicious" else 0 for d in decisions],
        dtype=np.int64,
    )
    cascade_preds = np.array(
        [0 if d.severity is Severity.LOW else 1 for d in decisions],
        dtype=np.int64,
    )

    # Stage 2 error distribution across ALL test points for transparency
    all_s2_scores = reloaded_s2.score_batch(x_test)
    all_s2_err = np.array([r.reconstruction_error for r in all_s2_scores], dtype=np.float64)
    norm_err = all_s2_err[y_test == 0]
    anom_err = all_s2_err[y_test == 1]

    s1_latency = _measure_stage1_latency(reloaded_s1, x_test, n_samples=200)

    # 7. DriftMonitor check (permuted baseline vs synthetic +3 sigma shift)
    baseline_dict = _vector_dict(x_train)
    monitor = DriftMonitor(baseline_dict, psi_alert_threshold=0.25, ks_significance=0.05)

    perm_idx = rng.permutation(len(x_train))
    unshifted_batch = _vector_dict(x_train[perm_idx])
    unshifted_alerts = monitor.evaluate(unshifted_batch)

    shifted_matrix = x_test.copy()
    rate5_col = FEATURE_NAMES.index("rate_5m")
    accel_col = FEATURE_NAMES.index("acceleration")
    shifted_matrix[:, rate5_col] += 3.0 * max(float(np.std(x_train[:, rate5_col])), 0.5)
    shifted_matrix[:, accel_col] += 3.0 * max(float(np.std(x_train[:, accel_col])), 0.5)
    shifted_alerts = monitor.evaluate(_vector_dict(shifted_matrix))

    report: dict[str, Any] = {
        "seed": seed,
        "medallion_cleaning": {
            "total_raw_events": silver_res.n_input,
            "valid_events": silver_res.n_valid,
            "dlq_events": silver_res.n_dlq,
            "dlq_pct": round(100.0 * silver_res.n_dlq / max(silver_res.n_input, 1), 2),
            "dlq_by_reason": silver_res.dlq_by_reason,
            "deduplicated_reports": silver_res.n_deduplicated_reports,
            "dedup_pct": round(
                100.0 * silver_res.n_deduplicated_reports / max(silver_res.n_valid, 1), 2
            ),
            "canonical_incidents": silver_res.n_canonical_incidents,
            "clean_gold_rows": gold_res.n_gold_rows,
            "bronze_replay_idempotent": bronze_replay.replayed,
        },
        "spatial_split": split_report.model_dump(),
        "unseen_zone_metrics": {
            "test_samples": n_test,
            "test_anomalies": int(np.sum(y_test == 1)),
            "stage1": {
                "pr_auc": round(float(average_precision_score(y_test, s1_scores)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, s1_scores)), 4),
                "f1": round(float(f1_score(y_test, s1_preds, zero_division=0)), 4),
                "precision": round(float(precision_score(y_test, s1_preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, s1_preds, zero_division=0)), 4),
                "single_event_latency": s1_latency,
            },
            "cascade": {
                "f1": round(float(f1_score(y_test, cascade_preds, zero_division=0)), 4),
                "precision": round(
                    float(precision_score(y_test, cascade_preds, zero_division=0)), 4
                ),
                "recall": round(float(recall_score(y_test, cascade_preds, zero_division=0)), 4),
                "resolved_at_stage1": n_resolved_s1,
                "stage2_invocations": router.last_batch_stage2_invocations,
                "pct_resolved_without_stage2": pct_no_stage2,
                "severity_counts": {
                    sev.value: sum(1 for d in decisions if d.severity is sev) for sev in Severity
                },
            },
            "stage2_reconstruction_error": {
                "threshold_medium": round(reloaded_s2.threshold_medium, 6),
                "threshold_critical": round(reloaded_s2.threshold_critical, 6),
                "normal_p50": round(float(np.percentile(norm_err, 50)), 6)
                if norm_err.size
                else 0.0,
                "normal_p95": round(float(np.percentile(norm_err, 95)), 6)
                if norm_err.size
                else 0.0,
                "anomaly_p50": round(float(np.percentile(anom_err, 50)), 6)
                if anom_err.size
                else 0.0,
                "anomaly_p95": round(float(np.percentile(anom_err, 95)), 6)
                if anom_err.size
                else 0.0,
            },
        },
        "drift_monitor": {
            "unshifted_alerts": len(unshifted_alerts),
            "shifted_alerts": [
                {
                    "feature": a.feature,
                    "psi": round(a.psi, 4),
                    "ks_statistic": round(a.ks_statistic, 4),
                    "ks_pvalue": float(f"{a.ks_pvalue:.3e}"),
                    "reason": a.reason,
                }
                for a in shifted_alerts
            ],
        },
        "artifacts": {
            "stage1": str(stage1_path),
            "stage2_model": str(stage2_model_path),
            "stage2_threshold": str(stage2_sidecar_path),
        },
    }

    report_path = artifacts_dir / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def _print_report(report: dict[str, Any]) -> None:
    med = report["medallion_cleaning"]
    sp = report["spatial_split"]
    m = report["unseen_zone_metrics"]
    s1 = m["stage1"]
    cas = m["cascade"]
    s2e = m["stage2_reconstruction_error"]
    dr = report["drift_monitor"]

    print("\n=== 1. Medallion Cleaning Report ===")
    print(
        f"Raw events: {med['total_raw_events']} | Valid: {med['valid_events']} | "
        f"DLQ: {med['dlq_events']} ({med['dlq_pct']}%) | "
        f"Dedup merged: {med['deduplicated_reports']} ({med['dedup_pct']}%) | "
        f"Gold rows: {med['clean_gold_rows']}"
    )
    print(f"DLQ by reason: {med['dlq_by_reason']}")

    print("\n=== 2. Spatial Validation Split (Leave-One-Zone-Out) ===")
    print(
        f"Train rows: {sp['train_rows']} ({len(sp['train_cells'])} cells, {len(sp['train_zones'])} zones) | "
        f"Test rows: {sp['test_rows']} ({len(sp['test_cells'])} cells, {len(sp['test_zones'])} zones) | "
        f"Holdout: {sp['holdout_fraction_actual'] * 100:.1f}% | Zone overlap: {sp['zone_overlap']}"
    )

    print("\n=== 3. Two-Stage Cascade Metrics (Unseen Zones) ===")
    print(
        f"Stage 1 -> PR-AUC: {s1['pr_auc']} | ROC-AUC: {s1['roc_auc']} | "
        f"F1: {s1['f1']} (P={s1['precision']}, R={s1['recall']})"
    )
    lat = s1["single_event_latency"]
    print(
        f"Stage 1 Latency ({lat['samples']} samples) -> mean: {lat['mean_ms']} ms | p50: {lat['p50_ms']} ms | p95: {lat['p95_ms']} ms"
    )
    print(
        f"Cascade -> F1: {cas['f1']} (P={cas['precision']}, R={cas['recall']}) | "
        f"Resolved at Stage 1: {cas['pct_resolved_without_stage2']}% ({cas['resolved_at_stage1']}/{m['test_samples']}) | "
        f"Stage 2 invocations: {cas['stage2_invocations']}"
    )
    print(f"Cascade severity counts: {cas['severity_counts']}")
    print(
        f"Stage 2 MSE -> thresholds(MED={s2e['threshold_medium']}, CRIT={s2e['threshold_critical']}) | "
        f"normal(p50={s2e['normal_p50']}, p95={s2e['normal_p95']}) | "
        f"anomaly(p50={s2e['anomaly_p50']}, p95={s2e['anomaly_p95']})"
    )

    print("\n=== 4. Drift Monitor Report ===")
    print(f"Unshifted permuted baseline alerts: {dr['unshifted_alerts']}")
    print(f"Synthetic +3sigma shift alerts ({len(dr['shifted_alerts'])}):")
    for alert in dr["shifted_alerts"]:
        print(
            f"  - {alert['feature']}: PSI={alert['psi']} KS={alert['ks_statistic']} "
            f"(p={alert['ks_pvalue']}) [{alert['reason']}]"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Locus two-stage ML pipeline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-events", type=int, default=20_000)
    parser.add_argument("--localstack", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data/training_run"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args(argv)

    report = run_training(
        seed=args.seed,
        n_events=args.n_events,
        use_localstack=args.localstack,
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
    )
    _print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
