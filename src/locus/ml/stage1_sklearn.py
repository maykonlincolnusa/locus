"""Stage 1 fast tabular anomaly filter (< 5 ms p95 per event).

Wraps a Scikit-learn ``Pipeline(RobustScaler, HistGradientBoostingClassifier)``
(or calibrated ``IsolationForest`` when no labels are available) with strict
schema validation and joblib bundle persistence.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from pydantic import BaseModel, ConfigDict
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from locus.data_pipeline.features import FEATURE_NAMES, FeatureVector

STAGE1_ARTIFACT = Path("artifacts/stage1_sklearn.joblib")


class ModelMetadata(BaseModel):
    """Metadata persisted inside the Stage 1 joblib artifact."""

    model_config = ConfigDict(frozen=True)

    model_version: str
    training_data_version: str
    trained_at: str
    seed: int
    feature_names: list[str]
    mode: Literal["supervised", "unsupervised"] = "supervised"


class Stage1Result(BaseModel):
    """Single-event Stage 1 inference result."""

    model_config = ConfigDict(frozen=True)

    classification: Literal["routine", "suspicious"]
    confidence: float
    anomaly_score: float
    latency_ms: float
    model_version: str


def build_stage1(
    seed: int = 42,
    mode: Literal["supervised", "unsupervised"] = "supervised",
) -> Pipeline:
    """Construct the sklearn Stage 1 pipeline."""
    if mode == "unsupervised":
        return Pipeline(
            [
                ("scaler", RobustScaler()),
                ("clf", IsolationForest(random_state=seed, contamination=0.12, n_estimators=150)),
            ]
        )
    return Pipeline(
        [
            ("scaler", RobustScaler()),
            (
                "clf",
                HistGradientBoostingClassifier(
                    random_state=seed,
                    max_iter=80,
                    max_depth=5,
                    learning_rate=0.1,
                ),
            ),
        ]
    )


def _to_row_matrix(vector: FeatureVector | np.ndarray) -> np.ndarray:
    if isinstance(vector, FeatureVector):
        return vector.to_array().reshape(1, -1)
    arr = np.asarray(vector, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr


class Stage1Model:
    """Fast tabular Stage 1 classifier with versioned joblib persistence."""

    def __init__(
        self,
        pipeline: Pipeline,
        metadata: ModelMetadata,
        artifact_path: Path | str = STAGE1_ARTIFACT,
    ) -> None:
        self.pipeline = pipeline
        self._metadata = metadata
        self.artifact_path = Path(artifact_path)

    @property
    def metadata(self) -> ModelMetadata:
        return self._metadata

    @classmethod
    def train(
        cls,
        features: np.ndarray,
        labels: np.ndarray | None = None,
        *,
        feature_names: list[str] | tuple[str, ...] = FEATURE_NAMES,
        training_data_version: str = "v1",
        seed: int = 42,
        mode: Literal["supervised", "unsupervised"] = "supervised",
        artifact_path: Path | str = STAGE1_ARTIFACT,
    ) -> Stage1Model:
        """Fit Stage 1 pipeline and persist the versioned joblib bundle."""
        f_names = list(feature_names)
        if f_names != list(FEATURE_NAMES):
            raise ValueError(f"feature_names must match Gold schema {list(FEATURE_NAMES)}")

        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(f_names):
            raise ValueError(
                f"Expected 2D feature matrix with {len(f_names)} columns, got {x.shape}"
            )

        effective_mode = mode
        if effective_mode == "supervised":
            if labels is None:
                raise ValueError("labels are required for supervised Stage 1 training")
            y = np.asarray(labels, dtype=np.int64)
            if len(np.unique(y)) < 2:
                effective_mode = "unsupervised"

        pipeline = build_stage1(seed=seed, mode=effective_mode)
        if effective_mode == "supervised":
            pipeline.fit(x, np.asarray(labels, dtype=np.int64))
        else:
            pipeline.fit(x)

        trained_at = datetime.now(UTC).isoformat()
        model_version = f"stage1-{effective_mode}-s{seed}-{trained_at[:19].replace(':', '')}"
        meta = ModelMetadata(
            model_version=model_version,
            training_data_version=training_data_version,
            trained_at=trained_at,
            seed=seed,
            feature_names=f_names,
            mode=effective_mode,
        )

        out_path = Path(artifact_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        bundle: dict[str, Any] = {
            "pipeline": pipeline,
            "feature_names": f_names,
            "training_data_version": training_data_version,
            "model_version": model_version,
            "trained_at": trained_at,
            "seed": seed,
            "mode": effective_mode,
        }
        joblib.dump(bundle, out_path)
        return cls(pipeline=pipeline, metadata=meta, artifact_path=out_path)

    @classmethod
    def load(cls, artifact_path: Path | str = STAGE1_ARTIFACT) -> Stage1Model:
        """Load joblib bundle and validate feature schema against Gold FEATURE_NAMES."""
        path = Path(artifact_path)
        bundle: dict[str, Any] = joblib.load(path)
        f_names = list(bundle["feature_names"])
        if f_names != list(FEATURE_NAMES):
            raise ValueError(
                f"Artifact feature_names {f_names} do not match Gold schema {list(FEATURE_NAMES)}"
            )
        meta = ModelMetadata(
            model_version=str(bundle["model_version"]),
            training_data_version=str(bundle["training_data_version"]),
            trained_at=str(bundle["trained_at"]),
            seed=int(bundle["seed"]),
            feature_names=f_names,
            mode=bundle.get("mode", "supervised"),
        )
        return cls(pipeline=bundle["pipeline"], metadata=meta, artifact_path=path)

    def _prob_anomalous(self, matrix: np.ndarray) -> np.ndarray:
        scaler = self.pipeline.named_steps["scaler"]
        clf = self.pipeline.named_steps["clf"]
        scaled = (matrix - scaler.center_) / scaler.scale_
        if self._metadata.mode == "supervised":
            probs = clf.predict_proba(scaled)
            return np.asarray(probs[:, 1], dtype=np.float64)
        # IsolationForest: negative decision_function means more anomalous
        raw_scores = -np.asarray(clf.decision_function(scaled), dtype=np.float64)
        return 1.0 / (1.0 + np.exp(-raw_scores * 4.0))

    def predict(self, vector: FeatureVector | np.ndarray) -> Stage1Result:
        """Classify a single FeatureVector or 1D array in < 5 ms p95."""
        t0 = time.perf_counter()
        row = _to_row_matrix(vector)
        prob_anom = float(self._prob_anomalous(row)[0])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if prob_anom >= 0.5:
            classification: Literal["routine", "suspicious"] = "suspicious"
            confidence = prob_anom
        else:
            classification = "routine"
            confidence = 1.0 - prob_anom
        return Stage1Result(
            classification=classification,
            confidence=float(confidence),
            anomaly_score=prob_anom,
            latency_ms=float(elapsed_ms),
            model_version=self._metadata.model_version,
        )

    def predict_batch(self, matrix: np.ndarray) -> list[Stage1Result]:
        """Classify a 2D feature matrix deterministically."""
        x = np.asarray(matrix, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f"Expected 2D matrix with {len(FEATURE_NAMES)} columns, got {x.shape}")
        t0 = time.perf_counter()
        probs = self._prob_anomalous(x)
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_event_ms = total_ms / max(len(x), 1)
        results: list[Stage1Result] = []
        for p in probs:
            prob_anom = float(p)
            if prob_anom >= 0.5:
                classification: Literal["routine", "suspicious"] = "suspicious"
                confidence = prob_anom
            else:
                classification = "routine"
                confidence = 1.0 - prob_anom
            results.append(
                Stage1Result(
                    classification=classification,
                    confidence=float(confidence),
                    anomaly_score=prob_anom,
                    latency_ms=float(per_event_ms),
                    model_version=self._metadata.model_version,
                )
            )
        return results
