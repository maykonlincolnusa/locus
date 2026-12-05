"""Stage 2 symmetric deep autoencoder for ambiguous and anomalous triage.

Trained exclusively on normal operational traffic with EarlyStopping on
``val_loss``. Reconstruction error (MSE) thresholds are calibrated at validation
percentiles (default p95 -> MEDIUM, p99 -> CRITICAL) and persisted in a JSON
sidecar alongside the ``.keras`` model artifact.
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
from pydantic import BaseModel, ConfigDict

from locus.data_pipeline.features import FEATURE_NAMES, FeatureVector
from locus.shared.schemas import Severity

STAGE2_MODEL_ARTIFACT = Path("artifacts/stage2_autoencoder.keras")
STAGE2_SIDECAR = Path("artifacts/stage2_threshold.json")


class Stage2Result(BaseModel):
    """Stage 2 reconstruction-error scoring output."""

    model_config = ConfigDict(frozen=True)

    reconstruction_error: float
    severity_band: Severity
    latency_ms: float
    model_version: str


def build_autoencoder(input_dim: int) -> keras.Model:
    """Build symmetric 32-16-8-16-32 dense autoencoder (swish/relu + L2 + dropout)."""
    reg = keras.regularizers.l2(1e-5)
    inputs = keras.Input(shape=(input_dim,), name="features")
    x = keras.layers.Dense(32, activation="swish", kernel_regularizer=reg)(inputs)
    x = keras.layers.Dense(16, activation="swish", kernel_regularizer=reg)(x)
    x = keras.layers.Dropout(0.1)(x)
    bottleneck = keras.layers.Dense(8, activation="relu", kernel_regularizer=reg)(x)
    x = keras.layers.Dense(16, activation="relu", kernel_regularizer=reg)(bottleneck)
    x = keras.layers.Dense(32, activation="swish", kernel_regularizer=reg)(x)
    outputs = keras.layers.Dense(input_dim, activation=None)(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="locus_stage2_autoencoder")
    model.compile(optimizer="adam", loss="mse")
    return model


class Stage2Autoencoder:
    """Normal-only autoencoder with calibrated percentile thresholds."""

    def __init__(
        self,
        model: keras.Model,
        *,
        scaler_mean: np.ndarray,
        scaler_scale: np.ndarray,
        threshold_medium: float,
        threshold_critical: float,
        sidecar: dict[str, Any],
    ) -> None:
        self.model = model
        self.scaler_mean = np.asarray(scaler_mean, dtype=np.float32)
        self.scaler_scale = np.asarray(scaler_scale, dtype=np.float32)
        self.threshold_medium = float(threshold_medium)
        self.threshold_critical = float(threshold_critical)
        self.sidecar = sidecar
        self.model_version = str(sidecar["model_version"])

    def _standardize(self, matrix: np.ndarray) -> np.ndarray:
        x = np.asarray(matrix, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        return (x - self.scaler_mean) / self.scaler_scale

    def _reconstruction_errors(self, matrix: np.ndarray) -> np.ndarray:
        x_norm = self._standardize(matrix)
        x_hat = self.model(x_norm, training=False).numpy()
        return np.mean((x_norm - x_hat) ** 2, axis=1).astype(np.float64)

    def _band_for_error(self, err: float) -> Severity:
        if err >= self.threshold_critical:
            return Severity.CRITICAL
        if err >= self.threshold_medium:
            return Severity.MEDIUM
        return Severity.LOW

    @classmethod
    def train(
        cls,
        normal_features: np.ndarray,
        val_features: np.ndarray,
        *,
        feature_names: list[str] | tuple[str, ...] = FEATURE_NAMES,
        training_data_version: str = "v1",
        percentile: int = 95,
        critical_percentile: int = 99,
        seed: int = 42,
        max_epochs: int = 100,
        patience: int = 5,
        batch_size: int = 64,
        model_path: Path | str = STAGE2_MODEL_ARTIFACT,
        sidecar_path: Path | str = STAGE2_SIDECAR,
    ) -> Stage2Autoencoder:
        """Train on normal-only features, calibrate validation percentile thresholds, and save."""
        f_names = list(feature_names)
        if f_names != list(FEATURE_NAMES):
            raise ValueError(f"feature_names must match Gold schema {list(FEATURE_NAMES)}")

        x_train = np.asarray(normal_features, dtype=np.float32)
        x_val = np.asarray(val_features, dtype=np.float32)
        if x_train.ndim != 2 or x_val.ndim != 2 or x_train.shape[1] != len(f_names):
            raise ValueError("Invalid feature matrix shape for Stage 2 training")

        keras.utils.set_random_seed(seed)

        scaler_mean = np.mean(x_train, axis=0)
        scaler_scale = np.std(x_train, axis=0)
        scaler_scale = np.where(scaler_scale < 1e-6, 1.0, scaler_scale)

        x_train_norm = (x_train - scaler_mean) / scaler_scale
        x_val_norm = (x_val - scaler_mean) / scaler_scale

        model = build_autoencoder(input_dim=len(f_names))
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
        )
        model.fit(
            x_train_norm,
            x_train_norm,
            validation_data=(x_val_norm, x_val_norm),
            epochs=max_epochs,
            batch_size=batch_size,
            shuffle=True,
            callbacks=[early_stop],
            verbose=0,
        )

        val_hat = model(x_val_norm, training=False).numpy()
        val_errors = np.mean((x_val_norm - val_hat) ** 2, axis=1).astype(np.float64)

        threshold_medium = float(np.percentile(val_errors, percentile))
        threshold_critical = float(
            max(threshold_medium, float(np.percentile(val_errors, critical_percentile)))
        )

        trained_at = datetime.now(UTC).isoformat()
        model_version = f"stage2-ae-s{seed}-{trained_at[:19].replace(':', '')}"
        sidecar: dict[str, Any] = {
            "model_version": model_version,
            "training_data_version": training_data_version,
            "percentile": percentile,
            "critical_percentile": critical_percentile,
            "threshold_medium": threshold_medium,
            "threshold_critical": threshold_critical,
            "val_error_stats": {
                "p50": float(np.percentile(val_errors, 50)),
                "p95": float(np.percentile(val_errors, 95)),
                "p99": float(np.percentile(val_errors, 99)),
                "mean": float(np.mean(val_errors)),
            },
            "input_dim": len(f_names),
            "feature_names": f_names,
            "scaler_mean": [float(v) for v in scaler_mean],
            "scaler_scale": [float(v) for v in scaler_scale],
            "seed": seed,
            "trained_at": trained_at,
        }

        m_path = Path(model_path)
        s_path = Path(sidecar_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        s_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(m_path)
        s_path.write_text(json.dumps(sidecar, indent=2, sort_keys=True), encoding="utf-8")

        return cls(
            model=model,
            scaler_mean=scaler_mean,
            scaler_scale=scaler_scale,
            threshold_medium=threshold_medium,
            threshold_critical=threshold_critical,
            sidecar=sidecar,
        )

    @classmethod
    def load(
        cls,
        model_path: Path | str = STAGE2_MODEL_ARTIFACT,
        sidecar_path: Path | str = STAGE2_SIDECAR,
    ) -> Stage2Autoencoder:
        """Reload ``.keras`` model and ``stage2_threshold.json`` sidecar."""
        m_path = Path(model_path)
        s_path = Path(sidecar_path)
        sidecar = json.loads(s_path.read_text(encoding="utf-8"))
        if list(sidecar["feature_names"]) != list(FEATURE_NAMES):
            raise ValueError(
                f"Sidecar feature_names {sidecar['feature_names']} != {list(FEATURE_NAMES)}"
            )
        model = keras.saving.load_model(m_path)
        return cls(
            model=model,
            scaler_mean=np.array(sidecar["scaler_mean"], dtype=np.float32),
            scaler_scale=np.array(sidecar["scaler_scale"], dtype=np.float32),
            threshold_medium=float(sidecar["threshold_medium"]),
            threshold_critical=float(sidecar["threshold_critical"]),
            sidecar=sidecar,
        )

    def score(self, vector: FeatureVector | np.ndarray) -> Stage2Result:
        """Score a single FeatureVector or 1D array using reconstruction MSE."""
        t0 = time.perf_counter()
        arr = vector.to_array() if isinstance(vector, FeatureVector) else np.asarray(vector)
        err = float(self._reconstruction_errors(arr)[0])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return Stage2Result(
            reconstruction_error=err,
            severity_band=self._band_for_error(err),
            latency_ms=float(elapsed_ms),
            model_version=self.model_version,
        )

    def score_batch(self, matrix: np.ndarray) -> list[Stage2Result]:
        """Score a 2D feature matrix."""
        x = np.asarray(matrix, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f"Expected 2D matrix with {len(FEATURE_NAMES)} columns, got {x.shape}")
        t0 = time.perf_counter()
        errors = self._reconstruction_errors(x)
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_event_ms = total_ms / max(len(x), 1)
        return [
            Stage2Result(
                reconstruction_error=float(err),
                severity_band=self._band_for_error(float(err)),
                latency_ms=float(per_event_ms),
                model_version=self.model_version,
            )
            for err in errors
        ]
