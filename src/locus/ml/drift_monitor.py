"""Feature distribution drift monitor (PSI + two-sample KS test).

Alert-only by design: detects covariate shift against a reference baseline
without triggering autonomous retraining.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class DriftAlert:
    """Alert emitted when a feature violates PSI or KS drift thresholds."""

    feature: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    reason: str


class DriftMonitor:
    """Pure, deterministic feature drift detector using PSI and KS two-sample tests."""

    def __init__(
        self,
        baseline: Mapping[str, np.ndarray],
        *,
        psi_alert_threshold: float = 0.25,
        ks_significance: float = 0.05,
        psi_bins: int = 10,
    ) -> None:
        self.baseline = {
            name: np.asarray(vals, dtype=np.float64) for name, vals in baseline.items()
        }
        self.psi_alert_threshold = float(psi_alert_threshold)
        self.ks_significance = float(ks_significance)
        self.psi_bins = int(psi_bins)

    @staticmethod
    def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
        """Compute Population Stability Index over quantile bins of ``expected``.

        Guarded against empty, non-finite, or constant batches; always ``>= 0.0``.
        """
        exp = np.asarray(expected, dtype=np.float64)
        act = np.asarray(actual, dtype=np.float64)
        exp = exp[np.isfinite(exp)]
        act = act[np.isfinite(act)]
        if exp.size == 0 or act.size == 0:
            return 0.0

        quantiles = np.linspace(0.0, 1.0, max(2, bins) + 1)
        edges = np.quantile(exp, quantiles)
        edges = np.unique(edges)

        if edges.size < 2:
            # Constant baseline feature: compare exact match vs away from constant.
            c = float(edges[0])
            exp_match = float(np.mean(exp == c))
            act_match = float(np.mean(act == c))
            e_dist = np.array([max(exp_match, 1e-6), max(1.0 - exp_match, 1e-6)])
            a_dist = np.array([max(act_match, 1e-6), max(1.0 - act_match, 1e-6)])
        else:
            edges[0] = -np.inf
            edges[-1] = np.inf
            exp_counts, _ = np.histogram(exp, bins=edges)
            act_counts, _ = np.histogram(act, bins=edges)
            e_dist = exp_counts.astype(np.float64) / float(exp.size)
            a_dist = act_counts.astype(np.float64) / float(act.size)

        e_dist = np.maximum(e_dist, 1e-6)
        a_dist = np.maximum(a_dist, 1e-6)
        e_dist /= e_dist.sum()
        a_dist /= a_dist.sum()

        psi_val = float(np.sum((a_dist - e_dist) * np.log(a_dist / e_dist)))
        return max(0.0, psi_val)

    def evaluate(self, batch: Mapping[str, np.ndarray]) -> list[DriftAlert]:
        """Evaluate every shared feature with PSI and two-sample KS test."""
        alerts: list[DriftAlert] = []
        for feature in sorted(self.baseline):
            if feature not in batch:
                continue
            exp = self.baseline[feature]
            act = np.asarray(batch[feature], dtype=np.float64)
            exp = exp[np.isfinite(exp)]
            act = act[np.isfinite(act)]
            if exp.size < 2 or act.size < 2:
                continue

            psi_val = self.psi(exp, act, bins=self.psi_bins)
            ks_res = stats.ks_2samp(exp, act, method="auto")
            ks_stat = float(ks_res.statistic)
            ks_pval = float(ks_res.pvalue)

            if psi_val > self.psi_alert_threshold:
                alerts.append(
                    DriftAlert(
                        feature=feature,
                        psi=psi_val,
                        ks_statistic=ks_stat,
                        ks_pvalue=ks_pval,
                        reason="psi_above_threshold",
                    )
                )
            elif ks_pval < self.ks_significance:
                alerts.append(
                    DriftAlert(
                        feature=feature,
                        psi=psi_val,
                        ks_statistic=ks_stat,
                        ks_pvalue=ks_pval,
                        reason="ks_rejected",
                    )
                )
        return alerts
