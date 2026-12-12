"""Probabilistic evaluation: metrics that never threshold predictions, and Platt calibration."""

from typing import Any, Dict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

EPS = 1e-6


def _logit(p: Any) -> np.ndarray:
    """Return the logit of probabilities, clipped away from 0 and 1.

    Args:
        p: Array-like of probabilities.

    Returns:
        Array of log-odds.
    """
    clipped = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(clipped / (1 - clipped))


class PlattCalibrator:
    """Platt scaling: fits a logistic map from raw log-odds to calibrated probabilities."""

    def __init__(self) -> None:
        """Initialise an almost unregularised logistic map."""
        self._model = LogisticRegression(C=1e6, max_iter=1000)

    def fit(self, p: Any, y: Any) -> "PlattCalibrator":
        """Fit the calibration map on held-out predictions.

        Args:
            p: Raw predicted probabilities (validation set).
            y: True binary labels for the same rows.

        Returns:
            The fitted calibrator.
        """
        self._model.fit(_logit(p).reshape(-1, 1), np.asarray(y))
        return self

    def transform(self, p: Any) -> np.ndarray:
        """Return calibrated probabilities.

        Args:
            p: Raw predicted probabilities.

        Returns:
            Array of calibrated probabilities.
        """
        return self._model.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Compute the expected calibration error with equal-width bins.

    Args:
        y: True binary labels.
        p: Predicted probabilities.
        n_bins: Number of bins over [0, 1].

    Returns:
        Weighted mean absolute gap between predicted and observed rates.
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    n = len(y)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        count = int(mask.sum())
        if count > 0:
            total += count / n * abs(p[mask].mean() - y[mask].mean())
    return float(total)


def evaluate(y: Any, p: Any) -> Dict[str, float]:
    """Compute probabilistic metrics for predicted goal probabilities.

    Args:
        y: True binary labels.
        p: Predicted probabilities of a goal.

    Returns:
        Dictionary with log-loss, Brier score, ROC-AUC, PR-AUC, ECE and the
        mean predicted and observed goal rates.
    """
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    return {
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "ece": expected_calibration_error(y, p),
        "mean_p": float(p.mean()),
        "goal_rate": float(y.mean()),
    }

def closeness(y, p, base_rate):
    y = np.asarray(y); p = np.asarray(p, dtype=float)
    brier = brier_score_loss(y, p)
    brier_ref = brier_score_loss(y, np.full(len(y), base_rate))
    return {
        "p_resultat_real": float(np.where(y == 1, p, 1 - p).mean()),
        "p_mitjana_gols": float(p[y == 1].mean()),
        "p_mitjana_no_gols": float(p[y == 0].mean()),
        "error_abs_mitja": float(np.abs(y - p).mean()),
        "brier_skill": float(1 - brier / brier_ref),
        "xg_total": float(p.sum()),
        "gols_reals": int(y.sum()),
    }


def bootstrap_ci(y, p, metric=log_loss, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); p = np.asarray(p)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        vals.append(metric(y[idx], p[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
