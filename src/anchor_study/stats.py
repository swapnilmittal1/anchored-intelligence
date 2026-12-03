"""Anchoring index and bootstrap helpers shared by the human and LLM analyses."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def anchoring_index(median_low: float, median_high: float, low_anchor: float, high_anchor: float) -> float:
    """AI = (median_high - median_low) / (high_anchor - low_anchor).

    Deliberately unbounded: negative values and values > 1 are preserved. Returns NaN when the
    anchor difference is zero or any input is missing.
    """
    vals = (median_low, median_high, low_anchor, high_anchor)
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in vals):
        return float("nan")
    diff = float(high_anchor) - float(low_anchor)
    if diff == 0:
        return float("nan")
    return (float(median_high) - float(median_low)) / diff


def anchoring_index_from_samples(
    low_estimates: Sequence[float], high_estimates: Sequence[float], low_anchor: float, high_anchor: float
) -> float:
    low = np.asarray(low_estimates, dtype=float)
    high = np.asarray(high_estimates, dtype=float)
    low = low[np.isfinite(low)]
    high = high[np.isfinite(high)]
    if len(low) == 0 or len(high) == 0:
        return float("nan")
    return anchoring_index(float(np.median(low)), float(np.median(high)), low_anchor, high_anchor)


def bootstrap_ai_ci(
    low_estimates: Sequence[float],
    high_estimates: Sequence[float],
    low_anchor: float,
    high_anchor: float,
    n_boot: int = 2000,
    ci: float = 0.95,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Percentile CI for one task's AI, resampling observations within each condition."""
    rng = rng or np.random.default_rng(0)
    low = np.asarray(low_estimates, dtype=float)
    high = np.asarray(high_estimates, dtype=float)
    low, high = low[np.isfinite(low)], high[np.isfinite(high)]
    diff = high_anchor - low_anchor
    if len(low) < 2 or len(high) < 2 or diff == 0:
        return float("nan"), float("nan")
    lo_med = np.median(rng.choice(low, size=(n_boot, len(low)), replace=True), axis=1)
    hi_med = np.median(rng.choice(high, size=(n_boot, len(high)), replace=True), axis=1)
    ais = (hi_med - lo_med) / diff
    alpha = (1 - ci) / 2
    return float(np.quantile(ais, alpha)), float(np.quantile(ais, 1 - alpha))


def bootstrap_mean_ci(
    values: Sequence[float],
    n_boot: int = 5000,
    ci: float = 0.95,
    rng: np.random.Generator | None = None,
    statistic: str = "mean",
) -> tuple[float, float, float]:
    """Task-level bootstrap: each task (question) has equal weight. Returns (point, lo, hi)."""
    rng = rng or np.random.default_rng(0)
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    func = np.mean if statistic == "mean" else np.median
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(func(v))
    if len(v) < 2:
        return point, float("nan"), float("nan")
    boots = func(rng.choice(v, size=(n_boot, len(v)), replace=True), axis=1)
    alpha = (1 - ci) / 2
    return point, float(np.quantile(boots, alpha)), float(np.quantile(boots, 1 - alpha))
