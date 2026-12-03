"""Human baseline: per-task anchoring indices computed from real OpAQ observations."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from .data import ITEM_COL, STUDY_COL, TASK_KEYS
from .stats import anchoring_index, bootstrap_ai_ci, bootstrap_mean_ci

logger = logging.getLogger(__name__)

OPAQ_DOI = "https://doi.org/10.5334/jopd.67"


def human_task_stats(
    clean: pd.DataFrame,
    eligible: pd.DataFrame,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> pd.DataFrame:
    """Median estimates, anchoring index, and participant-bootstrap CI for each eligible task."""
    rng = np.random.default_rng(seed)
    keyed = clean.set_index(TASK_KEYS).sort_index()
    rows = []
    for _, t in eligible.iterrows():
        g = keyed.loc[(t[STUDY_COL], t[ITEM_COL])]
        low = g.loc[g["anchorhigh"] == 0, "estimate"].to_numpy(dtype=float)
        high = g.loc[g["anchorhigh"] == 1, "estimate"].to_numpy(dtype=float)
        med_low, med_high = float(np.median(low)), float(np.median(high))
        ai = anchoring_index(med_low, med_high, t["low_anchor"], t["high_anchor"])
        ci_lo, ci_hi = bootstrap_ai_ci(low, high, t["low_anchor"], t["high_anchor"], n_boot, ci, rng)
        overall_median = float(np.median(np.concatenate([low, high])))
        tv = t.get("true_value", np.nan)
        ratio = overall_median / tv if pd.notna(tv) and tv != 0 else np.nan
        rows.append({
            "item_id": t["item_id"],
            "human_median_low": med_low,
            "human_median_high": med_high,
            "human_ai": ai,
            "human_ai_ci_low": ci_lo,
            "human_ai_ci_high": ci_hi,
            "human_median_all": overall_median,
            "median_to_true_ratio": ratio,
        })
    stats = pd.DataFrame(rows)
    out = eligible.merge(stats, on="item_id", how="left")
    out["source_link"] = out.get("link").fillna("") if "link" in out else ""
    out["opaq_doi"] = OPAQ_DOI
    return out


def scale_flagged(baseline: pd.DataFrame, max_ratio: float = 10.0) -> pd.Series:
    """Tasks whose human median estimate is > max_ratio off the recorded true value (likely unit mismatch)."""
    r = baseline["median_to_true_ratio"]
    return r.notna() & ((r <= 0) | (r > max_ratio) | (r < 1 / max_ratio))


def summarize_human(baseline: pd.DataFrame, n_boot: int = 5000, ci: float = 0.95, seed: int = 0,
                    max_ratio: float = 10.0) -> dict[str, Any]:
    """Question-level summary (each task weighted equally; raw estimates are never pooled).

    The median is the headline statistic. The mean is also reported with and without tasks
    flagged for a probable scale mismatch, as a documented sensitivity check; no AI is altered.
    """
    ai = baseline["human_ai"].to_numpy(dtype=float)
    ai = ai[np.isfinite(ai)]
    rng = np.random.default_rng(seed)
    mean, mean_lo, mean_hi = bootstrap_mean_ci(ai, n_boot, ci, rng, "mean")
    med, med_lo, med_hi = bootstrap_mean_ci(ai, n_boot, ci, rng, "median")
    flagged = scale_flagged(baseline, max_ratio)
    unflagged_ai = baseline.loc[~flagged, "human_ai"].to_numpy(dtype=float)
    m2, m2_lo, m2_hi = bootstrap_mean_ci(unflagged_ai, n_boot, ci, rng, "mean")
    return {
        "n_scale_flagged": int(flagged.sum()),
        "scale_flagged_items": "; ".join(
            f"{s}: {i} (AI={a:.2f})" for s, i, a in
            baseline.loc[flagged, ["reference_short", "anchoring_item", "human_ai"]].itertuples(index=False)),
        "mean_ai_unflagged": m2, "mean_ai_unflagged_ci": (m2_lo, m2_hi),
        "n_tasks": int(len(ai)),
        "n_studies": int(baseline[STUDY_COL].nunique()),
        "n_participant_observations": int((baseline["n_low"] + baseline["n_high"]).sum()),
        "fraction_positive": float(np.mean(ai > 0)) if len(ai) else float("nan"),
        "n_positive": int(np.sum(ai > 0)),
        "n_above_one": int(np.sum(ai > 1)),
        "n_negative": int(np.sum(ai < 0)),
        "mean_ai": mean, "mean_ai_ci": (mean_lo, mean_hi),
        "median_ai": med, "median_ai_ci": (med_lo, med_hi),
        "quantiles": {q: float(np.quantile(ai, q)) for q in (0.0, 0.25, 0.5, 0.75, 1.0)} if len(ai) else {},
    }
