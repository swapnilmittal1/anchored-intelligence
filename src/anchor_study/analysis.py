"""Matched human-versus-LLM anchoring analysis.

All cross-question summaries give each question equal weight; raw estimates with different
units are never pooled. Inferential statistics are exploratory: the pilot has ~10 questions,
and repeated LLM calls are not equivalent to independent human participants.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps

from .runner import latest_by_trial, load_records
from .stats import anchoring_index, bootstrap_mean_ci

logger = logging.getLogger(__name__)


def load_latest_responses(path) -> pd.DataFrame:
    records = list(latest_by_trial(load_records(path)).values())
    return pd.DataFrame(records)


def per_question_llm(responses: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    """One row per model x prompt condition x question, with medians, AI, and diff from humans."""
    if responses.empty:
        return pd.DataFrame()
    q = selected.set_index("item_id")
    rows = []
    for (model, cond, item), g in responses.groupby(["model_id", "prompt_condition", "item_id"]):
        if item not in q.index:
            logger.warning("Responses for item %s not in selected_questions.csv; ignored", item)
            continue
        meta = q.loc[item]
        ok = g[g["status"] == "ok"]
        low = ok.loc[ok["anchor_condition"] == "low", "parsed_estimate"].astype(float)
        high = ok.loc[ok["anchor_condition"] == "high", "parsed_estimate"].astype(float)
        med_low = float(low.median()) if len(low) else np.nan
        med_high = float(high.median()) if len(high) else np.nan
        ai = anchoring_index(med_low, med_high, float(meta["low_anchor"]), float(meta["high_anchor"]))
        human_ai = float(meta["human_ai"])
        rows.append({
            "model_id": model,
            "model_env_var": g["model_env_var"].iloc[0] if "model_env_var" in g else "",
            "prompt_condition": cond,
            "item_id": item,
            "study_id": meta.get("reference_short", ""),
            "anchoring_item": meta.get("anchoring_item", ""),
            "stimulus_provenance": meta.get("stimulus_provenance", ""),
            "low_anchor": float(meta["low_anchor"]),
            "high_anchor": float(meta["high_anchor"]),
            "n_trials": len(g),
            "n_valid_low": len(low),
            "n_valid_high": len(high),
            "n_invalid_response": int((g["status"] == "invalid_response").sum()),
            "n_api_error": int((g["status"] == "api_error").sum()),
            "llm_median_low": med_low,
            "llm_median_high": med_high,
            "llm_ai": ai,
            "human_ai": human_ai,
            "llm_minus_human_ai": ai - human_ai if np.isfinite(ai) else np.nan,
            "true_value": float(meta["true_value"]) if pd.notna(meta.get("true_value")) else np.nan,
        })
    return pd.DataFrame(rows)


@dataclass
class ModelSummary:
    rows: pd.DataFrame
    notes: list[str] = field(default_factory=list)


def summarize_models(per_q: pd.DataFrame, n_boot: int, ci: float, seed: int) -> ModelSummary:
    """Task-level (question-level) bootstrap summaries per model and prompt condition."""
    rng = np.random.default_rng(seed)
    out = []
    for (model, cond), g in per_q.groupby(["model_id", "prompt_condition"]):
        g = g[np.isfinite(g["llm_ai"])]
        n = len(g)
        mean, lo, hi = bootstrap_mean_ci(g["llm_ai"], n_boot, ci, rng, "mean")
        med = float(g["llm_ai"].median()) if n else np.nan
        hmean, hlo, hhi = bootstrap_mean_ci(g["human_ai"], n_boot, ci, rng, "mean")
        dmean, dlo, dhi = bootstrap_mean_ci(g["llm_minus_human_ai"], n_boot, ci, rng, "mean")
        wil_p = rho = rho_p = np.nan
        if n >= 5:
            diffs = g["llm_minus_human_ai"].to_numpy()
            if np.any(diffs != 0):
                wil_p = float(sps.wilcoxon(diffs).pvalue)
            if g["llm_ai"].nunique() > 1 and g["human_ai"].nunique() > 1:
                r = sps.spearmanr(g["human_ai"], g["llm_ai"])
                rho, rho_p = float(r.statistic), float(r.pvalue)
        out.append({
            "model_id": model,
            "prompt_condition": cond,
            "n_questions_with_valid_ai": n,
            "mean_llm_ai": mean, "mean_llm_ai_ci_low": lo, "mean_llm_ai_ci_high": hi,
            "median_llm_ai": med,
            "fraction_positive_llm_ai": float(np.mean(g["llm_ai"] > 0)) if n else np.nan,
            "mean_human_ai_same_questions": hmean,
            "mean_human_ai_ci_low": hlo, "mean_human_ai_ci_high": hhi,
            "mean_llm_minus_human": dmean, "mean_diff_ci_low": dlo, "mean_diff_ci_high": dhi,
            "wilcoxon_p_exploratory": wil_p,
            "spearman_rho_human_vs_llm": rho, "spearman_p_exploratory": rho_p,
            "total_invalid_responses": int(g["n_invalid_response"].sum()) if n else 0,
            "total_api_errors": int(g["n_api_error"].sum()) if n else 0,
        })
    notes = []
    df = pd.DataFrame(out)
    if not df.empty and (df["n_questions_with_valid_ai"] < 10).any():
        notes.append("Fewer than 10 questions per model: all CIs and p-values are highly uncertain.")
    return ModelSummary(df, notes)


def comparison_table(per_q: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    """Wide human-vs-LLM table: one row per question, one AI column per model/condition."""
    base = selected[["item_id", "reference_short", "anchoring_item", "low_anchor", "high_anchor",
                     "n_low", "n_high", "human_median_low", "human_median_high", "human_ai",
                     "stimulus_provenance"]].copy()
    if per_q.empty:
        return base
    for (model, cond), g in per_q.groupby(["model_id", "prompt_condition"]):
        tag = f"{model} [{cond}]"
        sub = g.set_index("item_id")[["llm_median_low", "llm_median_high", "llm_ai", "llm_minus_human_ai"]]
        sub.columns = [f"{c} :: {tag}" for c in sub.columns]
        base = base.merge(sub, left_on="item_id", right_index=True, how="left")
    return base


def debias_comparison(per_q: pd.DataFrame, n_boot: int, ci: float, seed: int) -> pd.DataFrame:
    """Paired baseline-vs-debias AI difference per model (questions with both conditions only)."""
    if per_q.empty or set(per_q["prompt_condition"]) != {"baseline", "debias"}:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    rows = []
    for model, g in per_q.groupby("model_id"):
        wide = g.pivot_table(index="item_id", columns="prompt_condition", values="llm_ai").dropna()
        if wide.empty or "debias" not in wide or "baseline" not in wide:
            continue
        d = (wide["debias"] - wide["baseline"]).to_numpy()
        mean, lo, hi = bootstrap_mean_ci(d, n_boot, ci, rng, "mean")
        p = float(sps.wilcoxon(d).pvalue) if len(d) >= 5 and np.any(d != 0) else np.nan
        rows.append({
            "model_id": model, "n_questions_paired": len(d),
            "mean_baseline_ai": float(wide["baseline"].mean()),
            "mean_debias_ai": float(wide["debias"].mean()),
            "mean_debias_minus_baseline": mean, "ci_low": lo, "ci_high": hi,
            "wilcoxon_p_exploratory": p,
        })
    return pd.DataFrame(rows)


def describe_difference(row: dict[str, Any] | pd.Series) -> str:
    """Conservative wording for a bootstrap CI of (LLM - human) mean AI."""
    lo, hi = row["mean_diff_ci_low"], row["mean_diff_ci_high"]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "too few questions to estimate an interval"
    if hi < 0:
        return "lower than humans on these questions (bootstrap CI excludes 0; exploratory)"
    if lo > 0:
        return "higher than humans on these questions (bootstrap CI excludes 0; exploratory)"
    return "not distinguishable from humans on these questions (bootstrap CI includes 0)"
