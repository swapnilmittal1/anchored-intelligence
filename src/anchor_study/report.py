"""Generates results/presentation_summary.md from whatever real results exist."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from .analysis import describe_difference


def _f(x: Any, nd: int = 2) -> str:
    try:
        return "n/a" if x is None or not np.isfinite(float(x)) else f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_f(v) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def build_summary(
    *,
    audit: dict[str, Any],
    funnel: list[dict[str, Any]],
    relaxations: list[str],
    human_summary: dict[str, Any],
    selected: pd.DataFrame | None,
    review: Any | None,
    models_configured: list[tuple[str, str | None]],
    per_q: pd.DataFrame,
    model_summary: pd.DataFrame,
    debias: pd.DataFrame,
    response_counts: dict[str, int],
    experiment_cfg: dict[str, Any],
    figures: list[str],
) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    has_llm = not per_q.empty and per_q["llm_ai"].notna().any()
    hs = human_summary
    L: list[str] = []
    L += [
        "# Anchored Intelligence: Anchoring Bias in Humans and Modern LLMs",
        "",
        f"*Preliminary research summary — CS 7651 Human and Machine Learning. Auto-generated {now} "
        "by `python -m anchor_study analyze`. Every number below is computed from files present at "
        "generation time; nothing is simulated.*",
        "",
        "## Research question",
        "",
        "**Do newer LLMs exhibit anchoring bias in the same way humans do?** Secondary (optional): does an "
        "explicit debiasing instruction reduce LLM anchoring?",
        "",
        "## Dataset",
        "",
        "Röseler et al. (2022), *The Open Anchoring Quest Dataset: Anchored Estimates from 96 Studies on "
        "Anchoring Effects* ([doi:10.5334/jopd.67](https://doi.org/10.5334/jopd.67); data: "
        "[osf.io/5gkf9](https://osf.io/5gkf9/)).",
        "",
        f"- File audited: {audit['n_rows']:,} participant-level rows, {audit['n_studies']} studies, "
        f"{audit['n_item_descriptions']} distinct item descriptions, {audit['n_tasks']} study × item tasks.",
        f"- SHA-256 check against OSF: **{audit.get('sha256_status', 'not checked')}**.",
        "- A *task* = one anchoring item within one source study (grouped by study **and** item).",
        "",
        "Eligibility funnel (tasks remaining after each filter):",
        "",
        _md_table(pd.DataFrame(funnel)[["stage", "remaining", "removed"]]),
        "",
    ]
    if relaxations:
        L += ["**Documented filter relaxations in effect:**", ""] + [f"- {r}" for r in relaxations] + [""]
    else:
        L += ["All default (strict) filters were applied; no relaxation was needed.", ""]

    L += [
        "## Anchoring-index definition",
        "",
        "AI = (median estimate | high anchor − median estimate | low anchor) / (high anchor − low anchor)",
        "",
        "Same formula for humans and LLMs. AI = 0: no anchoring; AI = 1: the median shift equals the anchor "
        "distance. Negative values and values > 1 are kept. Cross-question summaries weight every question "
        "equally; raw estimates with different units are never pooled.",
        "",
        "## Observed results",
        "",
        "### Humans (OpAQ, real data)",
        "",
        f"- Eligible tasks: **{hs['n_tasks']}** from {hs['n_studies']} studies "
        f"({hs['n_participant_observations']:,} participant estimates).",
        f"- Positive anchoring effect (AI > 0) in **{hs['n_positive']}/{hs['n_tasks']} tasks "
        f"({hs['fraction_positive']:.0%})**; AI < 0 in {hs['n_negative']}; AI > 1 in {hs['n_above_one']}.",
        f"- **Median AI across tasks = {_f(hs['median_ai'])}** (95% task-bootstrap CI "
        f"{_f(hs['median_ai_ci'][0])} to {_f(hs['median_ai_ci'][1])}) — headline statistic.",
        "- Distribution (min / Q1 / median / Q3 / max): "
        + " / ".join(_f(v) for v in hs["quantiles"].values()) + ".",
        f"- Mean AI across all tasks = {_f(hs['mean_ai'])} (CI {_f(hs['mean_ai_ci'][0])} to "
        f"{_f(hs['mean_ai_ci'][1])}). The mean is driven by a few extreme values; {hs['n_scale_flagged']} "
        f"task(s) are flagged because the human median is >10× away from the recorded true value (probable "
        f"scale/unit mismatch between estimates, anchors, or true value): {hs['scale_flagged_items'] or 'none'}.",
        f"- Sensitivity check, excluding those flagged tasks: mean AI = {_f(hs['mean_ai_unflagged'])} "
        f"(CI {_f(hs['mean_ai_unflagged_ci'][0])} to {_f(hs['mean_ai_unflagged_ci'][1])}). All tasks remain in "
        "`results/tables/human_baseline.csv` with their unmodified AI.",
        "",
    ]

    if selected is not None and not selected.empty:
        n_sel = len(selected)
        n_appr = len(review.approved) if review is not None else 0
        L += [
            f"### Pilot questions ({n_sel} selected, {n_appr} approved for API runs)",
            "",
            _md_table(selected[["item_id", "anchoring_item", "reference_short", "low_anchor_text",
                                "high_anchor_text", "n_low", "n_high", "human_ai", "stimulus_provenance",
                                "approved"]].rename(columns={"low_anchor_text": "low", "high_anchor_text": "high"})),
            "",
            "Prompts are **adapted from OpAQ item descriptions** (`adapted_unverified`) unless marked "
            "`original_verified`; they are not claimed to be the original experimental wording.",
            "",
        ]

    L += ["### LLMs", ""]
    if has_llm:
        L += [
            f"Responses recorded: {sum(response_counts.values())} trials "
            f"(ok = {response_counts.get('ok', 0)}, invalid/unparseable = "
            f"{response_counts.get('invalid_response', 0)}, API errors = {response_counts.get('api_error', 0)}).",
            "",
        ]
        show = model_summary[["model_id", "prompt_condition", "n_questions_with_valid_ai", "mean_llm_ai",
                              "mean_llm_ai_ci_low", "mean_llm_ai_ci_high", "mean_human_ai_same_questions",
                              "mean_llm_minus_human", "mean_diff_ci_low", "mean_diff_ci_high",
                              "spearman_rho_human_vs_llm"]]
        L += [_md_table(show), ""]
        for _, r in model_summary.iterrows():
            L.append(f"- **{r['model_id']}** [{r['prompt_condition']}]: mean AI {_f(r['mean_llm_ai'])} vs. "
                     f"humans {_f(r['mean_human_ai_same_questions'])} on the same {r['n_questions_with_valid_ai']} "
                     f"questions — {describe_difference(r)}.")
        if not debias.empty:
            L += ["", "Baseline vs. debiasing instruction (paired by question):", "", _md_table(debias)]
        L += [""]
    else:
        L += [
            "**No LLM responses have been collected yet.** The model experiment is *planned / in progress*; "
            "no LLM findings are reported and no LLM figures were generated.",
            "",
        ]

    L += ["## Experimental conditions", ""]
    models_txt = ", ".join(f"`{v}` = `{m}`" if m else f"`{v}` = (not configured)" for v, m in models_configured)
    L += [
        f"- Models (exact LiteLLM IDs from `.env`): {models_txt}.",
        f"- Anchor conditions: low vs. high anchor (the human study's actual anchors); identical prompt otherwise.",
        f"- Prompt conditions run: {('baseline and debias' if not debias.empty else 'baseline only')}. "
        f"The optional debias prompt prepends: “{experiment_cfg.get('debias_instruction', '').strip()}”",
        f"- Repetitions per anchor condition: {experiment_cfg.get('repeats', 2)}; temperature "
        f"{experiment_cfg.get('temperature')}; default max_tokens {experiment_cfg.get('max_tokens')}; "
        f"per-model overrides {experiment_cfg.get('model_overrides') or 'none'}; seed "
        f"{experiment_cfg.get('seed')} for trial order.",
        "- Each trial is a fresh single-message request with no conversation history and no system prompt.",
        "",
        "## Planned analyses (not yet results unless shown above)",
        "",
        "- Human-vs-LLM AI per question, question-level bootstrap CIs, Spearman correlation of human and LLM AI.",
        "- Baseline vs. debiasing instruction (paired per question), if the `debias` condition is run.",
        "- Accuracy relative to true values is a separate question: a lower AI does not imply more accurate estimates.",
        "",
        "## Limitations",
        "",
        "- OpAQ `anchoring_item` fields are short descriptions, not verbatim original stimuli; LLM prompts are adaptations.",
        "- Humans and LLMs differ in background knowledge; some factual questions (and possibly these exact "
        "anchoring studies) may appear in LLM training data.",
        "- Human participants and repeated LLM calls are not equivalent independent samples; a few calls per "
        "condition estimate one model's response distribution, not a population.",
        "- A ~10-question pilot cannot establish bias across all model behaviours; p-values/CIs are exploratory.",
        "- Behavioural resemblance (similar AI) does not establish identical cognitive mechanisms.",
        "- Human AIs pool all participants within a study's anchor condition, including any additional "
        "between-subject manipulations in that study.",
        "",
        "## Suggested talking points",
        "",
        f"1. Human anchoring is robust in OpAQ: {hs['fraction_positive']:.0%} of {hs['n_tasks']} eligible "
        f"tasks show AI > 0 (median AI {_f(hs['median_ai'])}).",
        "2. Design: real human anchors and medians from published studies; matched low/high prompts for LLMs; "
        "same AI formula for both.",
    ]
    if has_llm:
        L.append("3. LLM result (pilot): see table above — emphasise the CI, the number of questions, and "
                 "invalid-response counts rather than point estimates alone.")
    else:
        L.append("3. Next step: run the LLM experiment on the approved pilot questions (dry-run verified the "
                 "trial plan); results to follow.")
    L += [
        "4. Caveats: adapted prompts, training-data contamination, and non-equivalent sampling units.",
        "",
        "## Figures",
        "",
    ] + [f"- `{f}`" for f in figures] + [
        "",
        "## References",
        "",
        "- Röseler, L., Weber, L., Helgerth, K., Stich, E., Günther, M., Tegethoff, P., Wagner, F., "
        "Antunovic, M., Barrera-Lemarchand, F., Halali, E., Ioannidis, K., Genschow, O., Milstein, N., "
        "Molden, D. C., Papenmeier, F., Pavlovic, Z., Rinn, R., Schreiter, M. L., Zimdahl, M. F., … Schütz, A. "
        "(2022). The Open Anchoring Quest dataset: Anchored estimates from 96 studies on anchoring effects. "
        "*Journal of Open Psychology Data, 10*(1), 16. https://doi.org/10.5334/jopd.67",
        "- Yasseri, T., & Reher, J. (2022). Fooled by facts: Quantifying anchoring bias through a large-scale "
        "experiment. *Journal of Computational Social Science, 5*, 1001–1021. "
        "https://doi.org/10.1007/s42001-021-00158-0",
        "",
    ]
    return "\n".join(L)
