"""Orchestration of the audit / prepare / analyze steps (I/O lives here, logic in the modules)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from . import analysis, plotting
from .config import Config
from .data import (
    audit_summary, build_tasks, clean_rows, filter_tasks, load_opaq, restrictive_filter_report, sha256_of,
    RowReport,
)
from .human import human_task_stats, summarize_human
from .questions import (
    load_selected, normalize_item, review_status, screen_candidates, select_questions, to_selected_table,
)
from .report import build_summary
from .runner import load_records, latest_by_trial, resolve_models

logger = logging.getLogger(__name__)


@dataclass
class AuditResult:
    audit: dict[str, Any]
    rows: RowReport
    funnel: list[dict[str, Any]]
    tasks: pd.DataFrame
    candidates: pd.DataFrame
    restrictive_note: str | None
    relaxations: list[str]


def run_audit(cfg: Config, verbose: bool = True) -> AuditResult:
    path = cfg.raw_data_path
    df = load_opaq(path)
    audit = audit_summary(df)
    expected = cfg.dataset.get("expected_sha256")
    if expected:
        audit["sha256_status"] = "matches OSF v4" if sha256_of(path) == expected else "DIFFERS from configured hash"
    clean, rows = clean_rows(df)
    tasks = build_tasks(clean)
    tasks, funnel = filter_tasks(tasks, cfg.filters)
    eligible = tasks[tasks["exclusion_reason"] == ""]
    a = cfg.analysis
    baseline = human_task_stats(clean, eligible, n_boot=2000, ci=float(a.get("ci_level", 0.95)),
                                seed=int(a.get("seed", 0)))
    candidates = screen_candidates(baseline, cfg.selection)
    n_needed = int(cfg.selection.get("n_questions", 10))
    note = restrictive_filter_report(funnel, n_needed)
    relax = cfg.filter_relaxations()

    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    candidates.drop(columns=["normalized_item"]).to_csv(cfg.candidates_path, index=False)
    tasks.to_csv(cfg.processed_dir / "task_eligibility.csv", index=False)
    pd.DataFrame(funnel).to_csv(cfg.processed_dir / "filter_funnel.csv", index=False)

    if verbose:
        _print_audit(audit, df, rows, funnel, candidates, note, relax, cfg)
    return AuditResult(audit, rows, funnel, tasks, candidates, note, relax)


def _print_audit(audit, df, rows, funnel, candidates, note, relax, cfg) -> None:
    p = print
    p("=" * 78)
    p(f"OpAQ dataset audit: {cfg.raw_data_path}")
    p(f"SHA-256: {audit.get('sha256_status', 'not checked')}")
    p("=" * 78)
    p(f"Columns ({len(audit['columns'])}): {', '.join(audit['columns'])}")
    p(f"Total rows: {audit['n_rows']:,}")
    p(f"Studies (reference_short): {audit['n_studies']}")
    p(f"Distinct item descriptions (anchoring_item): {audit['n_item_descriptions']}")
    p(f"Study x item tasks: {audit['n_tasks']}")
    p("\nData types of key columns:")
    for c in ("anchor", "anchorhigh", "estimate", "true_value", "scaletype", "stimulitype", "anchortype",
              "comparative_question"):
        p(f"  {c:22s} {df[c].dtype}")
    p("\nMissing values per column (non-zero only):")
    for c, n in audit["missing"].items():
        if n:
            p(f"  {c:22s} {n:>7,}")
    p("\nRow-level cleaning:")
    for line in rows.as_lines():
        p("  " + line)
    p("\nTask-level eligibility funnel:")
    for s in funnel:
        p(f"  {s['remaining']:>4d} remaining  (-{s['removed']:>3d})  {s['stage']}")
    if relax:
        p("\nDOCUMENTED FILTER RELAXATIONS (from config.yaml):")
        for r in relax:
            p("  - " + r)
    else:
        p("\nAll default (strict) filters applied; nothing relaxed.")
    if note:
        p("\nWARNING: " + note)
    n_ok = int(candidates["pilot_suitable"].sum())
    p(f"\nEligible tasks with human anchoring index: {len(candidates)}")
    p(f"  of which pass the pilot-suitability screen: {n_ok}")
    p(f"  positive human AI: {(candidates['human_ai'] > 0).sum()}/{len(candidates)}")
    p(f"\nWrote {cfg.candidates_path}")
    p(f"Wrote {cfg.processed_dir / 'task_eligibility.csv'} (all tasks + exclusion reasons)")
    p(f"Wrote {cfg.processed_dir / 'filter_funnel.csv'}")


def run_prepare(cfg: Config, n: int, force: bool = False) -> pd.DataFrame:
    if cfg.selected_path.exists() and not force:
        raise FileExistsError(
            f"{cfg.selected_path} already exists and may contain your review decisions. "
            "Re-run with --force to overwrite it."
        )
    if not cfg.candidates_path.exists():
        logger.info("candidate_questions.csv not found; running audit first.")
        run_audit(cfg, verbose=False)
    candidates = pd.read_csv(cfg.candidates_path)
    candidates["normalized_item"] = candidates["anchoring_item"].map(normalize_item)
    picked = select_questions(candidates, n)
    selected = to_selected_table(picked)
    selected.to_csv(cfg.selected_path, index=False)
    return selected


def print_review(selected: pd.DataFrame, path: Path) -> None:
    status = review_status(selected)
    print(f"\nReview file: {path}")
    print(f"  approved = yes: {len(status.approved)}  |  no: {len(status.rejected)}  |  pending: {len(status.pending)}")
    if len(status.pending):
        print("\nRows that still need human review (set `approved` to yes or no):")
        for i, r in status.pending.iterrows():
            print(f"  row {i + 2:>3d}  {r['item_id']}  {r['anchoring_item']}  [{r['reference_short']}]")
            print(f"           prompt: {r['prompt_template']}")
            print(f"           anchors: low={r['low_anchor_text']} high={r['high_anchor_text']}  "
                  f"provenance={r['stimulus_provenance']}")
        print("\n  (row numbers are spreadsheet rows, counting the header as row 1)")
    for p in status.problems:
        print("  PROBLEM: " + p)


def _response_counts(cfg: Config) -> tuple[pd.DataFrame, dict[str, int]]:
    latest = pd.DataFrame(list(latest_by_trial(load_records(cfg.responses_jsonl)).values()))
    if latest.empty:
        return latest, {}
    return latest, latest["status"].value_counts().to_dict()


def run_analyze(cfg: Config) -> dict[str, Any]:
    res = run_audit(cfg, verbose=False)
    a = cfg.analysis
    n_boot, ci, seed = int(a.get("bootstrap_iterations", 5000)), float(a.get("ci_level", 0.95)), int(a.get("seed", 0))
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)

    baseline = res.candidates
    keep = ["item_id", "reference_short", "anchoring_item", "tasktype", "low_anchor", "high_anchor", "n_low",
            "n_high", "human_median_low", "human_median_high", "human_ai", "human_ai_ci_low", "human_ai_ci_high",
            "true_value", "median_to_true_ratio", "scaletype", "stimulitype", "anchortype",
            "comparative_question", "pilot_suitable", "screen_notes", "source_link", "opaq_doi"]
    baseline[keep].sort_values("human_ai", ascending=False).to_csv(cfg.tables_dir / "human_baseline.csv", index=False)
    hsum = summarize_human(baseline, n_boot, ci, seed, float(cfg.selection.get("max_true_value_ratio", 10)))
    pd.DataFrame([{k: (str(v) if isinstance(v, (tuple, dict)) else v) for k, v in hsum.items()}]).to_csv(
        cfg.tables_dir / "human_summary.csv", index=False)

    selected = review = None
    if cfg.selected_path.exists():
        selected = load_selected(cfg.selected_path)
        review = review_status(selected)
        ci_cols = baseline[["item_id", "human_ai_ci_low", "human_ai_ci_high"]]
        selected = selected.merge(ci_cols, on="item_id", how="left")

    figures: list[str] = []
    rel = lambda p: str(p.relative_to(cfg.root)) if p else None  # noqa: E731
    f = plotting.plot_human_anchoring(baseline, selected, cfg.figures_dir / "human_anchoring.png",
                                      (hsum["median_ai"], *hsum["median_ai_ci"]), n_boot, seed)
    figures.append(rel(f))

    responses, counts = _response_counts(cfg)
    per_q = pd.DataFrame()
    msum = pd.DataFrame()
    deb = pd.DataFrame()
    llm_fig_names = ["human_vs_llm.png", "question_comparison.png", "human_llm_scatter.png", "debias_comparison.png"]
    if not responses.empty and selected is not None:
        per_q = analysis.per_question_llm(responses, selected)
    if not per_q.empty:
        per_q.to_csv(cfg.tables_dir / "llm_summary.csv", index=False)
        msum = analysis.summarize_models(per_q, n_boot, ci, seed).rows
        msum.to_csv(cfg.tables_dir / "llm_model_summary.csv", index=False)
        analysis.comparison_table(per_q, selected).to_csv(cfg.tables_dir / "human_vs_llm_comparison.csv", index=False)
        deb = analysis.debias_comparison(per_q, n_boot, ci, seed)
        if not deb.empty:
            deb.to_csv(cfg.tables_dir / "debias_comparison.csv", index=False)
        for fn, name in ((lambda p: plotting.plot_human_vs_llm(per_q, p, n_boot, seed), "human_vs_llm.png"),
                         (lambda p: plotting.plot_question_comparison(per_q, p), "question_comparison.png"),
                         (lambda p: plotting.plot_scatter(per_q, p), "human_llm_scatter.png"),
                         (lambda p: plotting.plot_debias(per_q, p), "debias_comparison.png")):
            out = fn(cfg.figures_dir / name)
            if out:
                figures.append(rel(out))
    else:
        # Remove stale LLM outputs so they can't be mistaken for results of the current data.
        for name in llm_fig_names:
            (cfg.figures_dir / name).unlink(missing_ok=True)
        for name in ("llm_summary.csv", "llm_model_summary.csv", "human_vs_llm_comparison.csv",
                     "debias_comparison.csv"):
            (cfg.tables_dir / name).unlink(missing_ok=True)

    md = build_summary(
        audit=res.audit, funnel=res.funnel, relaxations=res.relaxations, human_summary=hsum,
        selected=selected, review=review, models_configured=resolve_models(cfg), per_q=per_q,
        model_summary=msum, debias=deb, response_counts=counts, experiment_cfg=cfg.experiment,
        figures=[f for f in figures if f],
    )
    out_md = cfg.results_dir / "presentation_summary.md"
    out_md.write_text(md)
    return {"human_summary": hsum, "figures": figures, "has_llm": not per_q.empty, "summary_path": out_md,
            "model_summary": msum}
