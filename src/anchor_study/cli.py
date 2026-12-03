"""Command-line interface: python -m anchor_study <command>."""

from __future__ import annotations

import argparse
import logging
import sys
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

from .config import Config, load_config
from .data import DatasetMissingError, SchemaError, sha256_of

logger = logging.getLogger("anchor_study")

OSF_DOWNLOAD_URL = "https://osf.io/download/5gkf9/"


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("LiteLLM", "litellm", "httpx", "httpcore", "matplotlib", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_fetch_data(cfg: Config, args: argparse.Namespace) -> int:
    dest = cfg.raw_data_path
    if dest.exists() and not args.force:
        print(f"{dest} already exists (use --force to re-download).")
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    print(f"Downloading OpAQ dataset from {OSF_DOWNLOAD_URL} ...")
    urllib.request.urlretrieve(OSF_DOWNLOAD_URL, tmp)
    digest = sha256_of(tmp)
    expected = cfg.dataset.get("expected_sha256")
    if expected and digest != expected:
        print(f"WARNING: SHA-256 {digest} differs from the configured OSF hash {expected}. "
              "The file may be a newer version; inspect it before use.")
    tmp.replace(dest)
    print(f"Saved {dest} (sha256 {digest})")
    return 0


def cmd_audit(cfg: Config, args: argparse.Namespace) -> int:
    from .pipeline import run_audit

    run_audit(cfg, verbose=True)
    return 0


def cmd_prepare(cfg: Config, args: argparse.Namespace) -> int:
    from .pipeline import print_review, run_prepare

    selected = run_prepare(cfg, args.n, force=args.force)
    print(f"Wrote {cfg.selected_path} with {len(selected)} questions (all `approved = pending`).")
    print_review(selected, cfg.selected_path)
    print("\nNext: open the file, check each prompt_template/unit/anchors against the source study, set "
          "`approved` to yes or no, and only mark `stimulus_provenance = original_verified` if you have "
          "the original wording.")
    return 0


def cmd_review(cfg: Config, args: argparse.Namespace) -> int:
    from .pipeline import print_review
    from .questions import load_selected

    if not cfg.selected_path.exists():
        print(f"{cfg.selected_path} not found. Run: python -m anchor_study prepare --n 10")
        return 1
    print_review(load_selected(cfg.selected_path), cfg.selected_path)
    return 0


def cmd_run(cfg: Config, args: argparse.Namespace) -> int:
    from .questions import load_selected
    from .runner import (
        ExperimentConfigError, FatalAPIError, execute, plan_run, prompt_preview, write_dry_run_plan,
    )

    if not cfg.selected_path.exists():
        print(f"{cfg.selected_path} not found. Run: python -m anchor_study prepare --n 10")
        return 1
    selected = load_selected(cfg.selected_path)
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    repeats = args.repeats if args.repeats is not None else int(cfg.experiment.get("repeats", 2))
    try:
        plan = plan_run(cfg, selected, conditions, repeats)
    except ExperimentConfigError as exc:
        print(f"ERROR: {exc}")
        return 2

    max_retries = int(cfg.experiment.get("max_retries", 4))
    print("=" * 78)
    print("LLM anchoring experiment" + ("  [DRY RUN - no API calls will be made]" if args.dry_run else ""))
    print("=" * 78)
    for var, model in plan.models:
        params = plan.params_by_model.get(model, {}) if model else {}
        print(f"  {var}: {model or 'NOT SET in .env'}  {params if model else ''}")
    print(f"  prompt conditions: {conditions}; repeats per anchor condition: {repeats}; "
          f"order seed: {cfg.experiment.get('seed')}")
    print(f"  approved questions: {plan.n_approved}  | pending review: {len(plan.pending_items)}")
    print(f"  trials in design: {len(plan.trials)}  | already completed: {plan.already_done}")
    print(f"  EXPECTED API CALLS: {len(plan.to_run)} (up to {len(plan.to_run) * (max_retries + 1)} "
          "including transient-error retries)")

    blockers = []
    unset = [v for v, m in plan.models if not m]
    if unset:
        blockers.append(f"model env vars not set: {unset} (set them in .env; models are never substituted)")
    for model, keys in plan.missing_keys.items():
        blockers.append(f"{model} needs {', '.join(keys)} in .env")
    if plan.pending_items:
        blockers.append(f"{len(plan.pending_items)} selected questions still pending review "
                        "(run `python -m anchor_study review` to list them)")
    blockers += plan.review_problems
    if not plan.trials and not plan.pending_items:
        blockers.append("no approved questions / configured models -> nothing to run")

    if args.dry_run:
        n_models = len(plan.models)
        n_q = plan.n_approved + len(plan.pending_items)
        projected = n_models * n_q * len(conditions) * 2 * repeats
        print(f"  projected calls once all {n_q} approved/pending questions are approved and "
              f"{n_models} models configured: {projected} "
              f"({n_models} models x {n_q} questions x {len(conditions)} prompt conditions x 2 anchors x {repeats} repeats)")
        out = cfg.results_dir / "raw" / "dry_run_plan.csv"
        write_dry_run_plan(plan, out)
        print(f"\nWrote trial plan (randomized order, approved questions only) to {out}")
        preview = cfg.results_dir / "raw" / "prompt_preview.csv"
        prompt_preview(selected, conditions, cfg.experiment.get("debias_instruction", "")).to_csv(preview, index=False)
        print(f"Wrote every exact prompt for review (approved + pending questions) to {preview}")
        if plan.trials:
            ex = plan.trials[0]
            print(f"\nExample prompt ({ex.item_id}, {ex.anchor_condition} anchor, {ex.prompt_condition}):\n"
                  f"  {ex.prompt}")
        elif plan.pending_items:
            from .questions import render_prompt

            r = selected.iloc[0]
            print(f"\nExample prompt once approved ({r['item_id']}, low anchor, baseline):\n"
                  f"  {render_prompt(str(r['prompt_template']), str(r['low_anchor_text']))}")
        if blockers:
            print("\nA real run would currently be BLOCKED by:")
            for b in blockers:
                print("  - " + b)
        print("\nDry run complete: 0 API calls made.")
        return 0

    if blockers:
        print("\nCannot start a paid run:")
        for b in blockers:
            print("  - " + b)
        return 2
    if not plan.to_run:
        print("\nAll trials already completed; nothing to do. Run `python -m anchor_study analyze`.")
        return 0
    if not args.yes:
        if not sys.stdin.isatty():
            print("Refusing to start paid API calls non-interactively without --yes.")
            return 2
        if input(f"Proceed with {len(plan.to_run)} paid API calls? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Aborted.")
            return 1
    try:
        counts = execute(cfg, plan)
    except FatalAPIError as exc:
        print(f"\nSTOPPED: {exc}")
        return 3
    except KeyboardInterrupt:
        print("\nInterrupted. Completed trials are saved; re-run the same command to resume.")
        return 130
    print(f"\nDone: {counts}. Responses: {cfg.responses_jsonl} and {cfg.responses_csv}")
    if counts.get("api_error"):
        print("Some calls failed after retries; re-run the same command to retry only those trials.")
    return 0


def cmd_analyze(cfg: Config, args: argparse.Namespace) -> int:
    from .pipeline import run_analyze

    out = run_analyze(cfg)
    hs = out["human_summary"]
    print(f"Human baseline: {hs['n_tasks']} eligible tasks; AI > 0 in {hs['fraction_positive']:.0%}; "
          f"median AI {hs['median_ai']:.3f} [{hs['median_ai_ci'][0]:.3f}, {hs['median_ai_ci'][1]:.3f}]; "
          f"mean AI {hs['mean_ai']:.3f} (excluding {hs['n_scale_flagged']} scale-flagged tasks: "
          f"{hs['mean_ai_unflagged']:.3f})")
    if out["has_llm"]:
        print(out["model_summary"][["model_id", "prompt_condition", "n_questions_with_valid_ai", "mean_llm_ai",
                                    "mean_human_ai_same_questions", "mean_llm_minus_human"]].to_string(index=False))
    else:
        print("No LLM responses found: LLM tables/figures were not generated (experiment planned / in progress).")
    print("Figures:")
    for f in out["figures"]:
        print(f"  {f}")
    print(f"Tables: {cfg.tables_dir}")
    print(f"Summary: {out['summary_path']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="anchor_study", description="Anchoring bias in humans (OpAQ) vs. LLMs")
    p.add_argument("--config", type=Path, default=None, help="path to config.yaml (default: search upwards)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("fetch-data", help="download OPAQ_JOPD.csv from OSF into data/raw/")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_fetch_data)

    s = sub.add_parser("audit", help="audit the OpAQ CSV and write candidate_questions.csv")
    s.set_defaults(func=cmd_audit)

    s = sub.add_parser("prepare", help="select pilot questions into selected_questions.csv")
    s.add_argument("--n", type=int, default=10)
    s.add_argument("--force", action="store_true", help="overwrite an existing (possibly reviewed) file")
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("review", help="list selected questions that still need human approval")
    s.set_defaults(func=cmd_review)

    s = sub.add_parser("run", help="run the LLM experiment (use --dry-run first)")
    s.add_argument("--dry-run", action="store_true", help="plan only; makes zero API calls")
    s.add_argument("--conditions", default="baseline", help="comma-separated: baseline,debias")
    s.add_argument("--repeats", type=int, default=None, help="repetitions per anchor condition (default 2)")
    s.add_argument("--yes", action="store_true", help="skip the interactive confirmation")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("analyze", help="human baseline + human-vs-LLM analysis, figures, summary")
    s.set_defaults(func=cmd_analyze)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    try:
        cfg = load_config(args.config)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}")
        return 2
    load_dotenv(cfg.root / ".env", override=False)
    try:
        return int(args.func(cfg, args) or 0)
    except DatasetMissingError as exc:
        print(f"ERROR: {exc}")
        return 2
    except (SchemaError, FileExistsError) as exc:
        print(f"ERROR: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
