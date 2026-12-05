"""LLM anchoring experiment runner (LiteLLM).

Controls implemented here:
- every trial is a fresh, single-message request (no conversation history, no system prompt);
- trial order is shuffled with a fixed seed;
- exact model IDs and generation settings are recorded with every response;
- completed trials are never re-requested (resume-safe); only API failures are retried on resume;
- dry-run mode never imports or calls the LiteLLM completion function.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .config import Config
from .parsing import parse_estimate
from .questions import render_prompt, review_status

logger = logging.getLogger(__name__)

PROVIDER_KEYS: dict[str, list[str]] = {
    "openai": ["OPENAI_API_KEY"],
    "anthropic": ["ANTHROPIC_API_KEY"],
    "gemini": ["GEMINI_API_KEY"],
    "groq": ["GROQ_API_KEY"],
}
TRANSIENT_ERRORS = {
    "RateLimitError", "Timeout", "APITimeoutError", "APIConnectionError",
    "ServiceUnavailableError", "InternalServerError",
}
FATAL_ERRORS = {
    "AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError",
    "UnsupportedParamsError", "ContextWindowExceededError",
}
DONE_STATUSES = {"ok", "invalid_response"}
CONDITIONS = ("baseline", "debias")


class ExperimentConfigError(RuntimeError):
    pass


class FatalAPIError(RuntimeError):
    pass


@dataclass(frozen=True)
class Trial:
    trial_id: str
    model_env_var: str
    model_id: str
    item_id: str
    study_id: str
    anchor_condition: str
    anchor_value: float
    anchor_text: str
    prompt_condition: str
    repeat: int
    prompt: str
    stimulus_provenance: str


def make_trial_id(model_id: str, item_id: str, anchor_condition: str, prompt_condition: str, repeat: int) -> str:
    key = f"{model_id}|{item_id}|{anchor_condition}|{prompt_condition}|r{repeat}"
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def resolve_models(cfg: Config, env: dict[str, str] | None = None) -> list[tuple[str, str | None]]:
    """Return [(env_var, model_id or None)] exactly as configured; never substitutes a model."""
    env = dict(os.environ) if env is None else env
    out = []
    for var in cfg.experiment.get("model_env_vars", ["MODEL_1", "MODEL_2"]):
        value = (env.get(var) or "").strip()
        out.append((var, value or None))
    return out


def provider_for(model_id: str) -> str:
    try:
        import litellm

        _, provider, _, _ = litellm.get_llm_provider(model_id)
        return str(provider)
    except Exception:  # noqa: BLE001 - fall back to the explicit "provider/" prefix
        return model_id.split("/", 1)[0] if "/" in model_id else "unknown"


def missing_keys(models: list[str], env: dict[str, str] | None = None,
                 provider_fn: Callable[[str], str] = provider_for) -> dict[str, list[str]]:
    """Keys required (and absent) for the selected models only."""
    env = dict(os.environ) if env is None else env
    missing: dict[str, list[str]] = {}
    for m in models:
        provider = provider_fn(m)
        need = PROVIDER_KEYS.get(provider, [])
        absent = [k for k in need if not (env.get(k) or "").strip()]
        if absent:
            missing[m] = absent
    return missing


def generation_params(cfg: Config, model_id: str) -> dict[str, Any]:
    exp = cfg.experiment
    params: dict[str, Any] = {
        "temperature": exp.get("temperature", 1.0),
        "max_tokens": exp.get("max_tokens", 1024),
        "timeout": exp.get("timeout_s", 60),
    }
    for k, v in ((exp.get("model_overrides") or {}).get(model_id) or {}).items():
        params[k] = v
    return {k: v for k, v in params.items() if v is not None}


def build_trials(
    selected: pd.DataFrame,
    models: list[tuple[str, str]],
    conditions: list[str],
    repeats: int,
    debias_instruction: str,
    seed: int,
) -> list[Trial]:
    trials: list[Trial] = []
    for env_var, model_id in models:
        for _, q in selected.iterrows():
            for prompt_condition in conditions:
                instr = debias_instruction if prompt_condition == "debias" else None
                for anchor_condition, value_col, text_col in (
                    ("low", "low_anchor", "low_anchor_text"),
                    ("high", "high_anchor", "high_anchor_text"),
                ):
                    anchor_text = str(q[text_col])
                    prompt = render_prompt(str(q["prompt_template"]), anchor_text, instr)
                    for rep in range(1, repeats + 1):
                        trials.append(Trial(
                            trial_id=make_trial_id(model_id, q["item_id"], anchor_condition, prompt_condition, rep),
                            model_env_var=env_var,
                            model_id=model_id,
                            item_id=str(q["item_id"]),
                            study_id=str(q.get("reference_short", "")),
                            anchor_condition=anchor_condition,
                            anchor_value=float(q[value_col]),
                            anchor_text=anchor_text,
                            prompt_condition=prompt_condition,
                            repeat=rep,
                            prompt=prompt,
                            stimulus_provenance=str(q.get("stimulus_provenance", "")),
                        ))
    random.Random(seed).shuffle(trials)
    return trials


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records = []
    with path.open() as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("Skipping corrupt line %d in %s (likely an interrupted write)", i, path)
    return records


def latest_by_trial(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for r in records:
        latest[r["trial_id"]] = r
    return latest


def completed_trial_ids(records: list[dict[str, Any]]) -> set[str]:
    return {tid for tid, r in latest_by_trial(records).items() if r.get("status") in DONE_STATUSES}


def check_settings_consistency(trials: list[Trial], records: list[dict[str, Any]],
                               params_by_model: dict[str, dict[str, Any]]) -> None:
    """Refuse to mix trials generated under different settings for the same trial ID."""
    latest = latest_by_trial(records)
    for t in trials:
        prev = latest.get(t.trial_id)
        if not prev or prev.get("status") not in DONE_STATUSES:
            continue
        current = json.dumps(params_by_model[t.model_id], sort_keys=True)
        if prev.get("generation_settings") != current:
            raise ExperimentConfigError(
                f"Existing trial {t.trial_id} ({t.model_id}, {t.item_id}) was run with settings "
                f"{prev.get('generation_settings')} but current settings are {current}. "
                "Move results/raw/llm_responses.jsonl aside to start a new run with different settings."
            )
        if prev.get("prompt") != t.prompt:
            raise ExperimentConfigError(
                f"Existing trial {t.trial_id} ({t.item_id}) used a different prompt than the current "
                "selected_questions.csv. Move results/raw/llm_responses.jsonl aside before changing prompts."
            )


def _classify(exc: Exception) -> str:
    names = {cls.__name__ for cls in type(exc).__mro__}
    if names & FATAL_ERRORS:
        return "fatal"
    if names & TRANSIENT_ERRORS:
        return "transient"
    return "other"


def _default_completion(**kwargs: Any) -> Any:
    import litellm

    return litellm.completion(**kwargs)


def _extract(response: Any) -> dict[str, Any]:
    def get(obj: Any, key: str) -> Any:
        if obj is None:
            return None
        if isinstance(obj, dict):
            return obj.get(key)
        return getattr(obj, key, None)

    choice = (get(response, "choices") or [None])[0]
    message = get(choice, "message")
    usage = get(response, "usage")
    return {
        "raw_response": get(message, "content"),
        "finish_reason": get(choice, "finish_reason"),
        "response_model_id": get(response, "model"),
        "prompt_tokens": get(usage, "prompt_tokens"),
        "completion_tokens": get(usage, "completion_tokens"),
        "total_tokens": get(usage, "total_tokens"),
    }


def call_with_retries(
    model_id: str,
    prompt: str,
    params: dict[str, Any],
    completion_fn: Callable[..., Any],
    max_retries: int,
    backoff_base_s: float,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """One fresh request: a single user message, never any prior trial in context."""
    attempts = 0
    while True:
        attempts += 1
        start = time.monotonic()
        try:
            response = completion_fn(model=model_id, messages=[{"role": "user", "content": prompt}], **params)
            out = _extract(response)
            out.update(status="ok", error=None, attempts=attempts, latency_s=round(time.monotonic() - start, 3))
            return out
        except Exception as exc:  # noqa: BLE001 - every failure is recorded, none is swallowed
            kind = _classify(exc)
            msg = f"{type(exc).__name__}: {exc}"[:2000]
            if kind == "transient" and attempts <= max_retries:
                delay = min(backoff_base_s * (2 ** (attempts - 1)), 60.0)
                logger.warning("Transient error for %s (attempt %d): %s; retrying in %.1fs",
                               model_id, attempts, type(exc).__name__, delay)
                sleep_fn(delay)
                continue
            return {"status": "api_error", "error": msg, "error_kind": kind, "attempts": attempts,
                    "raw_response": None, "latency_s": round(time.monotonic() - start, 3)}


@dataclass
class RunPlan:
    trials: list[Trial]
    already_done: int
    to_run: list[Trial]
    models: list[tuple[str, str | None]]
    missing_keys: dict[str, list[str]]
    params_by_model: dict[str, dict[str, Any]]
    review_problems: list[str]
    pending_items: list[str]
    n_approved: int


def plan_run(
    cfg: Config,
    selected: pd.DataFrame,
    conditions: list[str],
    repeats: int,
    env: dict[str, str] | None = None,
    provider_fn: Callable[[str], str] = provider_for,
) -> RunPlan:
    for c in conditions:
        if c not in CONDITIONS:
            raise ExperimentConfigError(f"Unknown prompt condition '{c}'. Use: {', '.join(CONDITIONS)}")
    if repeats < 1:
        raise ExperimentConfigError("--repeats must be >= 1")
    status = review_status(selected)
    models = resolve_models(cfg, env)
    configured = [(v, m) for v, m in models if m]
    params_by_model = {m: generation_params(cfg, m) for _, m in configured}
    approved = status.approved
    trials = build_trials(
        approved, configured, conditions, repeats,
        cfg.experiment.get("debias_instruction", ""), int(cfg.experiment.get("seed", 0)),
    )
    records = load_records(cfg.responses_jsonl)
    done = completed_trial_ids(records)
    check_settings_consistency(trials, records, params_by_model)
    to_run = [t for t in trials if t.trial_id not in done]
    return RunPlan(
        trials=trials,
        already_done=len(trials) - len(to_run),
        to_run=to_run,
        models=models,
        missing_keys=missing_keys([m for _, m in configured], env, provider_fn),
        params_by_model=params_by_model,
        review_problems=status.problems,
        pending_items=list(status.pending["item_id"]),
        n_approved=len(approved),
    )


def prompt_preview(selected: pd.DataFrame, conditions: list[str], debias_instruction: str) -> pd.DataFrame:
    """Every exact prompt (model-independent) for all non-rejected questions, for human review."""
    rows = []
    for _, q in selected.iterrows():
        if str(q.get("approved", "")).strip().lower() == "no":
            continue
        for cond in conditions:
            for anchor_condition, col in (("low", "low_anchor_text"), ("high", "high_anchor_text")):
                rows.append({
                    "item_id": q["item_id"], "approved": q.get("approved"), "prompt_condition": cond,
                    "anchor_condition": anchor_condition, "anchor_text": q[col],
                    "prompt": render_prompt(str(q["prompt_template"]), str(q[col]),
                                            debias_instruction if cond == "debias" else None),
                })
    return pd.DataFrame(rows)


def write_dry_run_plan(plan: RunPlan, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = {t.trial_id for t in plan.to_run}
    rows = [asdict(t) | {"order_index": i, "already_completed": t.trial_id not in pending}
            for i, t in enumerate(plan.trials)]
    pd.DataFrame(rows).to_csv(path, index=False)


def execute(
    cfg: Config,
    plan: RunPlan,
    completion_fn: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    provider_fn: Callable[[str], str] = provider_for,
) -> dict[str, int]:
    """Run the pending trials, appending one JSON line per trial as soon as it finishes."""
    completion_fn = completion_fn or _default_completion
    exp = cfg.experiment
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = cfg.responses_jsonl
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = {"ok": 0, "invalid_response": 0, "api_error": 0}
    order = {t.trial_id: i for i, t in enumerate(plan.trials)}
    providers = {m: provider_fn(m) for m in plan.params_by_model}
    with path.open("a") as fh:
        for n, t in enumerate(plan.to_run, 1):
            params = plan.params_by_model[t.model_id]
            result = call_with_retries(
                t.model_id, t.prompt, params, completion_fn,
                int(exp.get("max_retries", 4)), float(exp.get("backoff_base_s", 2.0)), sleep_fn,
            )
            parsed = parse_estimate(result.get("raw_response")) if result["status"] == "ok" else None
            status = result["status"]
            if status == "ok" and not parsed.ok:
                status = "invalid_response"
            record = asdict(t) | {
                "run_id": run_id,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "provider": providers[t.model_id],
                "response_model_id": result.get("response_model_id"),
                "generation_settings": json.dumps(params, sort_keys=True),
                "seed": int(exp.get("seed", 0)),
                "order_index": order[t.trial_id],
                "raw_response": result.get("raw_response"),
                "parsed_estimate": parsed.value if parsed else None,
                "parse_status": parsed.status if parsed else None,
                "parse_note": parsed.note if parsed else None,
                "candidate_value": parsed.candidate_value if parsed else None,
                "status": status,
                "error": result.get("error"),
                "attempts": result.get("attempts"),
                "latency_s": result.get("latency_s"),
                "finish_reason": result.get("finish_reason"),
                "prompt_tokens": result.get("prompt_tokens"),
                "completion_tokens": result.get("completion_tokens"),
                "total_tokens": result.get("total_tokens"),
            }
            fh.write(json.dumps(record) + "\n")
            fh.flush()
            counts[status] += 1
            logger.info("[%d/%d] %s %s %s/%s r%d -> %s %s", n, len(plan.to_run), t.model_id, t.item_id,
                        t.prompt_condition, t.anchor_condition, t.repeat, status,
                        record["parsed_estimate"] if status == "ok" else (record["error"] or record["parse_status"]))
            if status == "api_error" and result.get("error_kind") == "fatal":
                raise FatalAPIError(
                    f"Non-retryable API error for {t.model_id}: {result.get('error')}. The failed trial was "
                    "recorded; fix the configuration and re-run (completed trials will not be repeated)."
                )
            interval = float(exp.get("min_interval_s") or 0)
            if interval > 0 and n < len(plan.to_run):
                sleep_fn(interval)
    export_csv(cfg)
    return counts


def export_csv(cfg: Config) -> Path | None:
    records = load_records(cfg.responses_jsonl)
    if not records:
        return None
    pd.DataFrame(records).to_csv(cfg.responses_csv, index=False)
    return cfg.responses_csv
