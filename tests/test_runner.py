"""Runner controls: dry run, resume/duplicate prevention, retries, ordering (SYNTHETIC data, fake API)."""

import json

import pytest

from anchor_study import runner
from anchor_study.cli import main
from anchor_study.runner import (
    ExperimentConfigError, FatalAPIError, build_trials, call_with_retries, execute, load_records, plan_run,
)

ENV = {"MODEL_1": "openai/test-model-a", "MODEL_2": "anthropic/test-model-b"}


def fake_provider(model_id: str) -> str:
    return model_id.split("/", 1)[0]


class FakeAPI:
    """Records every call; answers with a number that depends on the anchor in the prompt."""

    def __init__(self, fail_times: int = 0, exc: type[Exception] | None = None, answer: str | None = None):
        self.calls: list[dict] = []
        self.fail_times = fail_times
        self.exc = exc
        self.answer = answer

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc and len(self.calls) <= self.fail_times:
            raise self.exc("synthetic failure")
        prompt = kwargs["messages"][0]["content"]
        text = self.answer or ("150" if "200" in prompt or "1950" in prompt else "50")
        return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
                "model": kwargs["model"]}


class RateLimitError(Exception):
    pass


class AuthenticationError(Exception):
    pass


def _plan(cfg, selected, conditions=("baseline",), repeats=2):
    return plan_run(cfg, selected, list(conditions), repeats, env=ENV, provider_fn=fake_provider)


def test_trial_count_and_seeded_order(tmp_project, synthetic_selected):
    plan = _plan(tmp_project, synthetic_selected)
    # 2 models x 2 questions x 1 condition x 2 anchors x 2 repeats
    assert len(plan.trials) == 16 and len(plan.to_run) == 16
    again = _plan(tmp_project, synthetic_selected)
    assert [t.trial_id for t in plan.trials] == [t.trial_id for t in again.trials]
    unshuffled = build_trials(synthetic_selected, [(k, v) for k, v in ENV.items()], ["baseline"], 2, "", seed=999)
    assert [t.trial_id for t in unshuffled] != [t.trial_id for t in plan.trials]


def test_unset_model_is_reported_not_substituted(tmp_project, synthetic_selected):
    plan = plan_run(tmp_project, synthetic_selected, ["baseline"], 2, env={"MODEL_1": "openai/x"},
                    provider_fn=fake_provider)
    assert ("MODEL_2", None) in plan.models
    assert {t.model_id for t in plan.trials} == {"openai/x"}


def test_only_selected_providers_need_keys(tmp_project, synthetic_selected):
    plan = plan_run(tmp_project, synthetic_selected, ["baseline"], 1,
                    env={"MODEL_1": "openai/x", "MODEL_2": "openai/y", "OPENAI_API_KEY": "k"},
                    provider_fn=fake_provider)
    assert plan.missing_keys == {}
    plan = _plan(tmp_project, synthetic_selected)
    assert plan.missing_keys == {"openai/test-model-a": ["OPENAI_API_KEY"],
                                 "anthropic/test-model-b": ["ANTHROPIC_API_KEY"]}


def test_each_call_is_fresh_single_message(tmp_project, synthetic_selected):
    api = FakeAPI()
    execute(tmp_project, _plan(tmp_project, synthetic_selected), completion_fn=api, provider_fn=fake_provider)
    assert len(api.calls) == 16
    assert all(len(c["messages"]) == 1 and c["messages"][0]["role"] == "user" for c in api.calls)
    assert all(c["temperature"] == 1.0 for c in api.calls)


def test_records_contain_required_fields(tmp_project, synthetic_selected):
    execute(tmp_project, _plan(tmp_project, synthetic_selected), completion_fn=FakeAPI(), provider_fn=fake_provider)
    recs = load_records(tmp_project.responses_jsonl)
    assert len(recs) == 16
    r = recs[0]
    for key in ("item_id", "study_id", "provider", "model_id", "anchor_condition", "anchor_value",
                "prompt_condition", "prompt", "raw_response", "parsed_estimate", "repeat", "trial_id",
                "timestamp_utc", "generation_settings", "status", "error", "total_tokens"):
        assert key in r
    assert json.loads(r["generation_settings"])["temperature"] == 1.0
    assert tmp_project.responses_csv.exists()


def test_resume_does_not_duplicate_completed_trials(tmp_project, synthetic_selected):
    execute(tmp_project, _plan(tmp_project, synthetic_selected), completion_fn=FakeAPI(), provider_fn=fake_provider)
    plan2 = _plan(tmp_project, synthetic_selected)
    assert plan2.already_done == 16 and plan2.to_run == []
    api = FakeAPI()
    execute(tmp_project, plan2, completion_fn=api, provider_fn=fake_provider)
    assert api.calls == []
    assert len(load_records(tmp_project.responses_jsonl)) == 16


def test_resume_after_interruption_runs_only_missing(tmp_project, synthetic_selected):
    plan = _plan(tmp_project, synthetic_selected)
    plan.to_run = plan.to_run[:5]
    execute(tmp_project, plan, completion_fn=FakeAPI(), provider_fn=fake_provider)
    plan2 = _plan(tmp_project, synthetic_selected)
    assert plan2.already_done == 5 and len(plan2.to_run) == 11


def test_invalid_responses_are_recorded_and_not_rerolled(tmp_project, synthetic_selected):
    execute(tmp_project, _plan(tmp_project, synthetic_selected), completion_fn=FakeAPI(answer="between 1 and 2"),
            provider_fn=fake_provider)
    recs = load_records(tmp_project.responses_jsonl)
    assert {r["status"] for r in recs} == {"invalid_response"}
    assert all(r["raw_response"] == "between 1 and 2" for r in recs)
    assert _plan(tmp_project, synthetic_selected).to_run == []


def test_transient_errors_retry_with_exponential_backoff():
    sleeps = []
    api = FakeAPI(fail_times=2, exc=RateLimitError)
    out = call_with_retries("m", "p", {}, api, max_retries=3, backoff_base_s=1.0, sleep_fn=sleeps.append)
    assert out["status"] == "ok" and out["attempts"] == 3
    assert sleeps == [1.0, 2.0]


def test_retries_are_limited_and_failure_is_recorded(tmp_project, synthetic_selected):
    api = FakeAPI(fail_times=10_000, exc=RateLimitError)
    counts = execute(tmp_project, _plan(tmp_project, synthetic_selected), completion_fn=api,
                     sleep_fn=lambda s: None, provider_fn=fake_provider)
    assert counts["api_error"] == 16
    assert len(api.calls) == 16 * 3  # 1 try + max_retries (2)
    # API errors are retried on the next run (they produced no response).
    assert len(_plan(tmp_project, synthetic_selected).to_run) == 16


def test_fatal_error_stops_run_and_is_recorded(tmp_project, synthetic_selected):
    api = FakeAPI(fail_times=1, exc=AuthenticationError)
    with pytest.raises(FatalAPIError):
        execute(tmp_project, _plan(tmp_project, synthetic_selected), completion_fn=api, provider_fn=fake_provider)
    recs = load_records(tmp_project.responses_jsonl)
    assert len(recs) == 1 and recs[0]["status"] == "api_error"


def test_changed_settings_are_refused(tmp_project, synthetic_selected):
    execute(tmp_project, _plan(tmp_project, synthetic_selected), completion_fn=FakeAPI(), provider_fn=fake_provider)
    tmp_project.raw["experiment"]["temperature"] = 0.0
    with pytest.raises(ExperimentConfigError, match="settings"):
        _plan(tmp_project, synthetic_selected)


def test_unknown_condition_rejected(tmp_project, synthetic_selected):
    with pytest.raises(ExperimentConfigError):
        _plan(tmp_project, synthetic_selected, conditions=("baseline", "sarcastic"))


def test_dry_run_makes_zero_api_calls(tmp_project, synthetic_selected, monkeypatch, capsys):
    tmp_project.processed_dir.mkdir(parents=True)
    synthetic_selected.to_csv(tmp_project.selected_path, index=False)
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)

    def boom(**kwargs):
        raise AssertionError("API must not be called in dry-run mode")

    monkeypatch.setattr(runner, "_default_completion", boom)
    import litellm

    monkeypatch.setattr(litellm, "completion", boom)
    code = main(["--config", str(tmp_project.root / "config.yaml"), "run", "--dry-run",
                 "--conditions", "baseline,debias"])
    out = capsys.readouterr().out
    assert code == 0
    assert "EXPECTED API CALLS: 32" in out
    assert "0 API calls made" in out
    assert not tmp_project.responses_jsonl.exists()
    assert (tmp_project.results_dir / "raw" / "dry_run_plan.csv").exists()


def test_paid_run_refused_while_questions_pending(tmp_project, synthetic_selected, monkeypatch, capsys):
    tmp_project.processed_dir.mkdir(parents=True)
    df = synthetic_selected.copy()
    df.loc[1, "approved"] = "pending"
    df.to_csv(tmp_project.selected_path, index=False)
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setattr(runner, "_default_completion", lambda **k: (_ for _ in ()).throw(AssertionError()))
    code = main(["--config", str(tmp_project.root / "config.yaml"), "run", "--yes"])
    assert code == 2
    assert "pending review" in capsys.readouterr().out
    assert not tmp_project.responses_jsonl.exists()
