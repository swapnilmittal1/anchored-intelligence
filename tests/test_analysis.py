"""Human-vs-LLM analysis and plotting on SYNTHETIC fake-API responses (tmp dirs only)."""

import pandas as pd
import pytest

from anchor_study import analysis, plotting
from anchor_study.runner import execute, plan_run

from .test_runner import ENV, FakeAPI, fake_provider


def _run(cfg, selected, conditions=("baseline",)):
    plan = plan_run(cfg, selected, list(conditions), 2, env=ENV, provider_fn=fake_provider)
    execute(cfg, plan, completion_fn=FakeAPI(), provider_fn=fake_provider)
    return analysis.load_latest_responses(cfg.responses_jsonl)


def test_per_question_llm_ai(tmp_project, synthetic_selected):
    resp = _run(tmp_project, synthetic_selected)
    per_q = analysis.per_question_llm(resp, synthetic_selected)
    assert len(per_q) == 4  # 2 models x 2 questions
    row = per_q[(per_q["item_id"] == "synth-1")].iloc[0]
    # FakeAPI answers 50 for low (10) and 150 for high (200) anchors
    assert row["llm_ai"] == pytest.approx((150 - 50) / 190)
    assert row["llm_minus_human_ai"] == pytest.approx(row["llm_ai"] - 80 / 190)
    assert row["n_valid_low"] == 2 and row["n_valid_high"] == 2


def test_invalid_responses_counted_not_used(tmp_project, synthetic_selected):
    plan = plan_run(tmp_project, synthetic_selected, ["baseline"], 2, env=ENV, provider_fn=fake_provider)
    execute(tmp_project, plan, completion_fn=FakeAPI(answer="no idea"), provider_fn=fake_provider)
    per_q = analysis.per_question_llm(analysis.load_latest_responses(tmp_project.responses_jsonl), synthetic_selected)
    assert per_q["llm_ai"].isna().all()
    assert (per_q["n_invalid_response"] == 4).all()


def test_summaries_and_figures(tmp_project, synthetic_selected, tmp_path):
    resp = _run(tmp_project, synthetic_selected, ("baseline", "debias"))
    per_q = analysis.per_question_llm(resp, synthetic_selected)
    summ = analysis.summarize_models(per_q, n_boot=100, ci=0.95, seed=0).rows
    assert set(summ["prompt_condition"]) == {"baseline", "debias"}
    deb = analysis.debias_comparison(per_q, 100, 0.95, 0)
    assert len(deb) == 2
    assert plotting.plot_human_vs_llm(per_q, tmp_path / "a.png", n_boot=50).exists()
    assert plotting.plot_question_comparison(per_q, tmp_path / "b.png").exists()
    assert plotting.plot_scatter(per_q, tmp_path / "c.png").exists()
    assert plotting.plot_debias(per_q, tmp_path / "d.png").exists()


def test_no_llm_data_draws_no_llm_figures(tmp_path):
    empty = pd.DataFrame()
    assert plotting.plot_human_vs_llm(empty, tmp_path / "x.png") is None
    assert analysis.per_question_llm(empty, pd.DataFrame({"item_id": []})).empty
    assert not (tmp_path / "x.png").exists()


def test_difference_wording_is_conservative():
    assert "includes 0" in analysis.describe_difference({"mean_diff_ci_low": -0.1, "mean_diff_ci_high": 0.2})
    assert "lower than humans" in analysis.describe_difference({"mean_diff_ci_low": -0.3, "mean_diff_ci_high": -0.1})
