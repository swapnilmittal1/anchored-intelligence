"""Dataset loading, cleaning, grouping, and filtering (SYNTHETIC fixtures only)."""

import pandas as pd
import pytest

from anchor_study.config import DEFAULT_FILTERS
from anchor_study.data import (
    DatasetMissingError, SchemaError, build_tasks, clean_rows, coerce_types, filter_tasks, load_opaq,
    restrictive_filter_report, validate_schema,
)
from anchor_study.human import human_task_stats


def _pipeline(df, filters=None):
    clean, report = clean_rows(coerce_types(df))
    tasks = build_tasks(clean)
    tasks, funnel = filter_tasks(tasks, filters or DEFAULT_FILTERS)
    return clean, report, tasks, funnel


def test_missing_file_gives_download_instructions(tmp_path):
    with pytest.raises(DatasetMissingError) as exc:
        load_opaq(tmp_path / "nope.csv")
    assert "osf.io/5gkf9" in str(exc.value)


def test_schema_validation_names_missing_columns():
    with pytest.raises(SchemaError, match="estimate"):
        validate_schema(pd.DataFrame({"reference_short": [], "anchoring_item": []}))


def test_nonnumeric_and_missing_estimates_are_dropped_and_counted(synthetic_opaq):
    _, report, _, _ = _pipeline(synthetic_opaq)
    assert report.missing_estimate == 2
    assert report.kept == report.total - 2


def test_grouping_is_by_study_and_item(synthetic_opaq):
    _, _, tasks, _ = _pipeline(synthetic_opaq)
    widgets = tasks[tasks["anchoring_item"] == "Number of widgets"]
    assert len(widgets) == 2
    assert set(widgets["reference_short"]) == {"Synth A, 2020", "Synth B, 2021"}
    assert widgets["item_id"].nunique() == 2


def test_filters_and_reasons(synthetic_opaq):
    _, _, tasks, funnel = _pipeline(synthetic_opaq)
    reasons = dict(zip(tasks["anchoring_item"] + "|" + tasks["reference_short"], tasks["exclusion_reason"]))
    assert reasons["Number of widgets|Synth A, 2020"] == ""
    assert reasons["Number of widgets|Synth B, 2021"] == ""
    assert reasons["One-sided item|Synth D"].startswith("has both")
    assert reasons["Closed-scale item|Synth C"].startswith("scaletype")
    assert reasons["Multi-anchor item|Synth E"].startswith("exactly one distinct anchor")
    assert reasons["Zero-diff item|Synth F"].startswith("high anchor > low anchor")
    assert reasons["Small item|Synth G"].startswith(">= 10")
    assert funnel[0]["remaining"] == 7
    assert funnel[-1]["remaining"] == 2
    assert sum(s["removed"] for s in funnel) == 5


def test_relaxing_min_n_is_explicit(synthetic_opaq):
    relaxed = dict(DEFAULT_FILTERS, min_n_per_condition=5)
    _, _, tasks, _ = _pipeline(synthetic_opaq, relaxed)
    assert "Small item" in set(tasks.loc[tasks["exclusion_reason"] == "", "anchoring_item"])


def test_restrictive_filter_report(synthetic_opaq):
    _, _, _, funnel = _pipeline(synthetic_opaq)
    msg = restrictive_filter_report(funnel, needed=10)
    assert msg is not None and "most restrictive" in msg
    assert restrictive_filter_report(funnel, needed=2) is None


def test_human_stats_on_eligible_tasks(synthetic_opaq):
    clean, _, tasks, _ = _pipeline(synthetic_opaq)
    eligible = tasks[tasks["exclusion_reason"] == ""]
    stats = human_task_stats(clean, eligible, n_boot=100).set_index("reference_short")
    a = stats.loc["Synth A, 2020"]
    # low estimates 40..51 -> median 45.5; high 120..131 -> 125.5; anchors 10 / 200
    assert a["human_median_low"] == pytest.approx(45.5)
    assert a["human_median_high"] == pytest.approx(125.5)
    assert a["human_ai"] == pytest.approx(80 / 190)
    assert a["n_low"] == 12  # the two invalid estimates were not counted
