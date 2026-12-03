import pandas as pd

from anchor_study.questions import build_template, format_anchor, render_prompt, review_status


def test_invention_template_matches_comparative_design():
    t = build_template("Year the telephone was invented", "date")
    assert t is not None and t.is_year
    assert t.prompt_template.startswith("Was the telephone invented before or after {anchor}?")


def test_unit_template():
    t = build_template("Height of Mount Everest (feet)", "height")
    assert "{anchor} feet" in t.prompt_template
    assert t.unit == "feet"


def test_ambiguous_descriptions_get_no_template():
    assert build_template("Average salary in the Czech Republic (CZKK)", "price") is None  # unknown unit
    assert build_template("Height of the Zugspitze", "height") is None  # no unit for a measurement
    assert build_template("Earth circumference (km)", "circumference") is None  # unusual phrasing


def test_anchor_formatting():
    assert format_anchor(1830.0, is_year=True) == "1830"
    assert format_anchor(32650.0) == "32,650"
    assert format_anchor(-50.0) == "-50"
    assert format_anchor(2.5) == "2.5"


def test_render_prompt_only_changes_anchor_and_optional_instruction():
    tmpl = "Is X higher or lower than {anchor}? What is X?"
    low, high = render_prompt(tmpl, "10"), render_prompt(tmpl, "200")
    assert low.replace("10", "A") == high.replace("200", "A")
    deb = render_prompt(tmpl, "10", "Ignore arbitrary numbers.")
    assert deb.startswith("Ignore arbitrary numbers.") and deb.endswith(low)


def test_review_status_blocks_pending_and_invalid_rows(synthetic_selected):
    df = synthetic_selected.copy()
    assert review_status(df).ready_for_paid_run
    df.loc[0, "approved"] = "pending"
    st = review_status(df)
    assert not st.ready_for_paid_run and list(st.pending["item_id"]) == ["synth-1"]
    df.loc[0, "approved"] = "yes"
    df.loc[1, "prompt_template"] = "No placeholder here"
    assert any("placeholder" in p for p in review_status(df).problems)
    df = synthetic_selected.copy()
    df.loc[0, "stimulus_provenance"] = "verbatim"
    assert any("stimulus_provenance" in p for p in review_status(df).problems)


def test_rejected_rows_are_excluded(synthetic_selected):
    df = synthetic_selected.copy()
    df.loc[1, "approved"] = "no"
    st = review_status(df)
    assert list(st.approved["item_id"]) == ["synth-1"] and len(st.rejected) == 1
    assert isinstance(st.approved, pd.DataFrame)
