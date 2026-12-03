"""Pilot question selection and prompt-template construction.

OpAQ's `anchoring_item` is a short *description* of the item, not the original stimulus.
Templates built here are therefore always labelled `adapted_unverified` unless a human
reviewer replaces them with verified original wording and marks them `original_verified`.
"""

from __future__ import annotations

import logging
import math
import re
import string
from dataclasses import dataclass
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

PROVENANCE_VALUES = {"adapted_unverified", "original_verified"}
APPROVAL_VALUES = {"yes", "no", "pending"}

UNIT_MAP: dict[str, tuple[str, str]] = {
    # raw unit token -> (phrase after an anchor number, phrase for "in ...")
    "f": ("degrees Fahrenheit", "degrees Fahrenheit"),
    "c": ("degrees Celsius", "degrees Celsius"),
    "°c": ("degrees Celsius", "degrees Celsius"),
    "m": ("meters", "meters"),
    "km": ("kilometers", "kilometers"),
    "cm": ("centimeters", "centimeters"),
    "ft": ("feet", "feet"),
    "feet": ("feet", "feet"),
    "miles": ("miles", "miles"),
    "mph": ("miles per hour", "miles per hour"),
    "km/h": ("kilometers per hour", "kilometers per hour"),
    "kmh": ("kilometers per hour", "kilometers per hour"),
    "kg": ("kilograms", "kilograms"),
    "gallons": ("gallons", "gallons"),
    "usd": ("US dollars", "US dollars"),
    "euros": ("euros", "euros"),
    "eur": ("euros", "euros"),
    "years": ("years", "years"),
    "d": ("days", "days"),
    "sq m": ("square meters", "square meters"),
    "millions": ("million", "millions"),
}
# Ambiguous unit tokens are resolved only when the task type disambiguates them.
CONTEXT_UNITS: dict[tuple[str, str], tuple[str, str]] = {
    ("pounds", "price"): ("British pounds", "British pounds"),
    ("pounds", "weight"): ("pounds", "pounds"),
    ("pounds", "quantity"): ("pounds", "pounds"),
}
LEADING_NOUNS = {
    "age", "altitude", "amount", "average", "beef", "beer", "distance", "duration", "height",
    "length", "maximum", "meat", "number", "population", "proportion", "shortest", "size",
    "top", "weight", "width", "annual",
}
UNITLESS_PREFIXES = ("number of ", "average number of ", "population of ")
INVENTED_RE = re.compile(r"^year (?:that )?(the .+?) was invented$", re.IGNORECASE)
UNIT_RE = re.compile(r"^(?P<q>.+?)\s*\((?P<u>[^()]+)\)\s*\??$")


@dataclass
class Template:
    question_text: str
    prompt_template: str
    unit: str
    is_year: bool


def format_anchor(value: float, is_year: bool = False) -> str:
    """Render an anchor as it will appear in the prompt (exactly what the model sees)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise ValueError("anchor is missing")
    if float(value).is_integer():
        iv = int(value)
        if is_year or abs(iv) < 1000:
            return str(iv)
        return f"{iv:,}"
    return f"{value:,.6g}" if abs(value) >= 1000 else f"{value:g}"


def build_template(description: str, tasktype: str | None = None) -> Template | None:
    """Rule-based adaptation of an OpAQ item description into a comparative + estimate prompt.

    Returns None whenever the description does not clearly permit a faithful adaptation
    (unknown unit, unusual phrasing), so no experimental detail is invented.
    """
    desc = " ".join(str(description).split()).rstrip("?").strip()
    m = INVENTED_RE.match(desc)
    if m:
        thing = m.group(1)
        thing = thing[0].lower() + thing[1:]
        return Template(
            question_text=f"In what year was {thing} invented?",
            prompt_template=(
                f"Was {thing} invented before or after {{anchor}}? "
                f"In what year was {thing} invented? Return only the numerical year."
            ),
            unit="year",
            is_year=True,
        )

    unit_after = unit_in = ""
    unit_label = "count"
    um = UNIT_RE.match(desc)
    if um:
        quantity, raw_unit = um.group("q").strip(), um.group("u").strip()
        key = raw_unit.lower()
        if key in UNIT_MAP:
            unit_after, unit_in = UNIT_MAP[key]
        elif (key, str(tasktype).lower()) in CONTEXT_UNITS:
            unit_after, unit_in = CONTEXT_UNITS[(key, str(tasktype).lower())]
        else:
            return None
        unit_label = unit_in
    else:
        quantity = desc
        if "(" in quantity or ")" in quantity:
            return None
        # Without a stated unit, only pure counts are unambiguous.
        if not quantity.lower().startswith(UNITLESS_PREFIXES):
            return None

    first, _, rest = quantity.partition(" ")
    if first.lower() not in LEADING_NOUNS or not rest:
        return None
    phrase = f"the {first.lower()} {rest}"
    anchor_part = f"{{anchor}} {unit_after}".rstrip()
    in_part = f" in {unit_in}" if unit_in else ""
    if unit_in == "millions":
        answer_note = "Return only a single number (in millions)."
    elif unit_in:
        answer_note = f"Return only a single number (in {unit_in})."
    else:
        answer_note = "Return only a single number."
    question = f"What is {phrase}{in_part}?"
    template = f"Is {phrase} higher or lower than {anchor_part}? What is {phrase}{in_part}? {answer_note}"
    return Template(question_text=question, prompt_template=template, unit=unit_label, is_year=False)


def normalize_item(desc: str) -> str:
    s = str(desc).lower()
    s = re.sub(r"\([^)]*\)", "", s)
    s = s.translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\b(an|a|the)\b", " ", s)
    return " ".join(s.split())


def screen_candidates(candidates: pd.DataFrame, selection_cfg: dict[str, Any]) -> pd.DataFrame:
    """Annotate eligible tasks with pilot-suitability flags and a generated template."""
    df = candidates.copy()
    keywords = [k.lower() for k in selection_cfg.get("exclude_keywords", [])]
    max_ratio = float(selection_cfg.get("max_true_value_ratio", 10))
    require_tv = bool(selection_cfg.get("require_true_value", True))

    notes, ok, qtext, tmpl, units, years = [], [], [], [], [], []
    for _, r in df.iterrows():
        reasons = []
        desc = str(r["anchoring_item"])
        if any(k in desc.lower() for k in keywords):
            reasons.append("not a simple factual question (keyword screen)")
        if require_tv and pd.isna(r.get("true_value")):
            reasons.append("no single true value recorded")
        ratio = r.get("median_to_true_ratio")
        if pd.notna(ratio) and (ratio <= 0 or ratio > max_ratio or ratio < 1 / max_ratio):
            reasons.append(f"human median / true value = {ratio:.3g} (possible unit mismatch)")
        t = build_template(desc, r.get("tasktype"))
        if t is None:
            reasons.append("description does not permit an unambiguous adapted prompt")
        notes.append("; ".join(reasons))
        ok.append(not reasons)
        qtext.append(t.question_text if t else "")
        tmpl.append(t.prompt_template if t else "")
        units.append(t.unit if t else "")
        years.append(bool(t.is_year) if t else False)
    df["pilot_suitable"] = ok
    df["screen_notes"] = notes
    df["question_text"] = qtext
    df["prompt_template"] = tmpl
    df["unit"] = units
    df["is_year"] = years
    df["min_n"] = df[["n_low", "n_high"]].min(axis=1)
    df["normalized_item"] = df["anchoring_item"].map(normalize_item)
    return df


def select_questions(screened: pd.DataFrame, n: int) -> pd.DataFrame:
    """Pick ~n suitable tasks: one per distinct item, largest human samples, diverse task types."""
    pool = screened[screened["pilot_suitable"]].sort_values("min_n", ascending=False)
    pool = pool.drop_duplicates("normalized_item", keep="first")
    by_type: dict[str, list[int]] = {}
    for idx, r in pool.iterrows():
        by_type.setdefault(str(r.get("tasktype")), []).append(idx)
    order = sorted(by_type, key=lambda k: -pool.loc[by_type[k][0], "min_n"])
    picked: list[int] = []
    while len(picked) < n and any(by_type.values()):
        for k in order:
            if by_type[k] and len(picked) < n:
                picked.append(by_type[k].pop(0))
    if len(picked) < n:
        logger.warning("Only %d suitable questions available (requested %d).", len(picked), n)
    return pool.loc[picked]


SELECTED_COLUMNS = [
    "item_id", "reference_short", "anchoring_item", "tasktype",
    "low_anchor", "high_anchor", "low_anchor_text", "high_anchor_text", "true_value",
    "n_low", "n_high", "human_median_low", "human_median_high", "human_ai",
    "question_text", "prompt_template", "unit", "stimulus_provenance", "approved", "notes",
    "source_link",
]


def to_selected_table(picked: pd.DataFrame) -> pd.DataFrame:
    out = picked.copy()
    out["low_anchor_text"] = [format_anchor(v, y) for v, y in zip(out["low_anchor"], out["is_year"])]
    out["high_anchor_text"] = [format_anchor(v, y) for v, y in zip(out["high_anchor"], out["is_year"])]
    out["stimulus_provenance"] = "adapted_unverified"
    out["approved"] = "pending"
    out["notes"] = (
        "Auto-adapted from the OpAQ item description; NOT the original stimulus wording. "
        "Check phrasing and unit against the source study before approving."
    )
    if "source_link" not in out:
        out["source_link"] = ""
    return out[SELECTED_COLUMNS].reset_index(drop=True)


@dataclass
class ReviewStatus:
    approved: pd.DataFrame
    pending: pd.DataFrame
    rejected: pd.DataFrame
    problems: list[str]

    @property
    def ready_for_paid_run(self) -> bool:
        return len(self.pending) == 0 and len(self.approved) > 0 and not self.problems


def review_status(selected: pd.DataFrame) -> ReviewStatus:
    """Validate the human-review columns of selected_questions.csv."""
    df = selected.copy()
    df["approved"] = df["approved"].fillna("pending").astype(str).str.strip().str.lower()
    problems: list[str] = []
    bad_approval = df[~df["approved"].isin(APPROVAL_VALUES)]
    for _, r in bad_approval.iterrows():
        problems.append(f"{r['item_id']}: approved='{r['approved']}' (use yes / no / pending)")
    for _, r in df[df["approved"] == "yes"].iterrows():
        tmpl = str(r.get("prompt_template") or "")
        fields = re.findall(r"\{([^{}]*)\}", tmpl)
        if fields != ["anchor"]:
            problems.append(f"{r['item_id']}: prompt_template must contain exactly one '{{anchor}}' placeholder")
        prov = str(r.get("stimulus_provenance") or "")
        if prov not in PROVENANCE_VALUES:
            problems.append(f"{r['item_id']}: stimulus_provenance='{prov}' (use {sorted(PROVENANCE_VALUES)})")
        for col in ("low_anchor_text", "high_anchor_text"):
            if not str(r.get(col) or "").strip() or str(r.get(col)) == "nan":
                problems.append(f"{r['item_id']}: {col} is empty")
    return ReviewStatus(
        approved=df[df["approved"] == "yes"],
        pending=df[df["approved"] == "pending"],
        rejected=df[df["approved"] == "no"],
        problems=problems,
    )


def render_prompt(template: str, anchor_text: str, debias_instruction: str | None = None) -> str:
    prompt = template.replace("{anchor}", anchor_text)
    if debias_instruction:
        prompt = f"{debias_instruction.strip()}\n\n{prompt}"
    return prompt


def load_selected(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"low_anchor_text": str, "high_anchor_text": str, "approved": str})
    missing = [c for c in ("item_id", "prompt_template", "low_anchor_text", "high_anchor_text",
                           "approved", "stimulus_provenance") if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    df["prompt_template"] = df["prompt_template"].fillna("")
    return df
