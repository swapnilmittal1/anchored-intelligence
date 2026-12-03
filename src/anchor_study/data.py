"""Loading, validating, and filtering the Open Anchoring Quest (OpAQ) dataset.

A *task* is one anchoring item within one source study, i.e. a unique
(`reference_short`, `anchoring_item`) pair. Grouping by study as well as item matters
because the same item description (e.g. "Year the telephone was invented") was used
by several studies with different anchors and samples.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

STUDY_COL = "reference_short"
ITEM_COL = "anchoring_item"
TASK_KEYS = [STUDY_COL, ITEM_COL]

REQUIRED_COLUMNS = [
    "reference_short",
    "participant_id",
    "anchoring_item",
    "anchor",
    "anchorhigh",
    "estimate",
    "true_value",
    "anchortype",
    "stimulitype",
    "scaletype",
    "comparative_question",
]
OPTIONAL_COLUMNS = ["reference", "link", "tasktype", "direction", "incentive", "sampletype", "published"]
NUMERIC_COLUMNS = [
    "anchor",
    "anchorhigh",
    "estimate",
    "true_value",
    "anchortype",
    "stimulitype",
    "scaletype",
    "comparative_question",
    "direction",
    "incentive",
    "sampletype",
]


class DatasetMissingError(FileNotFoundError):
    pass


class SchemaError(ValueError):
    pass


def make_item_id(study: str, item: str) -> str:
    """Stable, short identifier for a study x item task."""
    digest = hashlib.sha1(f"{study}||{item}".encode("utf-8")).hexdigest()[:8]
    return f"opaq-{digest}"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def missing_dataset_message(path: Path) -> str:
    return (
        f"OpAQ dataset not found at {path}.\n"
        "Download the real CSV (no synthetic substitute is used for research outputs):\n"
        "  python -m anchor_study fetch-data\n"
        "or manually: open https://osf.io/5gkf9/ , download OPAQ_JOPD.csv, and save it as\n"
        f"  {path}"
    )


def load_opaq(path: Path) -> pd.DataFrame:
    """Load the OpAQ CSV, validate its schema, and coerce numeric fields safely.

    Non-numeric values in numeric columns become NaN (counted later by `clean_rows`);
    nothing is dropped here.
    """
    path = Path(path)
    if not path.is_file():
        raise DatasetMissingError(missing_dataset_message(path))
    df = pd.read_csv(path, low_memory=False)
    validate_schema(df)
    return coerce_types(df)


def validate_schema(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(
            f"OpAQ CSV is missing required columns: {missing}. Found columns: {list(df.columns)}"
        )


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            original = df[col]
            coerced = pd.to_numeric(original, errors="coerce")
            bad = int((coerced.isna() & original.notna()).sum())
            if bad:
                logger.warning("Column %s: %d non-numeric values coerced to NaN", col, bad)
            df[col] = coerced.astype(float)
    for col in (STUDY_COL, ITEM_COL):
        df[col] = df[col].astype("string").str.strip()
    return df


def audit_summary(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "columns": list(df.columns),
        "n_rows": int(len(df)),
        "missing": df.isna().sum().to_dict(),
        "n_studies": int(df[STUDY_COL].nunique()),
        "n_item_descriptions": int(df[ITEM_COL].nunique()),
        "n_tasks": int(df.groupby(TASK_KEYS).ngroups),
    }


@dataclass
class RowReport:
    total: int
    missing_study_or_item: int
    missing_condition: int
    invalid_condition_code: int
    missing_anchor: int
    missing_estimate: int
    kept: int

    def as_lines(self) -> list[str]:
        return [
            f"rows in file:                         {self.total}",
            f"  dropped, missing study/item:        {self.missing_study_or_item}",
            f"  dropped, missing anchorhigh:        {self.missing_condition}",
            f"  dropped, anchorhigh not 0/1:        {self.invalid_condition_code}",
            f"  dropped, missing/non-numeric anchor:   {self.missing_anchor}",
            f"  dropped, missing/non-numeric estimate: {self.missing_estimate}",
            f"rows kept for task construction:      {self.kept}",
        ]


def clean_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, RowReport]:
    """Drop rows that cannot contribute a valid (condition, anchor, estimate) observation."""
    total = len(df)
    d = df[df[STUDY_COL].notna() & df[ITEM_COL].notna()]
    n_key = total - len(d)
    n_cond = int(d["anchorhigh"].isna().sum())
    d = d[d["anchorhigh"].notna()]
    n_code = int((~d["anchorhigh"].isin([0.0, 1.0])).sum())
    d = d[d["anchorhigh"].isin([0.0, 1.0])]
    finite_anchor = np.isfinite(d["anchor"].to_numpy(dtype=float, na_value=np.nan))
    n_anchor = int((~finite_anchor).sum())
    d = d[finite_anchor]
    finite_est = np.isfinite(d["estimate"].to_numpy(dtype=float, na_value=np.nan))
    n_est = int((~finite_est).sum())
    d = d[finite_est].copy()
    d["anchorhigh"] = d["anchorhigh"].astype(int)
    report = RowReport(total, n_key, n_cond, n_code, n_anchor, n_est, len(d))
    return d, report


def _code_set(series: pd.Series) -> str:
    vals = sorted({int(v) for v in series.dropna().unique()})
    missing = series.isna().any()
    parts = [str(v) for v in vals] + (["NA"] if missing else [])
    return "|".join(parts)


def build_tasks(clean: pd.DataFrame) -> pd.DataFrame:
    """One row per study x item with condition sizes, anchors, and study-design codes."""
    records = []
    for (study, item), g in clean.groupby(TASK_KEYS, sort=True):
        low = g[g["anchorhigh"] == 0]
        high = g[g["anchorhigh"] == 1]
        tv = g["true_value"].dropna().unique()
        rec: dict[str, Any] = {
            "item_id": make_item_id(study, item),
            STUDY_COL: study,
            ITEM_COL: item,
            "n_low": len(low),
            "n_high": len(high),
            "n_distinct_low_anchors": int(low["anchor"].nunique()),
            "n_distinct_high_anchors": int(high["anchor"].nunique()),
            "low_anchor": float(low["anchor"].iloc[0]) if low["anchor"].nunique() == 1 else (
                float(low["anchor"].median()) if len(low) else np.nan),
            "high_anchor": float(high["anchor"].iloc[0]) if high["anchor"].nunique() == 1 else (
                float(high["anchor"].median()) if len(high) else np.nan),
            "true_value": float(tv[0]) if len(tv) == 1 else np.nan,
            "n_distinct_true_values": len(tv),
        }
        for col in ("scaletype", "stimulitype", "anchortype", "comparative_question",
                    "direction", "incentive", "sampletype"):
            if col in g.columns:
                rec[col] = _code_set(g[col])
        for col in ("tasktype", "link", "reference", "published"):
            if col in g.columns:
                vals = g[col].dropna().unique()
                rec[col] = vals[0] if len(vals) else None
        records.append(rec)
    return pd.DataFrame.from_records(records)


def _codes_allowed(code_str: str, allowed: list[int]) -> bool:
    if not code_str:
        return False
    parts = code_str.split("|")
    if "NA" in parts:
        return False
    return all(int(p) in allowed for p in parts)


def filter_tasks(tasks: pd.DataFrame, filters: dict[str, Any]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Apply eligibility filters in a fixed order.

    Returns all tasks annotated with `exclusion_reason` (empty string = eligible) and the
    filtering funnel (number of tasks remaining after each stage).
    """
    tasks = tasks.copy()
    tasks["exclusion_reason"] = ""
    funnel: list[dict[str, Any]] = [
        {"stage": "study x item tasks with >= 1 valid row", "remaining": len(tasks), "removed": 0}]

    def stage(name: str, ok: pd.Series) -> None:
        active = tasks["exclusion_reason"] == ""
        newly = active & ~ok
        tasks.loc[newly, "exclusion_reason"] = name
        remaining = int((tasks["exclusion_reason"] == "").sum())
        funnel.append({"stage": name, "remaining": remaining, "removed": int(newly.sum())})

    stage("has both low and high anchor conditions", (tasks["n_low"] > 0) & (tasks["n_high"] > 0))

    for col in ("scaletype", "stimulitype", "anchortype", "comparative_question"):
        allowed = filters.get(col)
        if allowed is None:
            funnel.append({"stage": f"{col} filter DISABLED", "remaining": funnel[-1]["remaining"], "removed": 0})
            continue
        allowed = [int(a) for a in allowed]
        stage(f"{col} in {allowed}", tasks[col].apply(lambda s: _codes_allowed(s, allowed)))

    if filters.get("require_single_anchor_per_condition", True):
        stage(
            "exactly one distinct anchor per condition",
            (tasks["n_distinct_low_anchors"] == 1) & (tasks["n_distinct_high_anchors"] == 1),
        )
    else:
        funnel.append({"stage": "single-anchor filter DISABLED (median anchor used)",
                       "remaining": funnel[-1]["remaining"], "removed": 0})

    stage("high anchor > low anchor (non-zero difference)", tasks["high_anchor"] > tasks["low_anchor"])

    min_n = int(filters.get("min_n_per_condition", 10))
    stage(f">= {min_n} valid estimates per condition", (tasks["n_low"] >= min_n) & (tasks["n_high"] >= min_n))
    return tasks, funnel


def restrictive_filter_report(funnel: list[dict[str, Any]], needed: int) -> str | None:
    """If fewer than `needed` tasks survive, name the stage that removed the most tasks."""
    final = funnel[-1]["remaining"]
    if final >= needed:
        return None
    worst = max(funnel[1:], key=lambda s: s["removed"])
    return (
        f"Only {final} eligible tasks (< {needed} requested). The most restrictive stage was "
        f"'{worst['stage']}' (removed {worst['removed']}). To relax it, edit `filters` in config.yaml; "
        "the relaxation will be reported in every audit and summary."
    )
