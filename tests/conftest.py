"""Shared pytest fixtures.

ALL DATA IN THIS FILE IS SYNTHETIC AND EXISTS ONLY TO TEST CODE PATHS.
It is never written to data/ or results/ and must never be used as research evidence.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from anchor_study.config import Config


def _rows(study, item, low_anchor, high_anchor, low_est, high_est, true_value=100.0, **codes):
    base = dict(scaletype=1, stimulitype=1, anchortype=2, comparative_question=1, tasktype="quantity",
                link="https://example.invalid/synthetic", reference=f"{study} (SYNTHETIC)")
    base.update(codes)
    out = []
    for i, e in enumerate(low_est):
        out.append(dict(reference_short=study, participant_id=f"L{i}", anchoring_item=item, anchor=low_anchor,
                        anchorhigh=0, estimate=e, true_value=true_value, **base))
    for i, e in enumerate(high_est):
        out.append(dict(reference_short=study, participant_id=f"H{i}", anchoring_item=item, anchor=high_anchor,
                        anchorhigh=1, estimate=e, true_value=true_value, **base))
    return out


@pytest.fixture
def synthetic_opaq() -> pd.DataFrame:
    """SYNTHETIC OpAQ-shaped rows covering every filter branch."""
    rows = []
    # Eligible: same item description in two different studies -> must be two tasks.
    rows += _rows("Synth A, 2020", "Number of widgets", 10, 200, [40 + i for i in range(12)], [120 + i for i in range(12)])
    rows += _rows("Synth B, 2021", "Number of widgets", 20, 300, [50 + i for i in range(12)], [100 + i for i in range(12)])
    # Closed scale -> excluded by scaletype.
    rows += _rows("Synth C", "Closed-scale item", 10, 90, [30] * 12, [60] * 12, scaletype=2)
    # Only a low condition -> excluded.
    rows += _rows("Synth D", "One-sided item", 10, 90, [30] * 12, [])
    # Two distinct high anchors -> ambiguous, excluded.
    multi = _rows("Synth E", "Multi-anchor item", 10, 90, [30] * 12, [60] * 12)
    for r in multi[-6:]:
        r["anchor"] = 95
    rows += multi
    # Equal anchors -> zero difference, excluded.
    rows += _rows("Synth F", "Zero-diff item", 50, 50, [30] * 12, [60] * 12)
    # Too few estimates.
    rows += _rows("Synth G", "Small item", 10, 90, [30] * 5, [60] * 5)
    df = pd.DataFrame(rows)
    # Non-numeric and missing estimates in an otherwise eligible task (must be dropped, not crash).
    extra = _rows("Synth A, 2020", "Number of widgets", 10, 200, ["n/a", None], [])
    return pd.concat([df, pd.DataFrame(extra)], ignore_index=True)


@pytest.fixture
def tmp_project(tmp_path: Path) -> Config:
    """A throwaway project directory with its own config.yaml (results go to tmp, never to the repo)."""
    raw = {
        "paths": {"raw_data": "data/raw/OPAQ_JOPD.csv", "processed_dir": "data/processed", "results_dir": "results"},
        "dataset": {},
        "filters": {"scaletype": [1], "stimulitype": [1], "anchortype": [2], "comparative_question": [1],
                    "min_n_per_condition": 10, "require_single_anchor_per_condition": True},
        "selection": {"n_questions": 2, "require_true_value": True, "max_true_value_ratio": 10,
                      "exclude_keywords": ["predicted"]},
        "experiment": {"model_env_vars": ["MODEL_1", "MODEL_2"], "repeats": 2, "seed": 7651,
                       "temperature": 1.0, "max_tokens": 64, "timeout_s": 5, "max_retries": 2,
                       "backoff_base_s": 0.01, "model_overrides": {},
                       "debias_instruction": "The reference number may be arbitrary."},
        "analysis": {"bootstrap_iterations": 200, "seed": 1, "ci_level": 0.95},
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(raw))
    return Config(root=tmp_path, raw=raw)


@pytest.fixture
def synthetic_selected() -> pd.DataFrame:
    """SYNTHETIC selected_questions table (two approved questions)."""
    return pd.DataFrame([
        dict(item_id="synth-1", reference_short="Synth A", anchoring_item="Number of widgets", tasktype="quantity",
             low_anchor=10.0, high_anchor=200.0, low_anchor_text="10", high_anchor_text="200", true_value=100.0,
             n_low=12, n_high=12, human_median_low=45.0, human_median_high=125.0, human_ai=80 / 190,
             question_text="What is the number of widgets?",
             prompt_template="Is the number of widgets higher or lower than {anchor}? What is the number of widgets? "
                             "Return only a single number.",
             unit="count", stimulus_provenance="adapted_unverified", approved="yes", notes="SYNTHETIC",
             source_link=""),
        dict(item_id="synth-2", reference_short="Synth B", anchoring_item="Year the gadget was invented",
             tasktype="date", low_anchor=1800.0, high_anchor=1950.0, low_anchor_text="1800",
             high_anchor_text="1950", true_value=1900.0, n_low=12, n_high=12, human_median_low=1850.0,
             human_median_high=1920.0, human_ai=70 / 150, question_text="In what year was the gadget invented?",
             prompt_template="Was the gadget invented before or after {anchor}? In what year was the gadget "
                             "invented? Return only the numerical year.",
             unit="year", stimulus_provenance="adapted_unverified", approved="yes", notes="SYNTHETIC",
             source_link=""),
    ])
