"""Configuration loading and path resolution."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

DEFAULT_FILTERS: dict[str, Any] = {
    "scaletype": [1],
    "stimulitype": [1],
    "anchortype": [2],
    "comparative_question": [1],
    "min_n_per_condition": 10,
    "require_single_anchor_per_condition": True,
}

CODE_FILTER_COLUMNS = ("scaletype", "stimulitype", "anchortype", "comparative_question")


@dataclass
class Config:
    root: Path
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def raw_data_path(self) -> Path:
        return self.root / self.raw["paths"]["raw_data"]

    @property
    def processed_dir(self) -> Path:
        return self.root / self.raw["paths"]["processed_dir"]

    @property
    def results_dir(self) -> Path:
        return self.root / self.raw["paths"]["results_dir"]

    @property
    def candidates_path(self) -> Path:
        return self.processed_dir / "candidate_questions.csv"

    @property
    def selected_path(self) -> Path:
        return self.processed_dir / "selected_questions.csv"

    @property
    def responses_jsonl(self) -> Path:
        return self.results_dir / "raw" / "llm_responses.jsonl"

    @property
    def responses_csv(self) -> Path:
        return self.results_dir / "raw" / "llm_responses.csv"

    @property
    def tables_dir(self) -> Path:
        return self.results_dir / "tables"

    @property
    def figures_dir(self) -> Path:
        return self.results_dir / "figures"

    @property
    def filters(self) -> dict[str, Any]:
        merged = dict(DEFAULT_FILTERS)
        merged.update(self.raw.get("filters") or {})
        return merged

    @property
    def selection(self) -> dict[str, Any]:
        return self.raw.get("selection") or {}

    @property
    def experiment(self) -> dict[str, Any]:
        return self.raw.get("experiment") or {}

    @property
    def analysis(self) -> dict[str, Any]:
        return self.raw.get("analysis") or {}

    @property
    def dataset(self) -> dict[str, Any]:
        return self.raw.get("dataset") or {}

    def filter_relaxations(self) -> list[str]:
        """Human-readable list of deviations from the default (strict) eligibility filters."""
        notes = []
        for key, default in DEFAULT_FILTERS.items():
            value = self.filters.get(key)
            if value != default:
                notes.append(f"filters.{key}: default {default!r} -> configured {value!r}")
        return notes


def find_root(start: Path | None = None) -> Path:
    """Walk upwards from `start` (default: cwd) to the directory holding config.yaml."""
    here = (start or Path.cwd()).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "config.yaml").is_file():
            return candidate
    raise FileNotFoundError(
        "config.yaml not found in the current directory or any parent. "
        "Run commands from the project root or pass --config."
    )


def load_config(path: str | Path | None = None) -> Config:
    if path is None:
        root = find_root()
        cfg_path = root / "config.yaml"
    else:
        cfg_path = Path(path).resolve()
        root = cfg_path.parent
    with cfg_path.open() as fh:
        raw = yaml.safe_load(fh) or {}
    logger.debug("Loaded config from %s", cfg_path)
    return Config(root=root, raw=raw)
