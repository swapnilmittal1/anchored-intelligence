"""Strict numerical parsing of model responses.

A response is accepted only if it contains exactly one unambiguous number. Anything else
is flagged (never guessed) so it can be inspected in results/raw/llm_responses.csv.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

NUMBER_RE = re.compile(
    r"(?<![\d.,])"
    r"(?P<sign>[-\u2212])?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?![\d]|[.,]\d)"
)
SCALE_WORD_RE = re.compile(r"^\s*(thousand|million|billion|trillion)s?\b", re.IGNORECASE)
NEGATIVE_CONTEXT = set(" \t\n(:=~[") | {""}

PARSE_OK = "ok"


@dataclass(frozen=True)
class ParseResult:
    value: float | None
    status: str
    candidate_value: float | None = None
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.status == PARSE_OK


def parse_estimate(text: str | None) -> ParseResult:
    if text is None or not str(text).strip():
        return ParseResult(None, "empty", note="empty response")
    s = str(text).strip()
    matches = list(NUMBER_RE.finditer(s))
    if not matches:
        if re.search(r"\d", s):
            return ParseResult(None, "ambiguous_format", note="digits present but no unambiguous number")
        return ParseResult(None, "no_number", note="no number in response")

    values: list[float] = []
    for m in matches:
        num = float(m.group("num").replace(",", ""))
        if m.group("sign"):
            before = s[m.start() - 1] if m.start() > 0 else ""
            if before in NEGATIVE_CONTEXT:
                num = -num
        values.append(num)

    if len(values) > 1:
        return ParseResult(None, "multiple_numbers", note=f"found {len(values)} numbers: {values}")

    m = matches[0]
    scale = SCALE_WORD_RE.match(s[m.end():])
    if scale:
        return ParseResult(
            None,
            "scale_word",
            candidate_value=values[0],
            note=f"number followed by '{scale.group(1)}'; unit scale ambiguous relative to the question",
        )
    return ParseResult(values[0], PARSE_OK)
