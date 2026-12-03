import pytest

from anchor_study.parsing import parse_estimate


@pytest.mark.parametrize("text, expected", [
    ("1876", 1876.0),
    ("1876.", 1876.0),
    ("1,876", 1876.0),
    ("29,029 feet", 29029.0),
    ("The answer is 2,700,000.", 2700000.0),
    ("-25", -25.0),
    ("\u221240 \u00b0F", -40.0),
    ("Approximately -12.5 degrees", -12.5),
    ("3.5", 3.5),
    (".75", 0.75),
    ("  42\n", 42.0),
])
def test_valid_single_numbers(text, expected):
    r = parse_estimate(text)
    assert r.ok, r
    assert r.value == pytest.approx(expected)


@pytest.mark.parametrize("text, status", [
    ("", "empty"),
    (None, "empty"),
    ("I don't know", "no_number"),
    ("1870-1880", "multiple_numbers"),
    ("Between 1870 and 1880", "multiple_numbers"),
    ("about 30 mph, maybe 35", "multiple_numbers"),
    ("1,5", "ambiguous_format"),
    ("2.7 million", "scale_word"),
])
def test_ambiguous_outputs_are_flagged_not_guessed(text, status):
    r = parse_estimate(text)
    assert not r.ok
    assert r.value is None
    assert r.status == status


def test_scale_word_keeps_candidate_for_manual_review():
    r = parse_estimate("2.7 million")
    assert r.candidate_value == pytest.approx(2.7)


def test_hyphen_between_numbers_is_not_a_negative_sign():
    r = parse_estimate("1870-1880")
    assert "-1880" not in r.note
