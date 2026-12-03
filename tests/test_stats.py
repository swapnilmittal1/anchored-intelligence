import math

import numpy as np
import pytest

from anchor_study.stats import anchoring_index, anchoring_index_from_samples, bootstrap_ai_ci, bootstrap_mean_ci


def test_basic_index():
    assert anchoring_index(40, 140, 0, 200) == pytest.approx(0.5)


def test_negative_and_above_one_are_preserved():
    assert anchoring_index(100, 50, 0, 100) == pytest.approx(-0.5)
    assert anchoring_index(0, 300, 0, 100) == pytest.approx(3.0)


def test_zero_anchor_difference_is_nan():
    assert math.isnan(anchoring_index(1, 2, 50, 50))


def test_missing_inputs_are_nan():
    assert math.isnan(anchoring_index(float("nan"), 2, 0, 10))
    assert math.isnan(anchoring_index(None, 2, 0, 10))


def test_from_samples_uses_medians_and_ignores_nan():
    ai = anchoring_index_from_samples([1, 2, 3, np.nan, 1000], [10, 11, 12], 0, 20)
    # median low = 2.5 (1, 2, 3, 1000), median high = 11
    assert ai == pytest.approx((11 - 2.5) / 20)


def test_from_samples_empty_condition_is_nan():
    assert math.isnan(anchoring_index_from_samples([], [1, 2], 0, 10))


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    low = rng.normal(40, 5, 50)
    high = rng.normal(140, 5, 50)
    lo, hi = bootstrap_ai_ci(low, high, 0, 200, n_boot=500, rng=np.random.default_rng(1))
    point = anchoring_index_from_samples(low, high, 0, 200)
    assert lo <= point <= hi


def test_task_level_bootstrap_equal_weights():
    point, lo, hi = bootstrap_mean_ci([0.1, 0.5, 0.9], n_boot=500, rng=np.random.default_rng(0))
    assert point == pytest.approx(0.5)
    assert lo <= point <= hi
    assert math.isnan(bootstrap_mean_ci([0.3])[1])
