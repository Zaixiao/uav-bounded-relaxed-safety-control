"""Tests for the bounded relaxation law and its closed-form bounds."""

import numpy as np
import pytest

from controllers.bounded_relaxation import (
    compute_adaptive_penalty,
    compute_bounded_relaxation,
    compute_relaxed_safety_bound,
)


def test_zero_conflict_gives_zero_relaxation():
    assert compute_bounded_relaxation(0.0, delta_max=0.4) == pytest.approx(0.0)


def test_relaxation_is_bounded_and_nonnegative():
    delta_max = 0.4
    for conflict in np.linspace(0.0, 20.0, 200):
        delta = compute_bounded_relaxation(conflict, delta_max=delta_max)
        assert 0.0 <= delta < delta_max


def test_relaxation_is_monotone_in_conflict():
    values = [
        compute_bounded_relaxation(c, delta_max=0.4)
        for c in np.linspace(0.0, 5.0, 50)
    ]
    assert all(b >= a - 1e-12 for a, b in zip(values, values[1:]))


def test_relaxation_saturates_near_but_below_delta_max():
    delta = compute_bounded_relaxation(1e6, delta_max=0.4)
    assert delta == pytest.approx(0.4, abs=1e-3)
    assert delta < 0.4


def test_adaptive_penalty_decreases_with_conflict():
    lam_low = compute_adaptive_penalty(0.0, p_base=10.0, beta=2.0)
    lam_high = compute_adaptive_penalty(1.0, p_base=10.0, beta=2.0)
    assert lam_low == pytest.approx(10.0)
    assert lam_high < lam_low


def test_relaxed_safety_bound_matches_theorem():
    # epsilon = delta_max / (alpha1 * alpha2)
    assert compute_relaxed_safety_bound(0.4, 4.0) == pytest.approx(0.1)
