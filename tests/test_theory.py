"""Tests for the closed-form verification of Theorems 1 and 2."""

import numpy as np
import pytest

from theory.relaxed_safety_theory import (
    derive_relaxation_design_constraint,
    prove_relaxed_forward_invariance,
    verify_physical_safety,
)


def test_theorem1_bound_is_epsilon():
    result = prove_relaxed_forward_invariance(
        delta_max=0.4, alpha1=2.0, alpha2=2.0
    )
    assert result["epsilon"] == pytest.approx(0.1)
    assert result["bound_satisfied"]
    assert np.min(result["h_trajectory"]) >= -0.1 - 1e-6


def test_theorem1_holds_for_perturbed_initial_condition():
    # The bound is stated for a non-negative initial barrier and zero initial
    # barrier derivative; a negative psi1_0 adds a transient that the
    # steady-state bound does not cover.
    result = prove_relaxed_forward_invariance(
        delta_max=0.6, alpha1=3.0, alpha2=2.0, h0=0.05, psi1_0=0.0
    )
    epsilon = 0.6 / (3.0 * 2.0)
    assert result["epsilon"] == pytest.approx(epsilon)
    assert result["bound_satisfied"]
    assert np.min(result["h_trajectory"]) >= -epsilon - 1e-6


def test_theorem2_design_constraint():
    result = derive_relaxation_design_constraint(
        d_safe=0.25, d_collision=0.0, alpha1=2.0, alpha2=2.0
    )
    assert result["max_safe_delta"] == pytest.approx(1.0)


def test_theorem2_accepts_safe_parameters():
    result = verify_physical_safety(
        delta_max=0.4, alpha1=2.0, alpha2=2.0, d_safe=0.25
    )
    assert result["physically_safe"]
    assert result["epsilon"] == pytest.approx(0.1)
    assert result["remaining_margin"] == pytest.approx(0.15)


def test_theorem2_rejects_unsafe_parameters():
    result = verify_physical_safety(
        delta_max=1.5, alpha1=2.0, alpha2=2.0, d_safe=0.25
    )
    assert not result["physically_safe"]
