"""
Bounded Relaxation Module — Theoretically Justified Safety Relaxation
======================================================================

Core theoretical machinery of the *Bounded Relaxed Safety Framework*.

Key Theoretical Components
--------------------------
1. Sigmoid-Like Relaxation Law:
   delta(x) = delta_max * c(x) / (c(x) + lambda)
   -> Proposition: 0 <= delta(x) < delta_max for all x
   -> Better gradation than tanh in moderate-to-high conflict regime

2. Why Michaelis-Menten instead of tanh?
   - tanh(k*c) reaches 0.96 at k*c=2 -> saturates too quickly
   - c/(c+lambda) reaches 0.67 at c=2*lambda -> much better gradation
   - This is ESSENTIAL for conflict-aware module to differ from NoConflictAware
   - Parameter lambda controls half-saturation point (delta = delta_max/2 at c=lambda)

3. Relaxed Safety Bound:
   epsilon = delta_max / (alpha1 * alpha2)
   -> Theorem 1: h(t) >= -epsilon for all t >= 0 (via Comparison Lemma)

4. Physical Safety Verification:
   epsilon < d_safe - d_collision
   -> Theorem 2: No physical collision occurs
"""

import numpy as np


# ==============================================================================
# Sigmoid-Like Bounded Relaxation
# ==============================================================================

def compute_bounded_relaxation(conflict, delta_max=0.5, k_conflict=2.0):
    """
    Compute bounded CBF relaxation using sigmoid-like mapping.

    delta(x) = delta_max * c / (c + lambda)

    where lambda = 1/k_conflict controls the half-saturation point:
        - delta = delta_max / 2  when c = lambda
        - delta ~ delta_max * c/lambda  when c << lambda (linear)
        - delta -> delta_max  as c -> infinity (asymptotic)

    Properties (all satisfied):
        (R1) BOUNDED:      0 <= delta(x) < delta_max (strict)
        (R2) CONFLICT-AWARE: delta ~ 0 when c ~ 0, grows with c
        (R3) SMOOTH:       C^infinity, enabling Lyapunov analysis
        (R4) MONOTONIC:    delta increases with c

    Key advantage over tanh:
        tanh(2.0 * 1.5) = tanh(3.0) = 0.995 -> almost fully saturated
        c/(c+0.5) at c=1.5 = 1.5/2.0 = 0.75 -> still has room to grow
        This means Full vs NoConflictAware (constant delta_max) will show
        CLEAR, MEASURABLE differences in the moderate-high conflict regime.

    Parameters
    ----------
    conflict : float
        Conflict metric c(x) in approximately [0, 2].
    delta_max : float
        Maximum allowed CBF relaxation (design constraint from Theorem 2).
    k_conflict : float
        Conflict sensitivity. lambda = 1/k_conflict is the half-saturation
        conflict level where delta = delta_max / 2.

    Returns
    -------
    delta : float
        Bounded relaxation value in [0, delta_max).
    """
    lam = 1.0 / max(k_conflict, 0.01)  # half-saturation point
    delta = delta_max * conflict / (conflict + lam)
    return float(delta)


# ==============================================================================
# Adaptive Penalty for CLF Slack
# ==============================================================================

def compute_adaptive_penalty(conflict, p_base=10.0, beta=2.0):
    """
    Compute the conflict-adaptive penalty weight for CLF slack.

    lambda(c) = p_base / (1 + beta * c)

    When conflict is HIGH:
        lambda is SMALL -> CLF slack is cheap -> safety takes priority
    When conflict is LOW:
        lambda is LARGE -> CLF slack is expensive -> stability enforced

    Parameters
    ----------
    conflict : float
        Conflict metric c(x).
    p_base : float
        Base penalty (maximum, when c = 0).
    beta : float
        Conflict sensitivity.

    Returns
    -------
    lam : float
        Adaptive penalty weight.
    """
    lam = p_base / (1.0 + beta * conflict)
    return float(lam)


# ==============================================================================
# Relaxed Safety Bound and Physical Verification
# ==============================================================================

def compute_relaxed_safety_bound(delta_max, k_h):
    """
    Compute the theoretical relaxed safety bound.

    epsilon = delta_max / k_h

    This is the worst-case barrier violation predicted by Theorem 1:
        h(x(t)) >= -epsilon  for all t >= 0

    Derivation (Comparison Lemma, Khalil 2002):
        From the relaxed HOCBF constraint:
            L_f psi_1 + L_g psi_1^T u + alpha_2 psi_1 >= -delta(x)
        This implies:
            d/dt(psi_1) >= -alpha_2 psi_1 - delta_max

        Using the Comparison Lemma on this differential inequality:
            psi_1(t) >= e^{-alpha_2 t} psi_1(0) - delta_max/alpha_2 (1 - e^{-alpha_2 t})

        Recalling psi_1 = dh/dt + alpha_1 h and applying the Comparison Lemma again:
            h(t) >= e^{-alpha_1 t} h(0) - delta_max/(alpha_1 alpha_2) (1 - e^{-alpha_1 t})

        As t -> infinity:
            h(t) >= -delta_max / (alpha_1 alpha_2) = -epsilon

    Parameters
    ----------
    delta_max : float
        Maximum CBF relaxation.
    k_h : float
        Effective CBF gain (alpha_1 * alpha_2 for HOCBF).

    Returns
    -------
    epsilon : float
        Worst-case barrier violation bound.
    """
    epsilon = delta_max / max(k_h, 1e-6)
    return epsilon


def verify_relaxed_safety(delta_max, k_h, d_safe, d_collision=0.0):
    """
    Verify the physical safety guarantee condition (Theorem 2).

    Checks:
        epsilon = delta_max / k_h  <  d_safe - d_collision

    If this holds, then even in the WORST CASE:
        d(x(t)) >= d_safe - epsilon > d_collision  for all t >= 0

    The three safety layers:
        1. d_safe:          Nominal standoff (conservative)
        2. d_safe - epsilon: Worst-case relaxed boundary (provable)
        3. d_collision:     True collision (must never reach)

    Parameters
    ----------
    delta_max : float
        Maximum CBF relaxation.
    k_h : float
        Effective CBF gain.
    d_safe : float
        Nominal safety margin [m].
    d_collision : float
        Physical collision boundary [m] (typically 0.0).

    Returns
    -------
    safe : bool
        True if relaxed safety condition is satisfied.
    epsilon : float
        The relaxed safety bound.
    remaining_margin : float
        Worst-case remaining clearance.
    """
    epsilon = compute_relaxed_safety_bound(delta_max, k_h)
    available_margin = d_safe - d_collision
    remaining_margin = available_margin - epsilon

    if epsilon >= available_margin:
        raise ValueError(
            f"PHYSICAL SAFETY VIOLATED: "
            f"epsilon = delta_max/k_h = {delta_max:.4f}/{k_h:.4f} = {epsilon:.4f} "
            f">= d_safe - d_collision = {available_margin:.4f}\n"
            f"Either decrease delta_max, increase alpha1*alpha2, or increase d_safe."
        )

    return True, epsilon, remaining_margin
