"""
Constraint-Violation Conflict Metric — Direct QP-Difficulty Measure
=====================================================================

Replaces all heuristic/geometric conflict metrics with a direct measure:
    c(x) = max_i max(0, b_i(x) - A_i(x)^T · u_nom)

This is the amount by which the nominal (CLF-based) controller violates
the CBF safety constraint for obstacle i. It directly measures:
    "How much QP correction is needed to restore safety?"

Theoretical Foundation
----------------------
For a CBF constraint A_i @ u >= b_i (where A_i = L_g h_i, b_i = -L_f h_i - alpha·h_i),
the nominal control u_nom = k_p·(goal - p) - k_d·v violates the constraint by:
    v_i = max(0, b_i - A_i^T · u_nom)

This is:
    - OPTIMIZATION-RELEVANT: Directly measures QP constraint tension
    - PHYSICALLY MEANINGFUL: Units of barrier derivative (m²/s for position CBF)
    - GRADED: Continuous measure from 0 (feasible) to large (highly infeasible)
    - DIRECTIONAL: Captures both magnitude AND direction of violation

Sigmoid-Like Relaxation Mapping
-------------------------------
Instead of tanh (which saturates too quickly), we use:
    delta(x) = delta_max * c(x) / (c(x) + lambda)

This Michaelis-Menten / Hill-type mapping provides:
    - delta ≈ delta_max * c/lambda when c << lambda (linear regime, fine gradation)
    - delta ≈ delta_max/2 when c = lambda (half-saturation)
    - delta → delta_max as c → infinity (asymptotic bound, never fully saturates)
    - C^∞ smooth, monotonic, with tunable half-saturation lambda

Key property: tanh(k*c) reaches 0.96 at k*c=2, whereas c/(c+lambda) reaches
0.67 at c=lambda*2 — much better gradation in the moderate-to-high conflict regime.

This is ESSENTIAL for the conflict-aware module to show significant difference
from NoConflictAware (which uses constant delta_max).
"""

import numpy as np


def compute_constraint_violation(u_nom, per_obstacle_results):
    """
    Compute the DIRECT constraint violation by the nominal controller.

    For each obstacle i with CBF constraint A_i @ u >= b_i:
        v_i = max(0, b_i - A_i^T @ u_nom)

    This is the magnitude of CBF violation by u_nom — the exact amount
    the QP must correct to restore safety.

    Parameters
    ----------
    u_nom : np.ndarray, shape (3,)
        Nominal (CLF-based) control input.
    per_obstacle_results : list of tuples
        (A_cbf, b_cbf, h, psi1, grad_h, obs_pos, obs_radius).

    Returns
    -------
    c_raw : float
        Maximum raw violation magnitude across all obstacles.
    c_normalized : float
        Normalized conflict metric c(x) in approximately [0, 2].
        Normalized by u_max * ||A|| for scale invariance.
    violation_details : list of dict
        Per-obstacle violation details.
    """
    if not per_obstacle_results:
        return 0.0, 0.0, []

    violations = []
    details = []
    u_max_ref = 8.0  # Reference control authority

    for A_cbf, b_cbf, h, psi1, grad_h, pos, radius in per_obstacle_results:
        A_dot_u = float(np.dot(A_cbf, u_nom))
        v_raw = max(0.0, b_cbf - A_dot_u)  # Positive = violation

        # Normalize by ||A|| * u_max for approximate [0, 1] scaling
        norm_A = float(np.linalg.norm(A_cbf))
        if norm_A > 1e-6:
            v_norm = v_raw / (norm_A * u_max_ref)
        else:
            v_norm = 0.0

        violations.append(v_norm)
        details.append({
            "v_raw": v_raw,
            "v_norm": v_norm,
            "h": float(h),
            "A_norm": norm_A,
            "b_cbf": float(b_cbf),
            "A_dot_u_nom": A_dot_u,
        })

    # Maximum violation across all obstacles
    c_viol_max = float(max(violations)) if violations else 0.0

    # Scale to [0, 2] range for compatibility with relaxation parameterization
    # The sigmoid normalization provides better gradation than linear scaling
    # Map: [0, 0.25] -> [0, 1] with sigmoid emphasis on moderate values
    c_normalized = float(2.0 * c_viol_max / (c_viol_max + 0.5))

    return c_viol_max, c_normalized, details


def compute_conflict_metric(Lg_V, per_obstacle_results, u_nom, u_max=8.0):
    """
    Compute the constraint-violation conflict metric.

    c(x) = max_i max(0, b_i - A_i^T · u_nom) / (||A_i|| · u_max) * scaling

    This directly measures "QP difficulty" as the amount by which the
    nominal controller must be corrected to satisfy safety constraints.

    The CLF gradient Lg_V is accepted for backward compatibility but
    is NOT used in the new metric (which is purely constraint-violation based).

    Parameters
    ----------
    Lg_V : np.ndarray, shape (3,)
        CLF control gradient (unused in new metric, kept for API compat).
    per_obstacle_results : list of tuples
        (A_cbf, b_cbf, h, psi1, grad_h, obs_pos, obs_radius).
    u_nom : np.ndarray, shape (3,)
        Nominal (CLF-based) control input.
    u_max : float
        Maximum control per axis.

    Returns
    -------
    conflict : float
        Normalized conflict metric c(x) in approximately [0, 2].
    components : dict
        Component values for diagnostics.
    diagnostics : dict
        Detailed diagnostic information.
    """
    if not per_obstacle_results:
        return 0.0, {"c_violation": 0.0, "c_margin": 0.0}, {}

    # Primary: direct constraint violation by u_nom
    c_viol_max, c_normalized, viol_details = compute_constraint_violation(
        u_nom, per_obstacle_results)

    # Secondary: feasibility margin (how close to infeasibility)
    margins = []
    for A_cbf, b_cbf, h, psi1, grad_h, pos, radius in per_obstacle_results:
        margin = float(np.dot(A_cbf, u_nom) - b_cbf)
        margins.append(margin)

    worst_margin = float(min(margins)) if margins else 0.0
    n_violated = sum(1 for m in margins if m < 0)

    # Feasibility pressure: 0 = large margin, 1 = at/near infeasibility
    A_ref = 2.0 * 3.0  # typical ||A|| at 3m distance
    scale = A_ref * u_max
    c_margin = float(1.0 / (1.0 + np.exp(worst_margin / (scale + 1e-6))))

    # Composite: 80% direct violation + 20% feasibility margin
    conflict = 0.80 * c_normalized + 0.20 * c_margin * 2.0

    components = {
        "c_violation": c_normalized,
        "c_margin": c_margin,
        "n_violated_constraints": n_violated,
    }

    diagnostics = {
        "violation_details": viol_details,
        "worst_margin": worst_margin,
        "n_violated": n_violated,
        "n_total": len(per_obstacle_results),
    }

    return conflict, components, diagnostics


# ==============================================================================
# Legacy API Compatibility
# ==============================================================================

def compute_geometric_conflict(Lg_V, grad_h):
    """Legacy geometric conflict (preserved for reference only)."""
    dot = np.dot(Lg_V, grad_h)
    norm_LgV = np.linalg.norm(Lg_V)
    norm_gh = np.linalg.norm(grad_h)
    eps = 1e-8
    cos_phi = dot / (norm_LgV * norm_gh + eps)
    cos_phi = np.clip(cos_phi, -1.0, 1.0)
    return 1.0 - cos_phi


def compute_conflict_3d(Lg_V, grad_h):
    """Legacy API: geometric conflict only."""
    return compute_geometric_conflict(Lg_V, grad_h)


def compute_max_conflict_3d(Lg_V, per_obstacle_results, u_nom=None, u_max=8.0):
    """
    Compute maximum conflict across all obstacles.

    Uses the new constraint-violation metric when u_nom is provided.
    Falls back to legacy geometric metric otherwise.

    Parameters
    ----------
    Lg_V : np.ndarray, shape (3,)
        CLF control gradient (for backward compat).
    per_obstacle_results : list of tuples
        (A_cbf, b_cbf, h, psi1, grad_h, obs_pos, obs_radius).
    u_nom : np.ndarray or None
        Nominal control (triggers new metric when provided).
    u_max : float
        Maximum control magnitude.

    Returns
    -------
    max_conflict : float
        Conflict metric value.
    conflict_details : list of tuples
        Per-obstacle (c, h, pos) details.
    conflict_components : dict
        Component breakdown.
    qp_diagnostics : dict
        Detailed diagnostics.
    """
    if u_nom is not None:
        conflict, components, diagnostics = compute_conflict_metric(
            Lg_V, per_obstacle_results, u_nom, u_max
        )
        details = []
        for A_cbf, b_cbf, h, psi1, grad_h, pos, radius in per_obstacle_results:
            details.append((components.get("c_violation", 0.0), float(h), pos))
        return conflict, details, components, diagnostics
    else:
        # Legacy geometric-only metric
        max_c = 0.0
        details = []
        for A_cbf, b_cbf, h, psi1, grad_h, pos, radius in per_obstacle_results:
            c_i = compute_geometric_conflict(Lg_V, grad_h)
            details.append((c_i, float(h), pos))
            if c_i > max_c:
                max_c = c_i
        return max_c, details, None, None
