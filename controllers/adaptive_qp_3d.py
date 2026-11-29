"""
Conflict-Aware Bounded Relaxed Safety Controller — 3D UAV
===========================================================

Full implementation of the *Theoretically Bounded Relaxed Safety Framework*
for 3D double-integrator UAV dynamics.

Architecture
------------
    CLF (stability)                HOCBF (safety)
    L_g V^T u ≤ -γV-L_f V + s      L_g ψ₁^T u ≥ -L_f ψ₁-α₂ψ₁-δ(x)
           |                              |
      slack s ∈ R₊                   relaxation δ(x) = δ_max·tanh(k·c)
      (QP variable)                   (pre-computed, bounded)
           |                              |
      penalty λ(c)·s²                     |
           |______________________________|
                      |
          Conflict metric c(x) = 1 - cos(φ)
          φ = angle(L_g V, ∇h) in R³

Key Theoretical Properties
--------------------------
Theorem 1 (Relaxed Forward Invariance):
    h(t) ≥ -δ_max/(α₁·α₂)  for all t ≥ 0

Theorem 2 (Physical Safety):
    If δ_max/(α₁·α₂) < d_safe - d_collision → no collision occurs

The CBF relaxation δ(x) is:
    - BOUNDED:    0 ≤ δ(x) < δ_max (enforced by tanh saturation)
    - CONFLICT-AWARE: δ ≈ 0 when aligned, δ → δ_max when opposed
    - SMOOTH:      tanh is C^∞ → well-posed differential inequality
"""

import numpy as np
import cvxpy as cp

from barriers.clf import DoubleIntegratorCLF
from barriers.cbf import HigherOrderCBF
from barriers.conflict import compute_conflict_3d, compute_max_conflict_3d
from controllers.bounded_relaxation import (
    compute_bounded_relaxation,
    compute_adaptive_penalty,
    compute_relaxed_safety_bound,
    verify_relaxed_safety,
)


class AdaptiveQP3D:
    """
    Conflict-Aware Bounded Relaxed Safety-Critical QP for 3D UAV.

    Parameters
    ----------
    goal : np.ndarray, shape (3,)
        Target position.

    delta_max : float
        Maximum CBF relaxation. Design constraint:
        δ_max < α₁·α₂·(d_safe - d_collision) for physical safety.

    k_conflict : float
        Conflict sensitivity for bounded relaxation tanh(k·c).

    p_base : float
        Base CLF slack penalty (when c = 0).

    beta : float
        Conflict sensitivity of adaptive penalty λ = p_base/(1+β·c).

    alpha1, alpha2 : float
        HOCBF gains.

    gamma : float
        CLF convergence rate.

    alpha_v : float
        CLF velocity penalty.

    u_max : float
        Maximum acceleration per axis [m/s²].

    safe_margin : float
        Safety margin added to obstacle radius.

    d_safe : float
        Nominal physical safety margin [m].

    d_collision : float
        Physical collision boundary [m] (typically 0.0).

    smoothness_weight : float
        Penalty on control rate ||u - u_prev||² for smooth maneuvers.

    k_p : float
        Position gain for nominal PD controller u_nom = k_p*(pg-p) - k_d*v.

    k_d : float
        Velocity damping gain for nominal PD controller.

    k_circ : float
        Circulation gain for sliding around obstacles when in high conflict.
    """

    def __init__(
        self,
        goal,
        delta_max=0.5,
        k_conflict=2.0,
        p_base=10.0,
        beta=2.0,
        alpha1=2.0,
        alpha2=2.0,
        gamma=2.0,
        alpha_v=1.0,
        u_max=8.0,
        safe_margin=0.5,
        d_safe=0.5,
        d_collision=0.0,
        smoothness_weight=0.5,
        k_p=0.5,
        k_d=1.0,
        k_circ=2.0,
        enable_conflict_aware=True,
        enable_relaxation=True,
        enable_circulation=True,
        enable_smoothness=True,
        relaxation_scale=1.0,
        strict_safety_check=True,
    ):
        self.goal = np.asarray(goal, dtype=float)
        self.delta_max = delta_max
        self.k_conflict = k_conflict
        self.p_base = p_base
        self.beta = beta
        self.u_max = u_max
        self.smoothness_weight = smoothness_weight
        self.d_safe = d_safe
        self.d_collision = d_collision
        self.k_p = k_p
        self.k_d = k_d
        self.k_circ = k_circ

        # Ablation flags
        self.enable_conflict_aware = enable_conflict_aware
        self.enable_relaxation = enable_relaxation
        self.enable_circulation = enable_circulation
        self.enable_smoothness = enable_smoothness
        self.relaxation_scale = relaxation_scale

        # Barrier modules
        self.clf = DoubleIntegratorCLF(goal, alpha_v=alpha_v, gamma=gamma)
        self.cbf = HigherOrderCBF(alpha1=alpha1, alpha2=alpha2, safe_margin=safe_margin)

        # Physical safety verification (Theorem 2)
        # For HOCBF: epsilon = delta_max / (alpha1 * alpha2)
        k_h_effective = alpha1 * alpha2
        if strict_safety_check:
            self._safe, self._epsilon, self._remaining_margin = verify_relaxed_safety(
                delta_max=delta_max, k_h=k_h_effective,
                d_safe=d_safe, d_collision=d_collision,
            )
        else:
            # Bypass validation for sensitivity sweeps (Theorem 2 verification)
            epsilon = delta_max / max(k_h_effective, 1e-6)
            available = d_safe - d_collision
            self._epsilon = epsilon
            self._safe = epsilon < available
            self._remaining_margin = available - epsilon

        # Previous control for smoothness penalty
        self.u_prev = np.zeros(3)

        # Failure tracking
        self.failure_count = 0
        self.failure_causes = []
        self.fallback_activations = 0
        self.total_solves = 0

        # Theory log
        self.theory_log = {
            "conflict_level": [],
            "delta": [],
            "barrier_value_min": [],
            "relaxed_safety_bound": [],
            "control_norm": [],
            "clf_value": [],
            "cbf_relaxation_total": [],
            "h_value_min": [],
            "velocity_norm": [],
        }

    def solve(self, x, obstacles):
        """
        Solve the conflict-aware bounded relaxed safety QP.

        Decision variables:
            u ∈ R³ : acceleration command

        QP formulation (safety-filter architecture):
            min  ||u - u_nom||² + w_smooth·||u - u_prev||²
            s.t.
                HOCBF:  L_g ψ₁^T u ≥ -L_f ψ₁ - α₂ ψ₁ - δ(x)
                Control: |u_i| ≤ u_max

        where:
            u_nom = k_p*(goal-p) - k_d*v     PD controller (goal attraction)
            δ(x) = δ_max·tanh(k·c)           bounded CBF relaxation
            c(x) = 1 - cos∠(L_g V, ∇h)       geometric conflict

        The PD controller in the objective provides convergence, while the
        HOCBF constraints act as a safety filter. In conflict (c ≈ 2),
        δ → δ_max, allowing bounded CBF relaxation.
        """
        p, v = x[:3], x[3:6]

        # ---- Step 1: CLF for conflict metric ----
        V, _, Lg_V, _ = self.clf.compute(x)

        # ---- Step 2: HOCBF ----
        per_obs = self.cbf.compute_all_obstacles(x, obstacles)

        # ---- Step 3: Nominal control (needed BEFORE conflict computation) ----
        u_nom_raw = self.k_p * (self.goal - p) - self.k_d * v

        # ---- Step 4: QP-Feasibility Conflict Metric ----
        # Pass u_nom so conflict can measure QP constraint violations directly.
        # This replaces the purely geometric metric with an optimization-relevant one.
        max_c, conflict_details, conflict_components, qp_diagnostics = \
            compute_max_conflict_3d(Lg_V, per_obs, u_nom=u_nom_raw, u_max=self.u_max)

        # ---- Step 5: Bounded CBF relaxation ----
        if self.enable_relaxation:
            if self.enable_conflict_aware:
                # Conflict-aware modulation: delta varies with QP-feasibility conflict
                delta = compute_bounded_relaxation(max_c, self.delta_max, self.k_conflict)
            else:
                # No conflict awareness: constant maximum relaxation
                delta = self.delta_max
            delta *= self.relaxation_scale
        else:
            delta = 0.0  # hard CBF, no relaxation

        # ---- Step 6: Build QP (safety filter) ----
        u = cp.Variable(3)

        constraints = []

        # Relaxed HOCBF constraints (safety, with bounded relaxation)
        for A_cbf, b_cbf, h, psi1, grad_h, pos, radius in per_obs:
            constraints.append(A_cbf @ u >= b_cbf - delta)

        # Control bounds (per-axis, reflecting real actuator saturation)
        constraints.append(u <= self.u_max)
        constraints.append(u >= -self.u_max)

        # ---- Step 7: Circulation for obstacle avoidance ----
        # When in high conflict (near CBF boundary), add a tangential component
        # to help the drone slide around obstacles instead of getting stuck.
        u_nom = u_nom_raw.copy()

        if self.enable_circulation and max_c > 1.0 and per_obs:
            closest_obs = min(per_obs, key=lambda o: o[2])  # min h
            grad_h = closest_obs[4]
            circ_dir = np.array([-grad_h[1], grad_h[0], 0.0])
            circ_norm = np.linalg.norm(circ_dir)
            if circ_norm > 1e-6:
                circ_dir /= circ_norm
                goal_dir = self.goal - p
                if np.dot(circ_dir, goal_dir) < 0:
                    circ_dir *= -1
                u_nom = u_nom + self.k_circ * circ_dir

        # ---- Step 7: Objective ----
        smoothness_term = 0.0
        if self.enable_smoothness:
            smoothness_term = self.smoothness_weight * cp.sum_squares(u - self.u_prev)
        objective = cp.Minimize(
            cp.sum_squares(u - u_nom) + smoothness_term
        )

        prob = cp.Problem(objective, constraints)

        # ---- Step 8: Solve (with safe failure handling) ----
        self.total_solves += 1
        qp_failed = False
        failure_cause = None

        try:
            prob.solve(solver=cp.OSQP)
        except Exception as e:
            self.failure_count += 1
            self.fallback_activations += 1
            failure_cause = f"solver_exception: {str(e)[:80]}"
            self.failure_causes.append(failure_cause)
            qp_failed = True

        if not qp_failed and u.value is None:
            self.failure_count += 1
            self.fallback_activations += 1
            failure_cause = "infeasible"
            self.failure_causes.append(failure_cause)
            qp_failed = True

        if qp_failed:
            return self._safe_fallback(x, failure_cause)

        u_opt = np.asarray(u.value).flatten()
        self.u_prev = u_opt

        # ---- Step 9: Theory metrics ----
        h_min = min(h for _, _, h, _, _, _, _ in per_obs) if per_obs else 0.0
        h_values = [float(h) for _, _, h, _, _, _, _ in per_obs]
        psi1_values = [float(psi1) for _, _, _, psi1, _, _, _ in per_obs]

        # QP diagnostics: measure actual constraint utilization
        qp_active_count = 0
        qp_total_slack = 0.0
        for A_cbf, b_cbf, h, psi1, grad_h, pos, radius in per_obs:
            actual_margin = float(np.dot(A_cbf, u_opt) - (b_cbf - delta))
            if actual_margin < 0.01:  # Nearly binding
                qp_active_count += 1
            qp_total_slack += max(0.0, actual_margin)

        metrics = {
            "conflict_level": max_c,
            "delta": delta,
            "barrier_value_min": h_min,
            "h_values": h_values,
            "psi1_values": psi1_values,
            "relaxed_safety_bound": self._epsilon,
            "control_norm": np.linalg.norm(u_opt),
            "clf_value": V,
            "cbf_relaxation_total": delta,
            "h_value_min": h_min,
            "velocity_norm": np.linalg.norm(v),
            # Constraint-violation conflict components
            "conflict_violation": conflict_components.get("c_violation", max_c) if conflict_components else max_c,
            "conflict_margin": conflict_components.get("c_margin", 0.0) if conflict_components else 0.0,
            "n_violated_constraints": conflict_components.get("n_violated_constraints", 0) if conflict_components else 0,
            # QP diagnostics
            "qp_active_constraints": qp_active_count,
            "qp_total_slack": qp_total_slack,
            "qp_near_infeasible": 1.0 if qp_diagnostics and qp_diagnostics.get("n_violated", 0) > 0 else 0.0,
            # Constraint violation magnitude (for bounded relaxation tracking)
            "constraint_violation_magnitude": conflict_components.get("c_violation", 0.0) if conflict_components else 0.0,
        }
        for key, val in metrics.items():
            if key not in self.theory_log:
                self.theory_log[key] = []
            self.theory_log[key].append(val)

        return u_opt, metrics

    def _safe_fallback(self, x, cause):
        """
        Safe fallback: zero acceleration with explicit failure logging.

        Unlike returning u_nom (which may point toward obstacles), zero
        acceleration maintains current velocity — a minimally invasive
        safe action that does NOT actively drive toward danger.

        Returns
        -------
        u_fallback : np.ndarray
            Zero acceleration vector.
        metrics : dict
            Metrics with failure information.
        """
        default_metrics = {
            "conflict_level": 0.0, "delta": 0.0, "barrier_value_min": 0.0,
            "h_values": [], "psi1_values": [],
            "relaxed_safety_bound": self._epsilon, "control_norm": 0.0,
            "clf_value": 0.0, "cbf_relaxation_total": 0.0, "h_value_min": 0.0,
            "velocity_norm": 0.0,
            "conflict_violation": 0.0, "conflict_margin": 0.0,
            "n_violated_constraints": 0,
            "qp_active_constraints": 0, "qp_total_slack": 0.0,
            "qp_near_infeasible": 0.0, "constraint_violation_magnitude": 0.0,
        }
        metrics = default_metrics.copy()
        metrics["qp_failed"] = 1.0
        metrics["failure_cause"] = cause
        return np.zeros(3), metrics

    def reset_log(self):
        for key in list(self.theory_log.keys()):
            self.theory_log[key] = []

    @property
    def relaxed_safety_bound(self):
        return self._epsilon

    @property
    def remaining_margin(self):
        return self._remaining_margin

    @property
    def is_physically_safe(self):
        return self._safe
