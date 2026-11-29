"""
Baseline HOCBF-CLF-QP Controller — 3D Double-Integrator UAV
=============================================================

Standard Higher-Order CBF formulation WITHOUT bounded relaxation.
Safety is enforced via strict HOCBF constraints.

When CLF and CBF objectives conflict geometrically in R³, this controller:
(a) Finds a compromise u via CLF slack (if QP feasible), or
(b) Returns nominal deceleration control (if QP infeasible).

Used as the primary baseline for comparison against the bounded relaxed
safety framework (AdaptiveQP3D).
"""

import numpy as np
import cvxpy as cp

from barriers.clf import DoubleIntegratorCLF
from barriers.cbf import HigherOrderCBF


class BaselineQP3D:
    """
    Standard HOCBF-CLF-QP for 3D UAV trajectory control.

    Parameters
    ----------
    goal : np.ndarray, shape (3,)
        Target position.

    alpha1, alpha2 : float
        HOCBF gains for ψ₁ = ḣ + α₁·h and ψ̇₁ + α₂·ψ₁ ≥ 0.

    gamma : float
        CLF convergence rate.

    alpha_v : float
        CLF velocity penalty.

    u_max : float
        Maximum commanded acceleration per axis [m/s²].

    safe_margin : float
        Safety margin added to obstacle radius.

    p_slack : float
        Fixed penalty weight for CLF slack variable.

    k_p : float
        Position gain for nominal PD controller u_nom = k_p*(pg-p) - k_d*v.

    k_d : float
        Velocity damping gain for nominal PD controller.
    """

    def __init__(
        self,
        goal,
        alpha1=2.0,
        alpha2=2.0,
        gamma=2.0,
        alpha_v=1.0,
        u_max=8.0,
        safe_margin=0.5,
        p_slack=100.0,
        k_p=0.5,
        k_d=1.0,
    ):
        self.goal = np.asarray(goal, dtype=float)
        self.u_max = u_max
        self.p_slack = p_slack
        self.k_p = k_p
        self.k_d = k_d

        self.clf = DoubleIntegratorCLF(goal, alpha_v=alpha_v, gamma=gamma)
        self.cbf = HigherOrderCBF(alpha1=alpha1, alpha2=alpha2, safe_margin=safe_margin)

        # Theory log
        self.theory_log = {
            "barrier_value_min": [],
            "control_norm": [],
            "clf_value": [],
            "velocity_norm": [],
        }

    def solve(self, x, obstacles):
        """
        Solve the standard HOCBF-QP safety filter.

        Decision variables:
            u ∈ R³ : acceleration command

        Objective:
            min ||u - u_nom||²   (track PD controller when safe)

        Constraints:
            CBF:   L_g ψ₁^T u ≥ -L_f ψ₁ - α₂ ψ₁     [strict, no relaxation]
            Control: |u_i| ≤ u_max
        """
        p, v = x[:3], x[3:6]

        # ---- HOCBF constraints ----
        per_obs = self.cbf.compute_all_obstacles(x, obstacles)

        # ---- QP variables ----
        u = cp.Variable(3)

        constraints = []

        # HOCBF: L_g ψ₁^T u ≥ -L_f ψ₁ - α₂ ψ₁
        for A_cbf, b_cbf, h, psi1, grad_h, pos, radius in per_obs:
            constraints.append(A_cbf @ u >= b_cbf)

        # Control bounds (per-axis acceleration limit)
        constraints.append(u <= self.u_max)
        constraints.append(u >= -self.u_max)

        # Nominal PD controller toward goal
        u_nom = self.k_p * (self.goal - p) - self.k_d * v

        # Objective: track nominal PD control
        objective = cp.Minimize(cp.sum_squares(u - u_nom))

        prob = cp.Problem(objective, constraints)

        try:
            prob.solve(solver=cp.OSQP)
        except Exception:
            return self._fallback_control(x), {}

        if u.value is None:
            return self._fallback_control(x), {}

        u_opt = np.asarray(u.value).flatten()

        # Log
        h_min = min(h for _, _, h, _, _, _, _ in per_obs) if per_obs else 0.0
        V, _, _, _ = self.clf.compute(x)
        metrics = {
            "barrier_value_min": h_min,
            "control_norm": np.linalg.norm(u_opt),
            "clf_value": V,
            "velocity_norm": np.linalg.norm(v),
        }
        for key, val in metrics.items():
            self.theory_log[key].append(val)

        return u_opt, metrics

    def _fallback_control(self, x):
        """Fallback: decelerate (zero acceleration) if QP fails."""
        return np.zeros(3)

    def reset_log(self):
        for key in self.theory_log:
            self.theory_log[key] = []
