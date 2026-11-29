"""
Fixed-Slack CLF-CBF-QP Controller
===================================

Standard QP formulation with a CONSTANT slack penalty — the most basic
feasibility-enhanced variant. No conflict awareness, no bounded relaxation.

Formulation
-----------
    min  ||u||² + p_fixed · s²
    s.t. CLF:  L_g V^T u ≤ -γV - L_f V + s
         CBF:  L_g ψ₁^T u ≥ -L_f ψ₁ - α₂ ψ₁
         s ≥ 0, |u| ≤ u_max

This is the baseline against which we demonstrate that fixed-penalty
approaches lack the conflict-aware coordination capability of our method.

Key limitations vs. our method:
    - No conflict-awareness: same penalty regardless of geometric opposition
    - No bounded relaxation: strict CBF can cause infeasibility
    - No theoretical violation bound
    - Penalty p_fixed is a heuristic tuning parameter
"""

import numpy as np
import cvxpy as cp
from controllers.base_controller import BaseController
from barriers.clf import DoubleIntegratorCLF
from barriers.cbf import HigherOrderCBF


class FixedSlackQP(BaseController):
    """
    Standard CLF-CBF-QP with fixed slack penalty.

    Parameters
    ----------
    goal : np.ndarray, shape (3,)
    p_slack : float — Fixed CLF slack penalty (heuristic tuning).
    alpha1, alpha2 : float — HOCBF gains.
    gamma : float — CLF convergence rate.
    alpha_v : float — CLF velocity penalty.
    u_max : float — Max acceleration.
    safe_margin : float — Obstacle safety margin.
    """

    def __init__(self, goal, p_slack=100.0, alpha1=2.0, alpha2=2.0,
                 gamma=2.0, alpha_v=1.0, u_max=8.0, safe_margin=0.5):
        super().__init__(goal)
        self.p_slack = p_slack
        self.u_max = u_max
        self.clf = DoubleIntegratorCLF(goal, alpha_v=alpha_v, gamma=gamma)
        self.cbf = HigherOrderCBF(alpha1=alpha1, alpha2=alpha2, safe_margin=safe_margin)

    def compute_control(self, x, obstacles):
        A_clf, b_clf, V = self.clf.constraint_coeffs(x)
        per_obs = self.cbf.compute_all_obstacles(x, obstacles)

        u = cp.Variable(3)
        s = cp.Variable(1, nonneg=True)

        constraints = []
        constraints.append(A_clf @ u <= b_clf + s)

        for A_cbf, b_cbf, h, psi1, grad_h, pos, radius in per_obs:
            constraints.append(A_cbf @ u >= b_cbf)  # STRICT — no relaxation

        constraints.append(u <= self.u_max)
        constraints.append(u >= -self.u_max)

        objective = cp.Minimize(cp.sum_squares(u) + self.p_slack * cp.square(s))

        prob = cp.Problem(objective, constraints)
        try:
            prob.solve(solver=cp.OSQP)
        except Exception:
            return np.zeros(3), {"status": "error"}

        if u.value is None:
            return np.zeros(3), {"status": "infeasible"}

        u_opt = np.asarray(u.value).flatten()
        s_val = float(s.value)
        h_min = min(h for _, _, h, _, _, _, _ in per_obs) if per_obs else 0.0

        metrics = {
            "slack_value": s_val,
            "barrier_value_min": h_min,
            "clf_value": V,
            "control_norm": np.linalg.norm(u_opt),
        }
        return u_opt, metrics
