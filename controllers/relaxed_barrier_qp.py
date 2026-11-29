"""
Relaxed Barrier QP — Fixed Relaxation
=======================================

CBF-QP with a CONSTANT relaxation term δ_fixed in the CBF constraint.
No conflict-awareness, no bounded relaxation law — just a fixed offset.

Formulation
-----------
    CBF: L_g ψ₁^T u ≥ -L_f ψ₁ - α₂ ψ₁ - δ_fixed

where δ_fixed is a user-chosen constant.

Key limitations vs. our method:
    - δ_fixed is HEURISTIC (trial-and-error tuning)
    - No state-dependence: same relaxation everywhere, even when unnecessary
    - Over-relaxation in low-conflict regions → unnecessary safety margin loss
    - Under-relaxation in high-conflict regions → may still be infeasible
    - No theoretical bounded violation proof (no tanh saturation proof)

This baseline demonstrates WHY conflict-aware bounded relaxation is
necessary: fixed relaxation either relaxes too much (wasting safety)
or too little (failing feasibility).
"""

import numpy as np
import cvxpy as cp
from controllers.base_controller import BaseController
from barriers.clf import DoubleIntegratorCLF
from barriers.cbf import HigherOrderCBF


class RelaxedBarrierQP(BaseController):
    """
    CLF-CBF-QP with FIXED CBF relaxation.

    Parameters
    ----------
    goal : np.ndarray, shape (3,)
    delta_fixed : float — Fixed relaxation (heuristic, must be tuned per scenario).
    p_slack : float — CLF slack penalty.
    alpha1, alpha2 : float — HOCBF gains.
    gamma : float — CLF convergence rate.
    alpha_v : float — CLF velocity penalty.
    u_max : float — Max acceleration.
    safe_margin : float — Obstacle safety margin.
    """

    def __init__(self, goal, delta_fixed=0.2, p_slack=10.0,
                 alpha1=2.0, alpha2=2.0, gamma=2.0, alpha_v=1.0,
                 u_max=8.0, safe_margin=0.5):
        super().__init__(goal)
        self.delta_fixed = delta_fixed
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

        # Fixed relaxation — same δ everywhere, no conflict awareness
        for A_cbf, b_cbf, h, psi1, grad_h, pos, radius in per_obs:
            constraints.append(A_cbf @ u >= b_cbf - self.delta_fixed)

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
            "delta_fixed": self.delta_fixed,
        }
        return u_opt, metrics
