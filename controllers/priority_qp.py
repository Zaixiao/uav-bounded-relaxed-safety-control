"""
Priority-Based QP — Hierarchical Safety-First Optimization
============================================================

Two-stage hierarchical QP:
    1. Safety QP: Minimize ||u||² subject to CBF constraints ONLY
    2. Performance QP: Minimize ||u - u_safe||² + p·s² subject to CLF + CBF

The safety-first paradigm ensures CBF satisfaction at the expense of
potentially ignoring the CLF objective entirely.

Formulation
-----------
    Stage 1 (Safety):
        u_safe = argmin ||u||²  s.t. CBF constraints, |u| ≤ u_max

    Stage 2 (Performance):
        u* = argmin ||u - u_safe||² + p·s²
              s.t. CLF constraint, CBF constraints, |u| ≤ u_max

Key limitations vs. our method:
    - RIGID priority: safety ALWAYS dominates, even when unnecessary
    - NO coordination: no smooth trade-off between safety and performance
    - Overly conservative in low-conflict scenarios
    - Still may be infeasible if CBF constraints conflict (no relaxation)
    - Two-stage solve doubles computation time

Our method improves on this by:
    - CONFLICT-AWARE coordination (smooth λ(c) transition)
    - BOUNDED relaxation (handles infeasibility gracefully)
    - Single QP solve (computationally efficient)
"""

import numpy as np
import cvxpy as cp
from controllers.base_controller import BaseController
from barriers.clf import DoubleIntegratorCLF
from barriers.cbf import HigherOrderCBF


class PriorityQP(BaseController):
    """
    Two-stage hierarchical safety-first QP.

    Parameters
    ----------
    goal : np.ndarray, shape (3,)
    p_slack : float — CLF slack penalty (stage 2).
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

        # ---- Stage 1: Safety QP (CBF only) ----
        u1 = cp.Variable(3)
        constraints1 = []

        for A_cbf, b_cbf, h, psi1, grad_h, pos, radius in per_obs:
            constraints1.append(A_cbf @ u1 >= b_cbf)

        constraints1.append(u1 <= self.u_max)
        constraints1.append(u1 >= -self.u_max)

        obj1 = cp.Minimize(cp.sum_squares(u1))

        prob1 = cp.Problem(obj1, constraints1)
        try:
            prob1.solve(solver=cp.OSQP)
        except Exception:
            return np.zeros(3), {"status": "stage1_error"}

        if u1.value is None:
            # Stage 1 infeasible: safety cannot be guaranteed
            # Fall back to zero control
            return np.zeros(3), {"status": "stage1_infeasible"}

        u_safe = np.asarray(u1.value).flatten()

        # ---- Stage 2: Performance QP (CLF + CBF) ----
        u2 = cp.Variable(3)
        s = cp.Variable(1, nonneg=True)
        constraints2 = []

        # CLF with slack
        constraints2.append(A_clf @ u2 <= b_clf + s)

        # CBF (same as stage 1)
        for A_cbf, b_cbf, h, psi1, grad_h, pos, radius in per_obs:
            constraints2.append(A_cbf @ u2 >= b_cbf)

        constraints2.append(u2 <= self.u_max)
        constraints2.append(u2 >= -self.u_max)

        # Minimize deviation from safety-optimal + slack penalty
        obj2 = cp.Minimize(
            cp.sum_squares(u2 - u_safe) + self.p_slack * cp.square(s)
        )

        prob2 = cp.Problem(obj2, constraints2)
        try:
            prob2.solve(solver=cp.OSQP)
        except Exception:
            return u_safe, {"status": "stage2_error", "u_safe": u_safe}

        if u2.value is None:
            return u_safe, {"status": "stage2_infeasible", "u_safe": u_safe}

        u_opt = np.asarray(u2.value).flatten()
        s_val = float(s.value)
        h_min = min(h for _, _, h, _, _, _, _ in per_obs) if per_obs else 0.0

        metrics = {
            "slack_value": s_val,
            "barrier_value_min": h_min,
            "clf_value": V,
            "control_norm": np.linalg.norm(u_opt),
            "u_safe_norm": np.linalg.norm(u_safe),
            "priority_deviation": np.linalg.norm(u_opt - u_safe),
        }
        return u_opt, metrics
