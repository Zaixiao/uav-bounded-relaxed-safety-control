"""
Control Lyapunov Function — Double-Integrator UAV
====================================================

CLF for 3D position stabilization with velocity damping.

    V(x) = ||p - p_goal||² + α_v · ||v||²

    L_f V = 2(p - p_goal)^T v
    L_g V = 2 α_v v^T

    V̇ = L_f V + L_g V · u = 2(p-p_goal)^T v + 2α_v v^T u

CLF constraint:  V̇ ≤ -γ·V + s

where s ≥ 0 is the CLF slack variable (relaxes stability for safety).

The term α_v||v||² penalizes velocity, encouraging smooth deceleration
near the goal — a key feature distinguishing UAV dynamics from point-mass.
"""

import numpy as np


class DoubleIntegratorCLF:
    """
    CLF for 3D double-integrator position-and-velocity stabilization.

    Parameters
    ----------
    goal : np.ndarray, shape (3,)
        Target position.

    alpha_v : float
        Velocity penalty weight. Larger values → smoother approach,
        less overshoot. Typical: 0.5-2.0.

    gamma : float
        CLF convergence rate. Controls how aggressively V decreases.
        Larger values → faster stabilization. Typical: 1.0-3.0.
    """

    def __init__(self, goal, alpha_v=1.0, gamma=2.0):
        self.goal = np.asarray(goal, dtype=float)
        self.alpha_v = alpha_v
        self.gamma = gamma

    def compute(self, x):
        """
        Compute CLF value and Lie derivatives at state x.

        Parameters
        ----------
        x : np.ndarray, shape (6,)
            State [px, py, pz, vx, vy, vz].

        Returns
        -------
        V : float
            Lyapunov function value.

        Lf_V : float
            Lie derivative along drift vector field (no control).

        Lg_V : np.ndarray, shape (3,)
            Lie derivative along control vector fields (row vector).
            L_g V · u = Lg_V @ u gives the control-dependent part of V̇.

        grad_V_pos : np.ndarray, shape (3,)
            ∂V/∂p — position gradient (for conflict computation).
        """
        p, v = x[:3], x[3:6]
        dp = p - self.goal

        # V = ||p - p_goal||² + α_v·||v||²
        V = np.dot(dp, dp) + self.alpha_v * np.dot(v, v)

        # L_f V = 2(p - p_goal)^T v  (drift: ṗ = v → ∂V/∂p · v)
        Lf_V = 2.0 * np.dot(dp, v)

        # L_g V = 2 α_v v^T  (control acts on v̇ = u → ∂V/∂v · u)
        Lg_V = 2.0 * self.alpha_v * v  # shape (3,)

        # Position gradient of V: ∂V/∂p = 2(p - p_goal)
        grad_V_pos = 2.0 * dp

        return V, Lf_V, Lg_V, grad_V_pos

    def constraint_coeffs(self, x):
        """
        Return CLF constraint coefficients for QP.

        The CLF constraint is:
            V̇ = L_f V + L_g V · u ≤ -γ·V + s

        Rearranged for QP (standard form A_clf @ u ≤ b_clf + s):
            L_g V^T u ≤ -γ·V - L_f V + s

        Returns
        -------
        A_clf : np.ndarray, shape (3,)
            Coefficient vector: A_clf @ u ≤ b_clf + s.

        b_clf : float
            Right-hand side (without slack): -γ·V - L_f V.
        """
        V, Lf_V, Lg_V, _ = self.compute(x)
        A_clf = Lg_V  # L_g V · u
        b_clf = -self.gamma * V - Lf_V
        return A_clf, b_clf, V
