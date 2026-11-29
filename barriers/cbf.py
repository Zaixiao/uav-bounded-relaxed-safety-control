"""
Higher-Order Control Barrier Function — 3D Double-Integrator UAV
==================================================================

For a double-integrator system (relative degree 2 w.r.t position),
a standard CBF h(p) has ḣ that does NOT depend on control input u.
We must use a Higher-Order CBF (HOCBF) to bring u into the constraint.

HOCBF Derivation (Nguyen & Sreenath, 2016)
-------------------------------------------
Let h(p) = ||p - p_o||² - (r + d_safe)² be the geometric barrier.

    ψ₀(x) = h(p)
    ψ₁(x) = ψ̇₀(x) + α₁ ψ₀(x)          [intermediate barrier]
    ψ̇₁(x) + α₂ ψ₁(x) ≥ 0               [HOCBF constraint — involves u]

Expanding ψ₁:
    ψ₁ = ḣ + α₁·h
       = 2(p-p_o)^T v + α₁(||p-p_o||² - (r+d_safe)²)

Expanding ψ̇₁:
    ψ̇₁ = 2||v||² + 2(p-p_o)^T u + 2α₁(p-p_o)^T v

HOCBF constraint (control-affine, linear in u):
    2(p-p_o)^T u + 2||v||² + 2(α₁+α₂)(p-p_o)^T v + α₁α₂(||p-p_o||²-(r+d_safe)²) ≥ 0

Standard form:  A_cbf @ u ≥ b_cbf

Relaxed form:   A_cbf @ u ≥ b_cbf - δ     (δ = bounded relaxation)

Forward invariance: h(x(t)) ≥ 0 for all t ≥ 0 (strict)
Relaxed invariance: h(x(t)) ≥ -δ_max/(α₁·α₂)  (bounded, see Theorem 1)
"""

import numpy as np


class HigherOrderCBF:
    """
    Higher-Order CBF for 3D double-integrator obstacle avoidance.

    Parameters
    ----------
    alpha1 : float
        First extended class-K gain (for ψ₁ = ḣ + α₁·h).

    alpha2 : float
        Second extended class-K gain (for ψ̇₁ + α₂·ψ₁ ≥ 0).

    safe_margin : float
        Additional distance margin beyond obstacle radius.
    """

    def __init__(self, alpha1=2.0, alpha2=2.0, safe_margin=0.5):
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.safe_margin = safe_margin

    def compute(self, x, obs_pos, obs_radius):
        """
        Compute HOCBF quantities for one obstacle at state x.

        Parameters
        ----------
        x : np.ndarray, shape (6,)
            State [px, py, pz, vx, vy, vz].

        obs_pos : np.ndarray, shape (3,)
            Obstacle center position.

        obs_radius : float
            Obstacle radius.

        Returns
        -------
        A_cbf : np.ndarray, shape (3,)
            Control coefficient vector. Constraint: A_cbf @ u ≥ b_cbf.

        b_cbf : float
            Right-hand side (negative = "safe margin being consumed").

        h : float
            Barrier function value h(p).

        psi1 : float
            Intermediate barrier ψ₁ = ḣ + α₁·h.

        grad_h : np.ndarray, shape (3,)
            ∇h = 2(p - p_o) — used for conflict metric.
        """
        p, v = x[:3], x[3:6]
        diff = p - obs_pos
        safe_r = obs_radius + self.safe_margin

        # ---- Barrier function ----
        h = np.dot(diff, diff) - safe_r ** 2

        # ---- Gradient (position-space) ----
        grad_h = 2.0 * diff  # shape (3,)

        # ---- First derivative: ḣ = ∇h^T v ----
        h_dot = np.dot(grad_h, v)

        # ---- Intermediate barrier: ψ₁ = ḣ + α₁·h ----
        psi1 = h_dot + self.alpha1 * h

        # ---- ψ̇₁ components ----
        # L_f ψ₁ = 2||v||² + 2α₁·(p-p_o)^T v
        Lf_psi1 = 2.0 * np.dot(v, v) + 2.0 * self.alpha1 * np.dot(diff, v)

        # L_g ψ₁ = 2(p-p_o)^T   (coefficient of u)
        Lg_psi1 = grad_h  # shape (3,)

        # ---- HOCBF constraint: L_g ψ₁·u + L_f ψ₁ + α₂·ψ₁ ≥ 0 ----
        #  →  Lg_psi1 @ u ≥ -Lf_psi1 - α₂·ψ₁
        A_cbf = Lg_psi1
        b_cbf = -Lf_psi1 - self.alpha2 * psi1

        return A_cbf, b_cbf, h, psi1, grad_h

    def compute_all_obstacles(self, x, obstacles):
        """
        Compute HOCBF constraints for all obstacles.

        Parameters
        ----------
        x : np.ndarray, shape (6,)
            Current state.

        obstacles : list of dict
            Each with 'pos' (3,) and 'radius' (float).

        Returns
        -------
        per_obstacle : list of tuples
            (A_cbf, b_cbf, h, psi1, grad_h, obs_pos, obs_radius)
            for each obstacle.
        """
        results = []
        for obs in obstacles:
            pos = np.asarray(obs["pos"], dtype=float)
            radius = obs.get("radius", obs.get("r", 0.5))
            A_cbf, b_cbf, h, psi1, grad_h = self.compute(x, pos, radius)
            results.append((A_cbf, b_cbf, h, psi1, grad_h, pos, radius))
        return results
