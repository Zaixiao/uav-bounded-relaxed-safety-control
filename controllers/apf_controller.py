"""
Artificial Potential Field (APF) Controller
=============================================

Classical reactive navigation via potential field gradients.

Formulation
-----------
    U(p) = U_att(p) + Σ U_rep,i(p)

    U_att(p) = k_a · ||p - p_goal||²          (attractive)
    U_rep(p) = k_r / (||p - p_obs|| - r)²     (repulsive, truncated)

    u = -∇U(p) - k_d · v                       (gradient descent + damping)

Key limitations:
    1. LOCAL MINIMA: Saddle points where ∇U_att = -∇U_rep cause stagnation
    2. OSCILLATION: In narrow corridors, alternating repulsion from
       opposing walls causes zigzag behavior
    3. NARROW PASSAGE FAILURE: Repulsive fields from close obstacles
       can cancel the attractive field, blocking the passage entirely
    4. NO SAFETY GUARANTEE: No formal invariance or bounded violation proof
    5. NO DYNAMICS AWARENESS: Pure position-based, ignores velocity constraints

These limitations are WHY CBF-based methods were developed — CBF provides
formal forward invariance guarantees that APF cannot match.
"""

import numpy as np
from controllers.base_controller import BaseController


class APFController(BaseController):
    """
    Artificial Potential Field controller for 3D obstacle avoidance.

    Parameters
    ----------
    goal : np.ndarray, shape (3,)
        Target position.

    k_att : float
        Attractive gain.

    k_rep : float
        Repulsive gain.

    k_damp : float
        Velocity damping coefficient.

    rep_range : float
        Maximum range for repulsive force (avoids infinite repulsion).

    rep_epsilon : float
        Small offset to prevent division by zero.

    a_max : float
        Maximum acceleration (clipping).
    """

    def __init__(self, goal, k_att=2.0, k_rep=5.0, k_damp=3.0,
                 rep_range=3.0, rep_epsilon=0.1, a_max=8.0):
        super().__init__(goal)
        self.k_att = k_att
        self.k_rep = k_rep
        self.k_damp = k_damp
        self.rep_range = rep_range
        self.rep_epsilon = rep_epsilon
        self.a_max = a_max

    def compute_control(self, x, obstacles):
        """
        Compute APF control: u = -∇U_att - Σ ∇U_rep - k_d·v.

        Returns
        -------
        u : np.ndarray, shape (3,)
            Acceleration command.

        metrics : dict
            Contains attractive_force, repulsive_force, total_potential.
        """
        p, v = x[:3].copy(), x[3:6].copy()

        # ---- Attractive force ----
        diff_goal = p - self.goal
        f_att = -2.0 * self.k_att * diff_goal  # -∇U_att = -2·k_att·(p - pg)

        # ---- Repulsive force ----
        f_rep = np.zeros(3)
        for obs in obstacles:
            obs_pos = np.asarray(obs["pos"], dtype=float)
            obs_r = obs.get("radius", 0.5)

            diff_obs = p - obs_pos
            dist = np.linalg.norm(diff_obs)

            # Only apply if within repulsive range
            effective_dist = dist - obs_r
            if effective_dist <= 0:
                # Penetrated obstacle: strong repulsion
                direction = diff_obs / (np.linalg.norm(diff_obs) + 1e-8)
                f_rep += direction * self.k_rep * 100.0
            elif effective_dist < self.rep_range:
                # Within range: inverse-square repulsion
                direction = diff_obs / (dist + 1e-8)
                magnitude = self.k_rep / (effective_dist ** 2 + self.rep_epsilon)
                f_rep += direction * magnitude

        # ---- Total force + damping ----
        u_raw = f_att + f_rep - self.k_damp * v

        # ---- Clip to acceleration limits ----
        u_norm = np.linalg.norm(u_raw)
        if u_norm > self.a_max:
            u_raw = u_raw / u_norm * self.a_max

        metrics = {
            "apf_att_force_norm": np.linalg.norm(f_att),
            "apf_rep_force_norm": np.linalg.norm(f_rep),
            "apf_total_potential": (self.k_att * np.dot(diff_goal, diff_goal) +
                                    self._compute_rep_potential(p, obstacles)),
        }
        return u_raw, metrics

    def _compute_rep_potential(self, p, obstacles):
        """Total repulsive potential at position p."""
        U_rep = 0.0
        for obs in obstacles:
            obs_pos = np.asarray(obs["pos"], dtype=float)
            obs_r = obs.get("radius", 0.5)
            dist = np.linalg.norm(p - obs_pos) - obs_r
            if dist < self.rep_range and dist > 0:
                U_rep += self.k_rep / (dist + self.rep_epsilon)
        return U_rep
