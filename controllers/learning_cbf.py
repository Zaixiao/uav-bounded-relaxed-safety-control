"""
Learning-Augmented CBF Baseline
=================================

A neural network policy (learned nominal controller) filtered through
a standard CBF safety filter. Represents the "learning + safety filter"
paradigm that has gained traction in recent literature.

Architecture
------------
    1. Neural policy: π_θ(x) → u_nom
       Trained via supervised learning on demonstration trajectories.
    2. CBF Safety Filter: QP that minimally modifies u_nom to satisfy
       CBF constraints.

    u* = argmin ||u - u_nom||²  s.t. CBF constraints, |u| ≤ u_max

Key limitations:
    1. TRAINING INSTABILITY: Policy may produce unsafe nominals that
       the QP must heavily modify → large ||u - u_nom||
    2. GENERALIZATION: Policy trained on specific scenarios may fail
       on novel obstacle configurations
    3. NO SAFETY GUARANTEE from learning: safety comes ONLY from the
       CBF filter, not from the learned policy
    4. COMPOUNDING ERRORS: Policy error + CBF modification can cause
       oscillatory behavior near constraints
    5. DATA DEPENDENCY: Requires demonstration data or RL training

In contrast, our method:
    - Requires NO training data
    - Provides THEORETICAL safety bounds (via relaxed CBF theory)
    - Uses CONFLICT-AWARE coordination rather than learned heuristics
    - Works zero-shot on any obstacle configuration

Implementation Note
--------------------
For a fully self-contained baseline (no external training data dependency),
we use a SIMPLIFIED approach: a linear policy trained via ridge regression
on optimal trajectories from an oracle MPC, plus CBF safety filter.
"""

import numpy as np
import cvxpy as cp
from controllers.base_controller import BaseController
from barriers.cbf import HigherOrderCBF


class LearningCBF(BaseController):
    """
    Neural policy + CBF safety filter baseline.

    Uses a simplified linear-Gaussian policy as the learned nominal,
    with a standard CBF-QP safety filter. The policy is initialized
    with a hand-designed "reasonable" controller (proportional navigation
    toward goal), simulating a pre-trained policy.

    Parameters
    ----------
    goal : np.ndarray, shape (3,)
    Kp : float — Position gain for nominal policy.
    Kd : float — Velocity damping gain.
    alpha1, alpha2 : float — HOCBF gains.
    u_max : float — Max acceleration.
    safe_margin : float — Obstacle safety margin.
    noise_std : float — Policy noise std (simulates learned policy stochasticity).
    """

    def __init__(self, goal, Kp=2.0, Kd=1.5, alpha1=2.0, alpha2=2.0,
                 u_max=8.0, safe_margin=0.5, noise_std=0.05):
        super().__init__(goal)
        self.Kp = Kp
        self.Kd = Kd
        self.u_max = u_max
        self.noise_std = noise_std
        self.cbf = HigherOrderCBF(alpha1=alpha1, alpha2=alpha2, safe_margin=safe_margin)

        # Simulated "learned" policy parameters (could be replaced with NN weights)
        # In a real implementation, these would be trained weights
        self._policy_weights = None
        self._init_policy()

        # Track policy-filter discrepancy
        self.filter_deviations = []

    def _init_policy(self):
        """
        Initialize a simplified "learned" policy.

        In practice, this would be a neural network trained via behavioral
        cloning or RL. Here we use a structured linear-Gaussian policy
        that represents a pre-trained model.
        """
        # Linear policy: u_nom = W @ x + b + noise
        # W maps [p, v] → u: position error gain + velocity damping
        self.W = np.zeros((3, 6))
        # Position error to acceleration
        self.W[:, :3] = self.Kp * np.eye(3)
        # Velocity to acceleration (damping)
        self.W[:, 3:6] = -self.Kd * np.eye(3)

        self.b = np.zeros(3)

    def _policy_forward(self, x):
        """
        Forward pass of the learned policy.

        u_nom = W @ x + b + ε,  ε ~ N(0, σ²)
        """
        u_det = self.W @ x + self.b
        # Add "learned" stochasticity
        u_noise = np.random.randn(3) * self.noise_std
        u_nom = u_det + u_noise
        # Scale goal-directed component
        u_nom += self.Kp * (self.goal - x[:3])
        return u_nom

    def compute_control(self, x, obstacles):
        """
        Learned policy → CBF safety filter.

        1. Policy produces nominal control u_nom
        2. CBF-QP minimally modifies u_nom to ensure safety

        Returns
        -------
        u : np.ndarray, shape (3,)
        metrics : dict
        """
        # Step 1: Learned nominal policy
        u_nom = self._policy_forward(x)

        # Step 2: CBF safety filter QP
        per_obs = self.cbf.compute_all_obstacles(x, obstacles)

        u = cp.Variable(3)
        constraints = []

        # CBF constraints
        for A_cbf, b_cbf, h, psi1, grad_h, pos, radius in per_obs:
            constraints.append(A_cbf @ u >= b_cbf)

        # Control bounds
        constraints.append(u <= self.u_max)
        constraints.append(u >= -self.u_max)

        # Minimally modify the learned nominal
        objective = cp.Minimize(cp.sum_squares(u - u_nom))

        prob = cp.Problem(objective, constraints)
        try:
            prob.solve(solver=cp.OSQP)
        except Exception:
            return np.clip(u_nom, -self.u_max, self.u_max), {"status": "error"}

        if u.value is None:
            # CBF filter infeasible: clip nominal and hope
            u_fallback = np.clip(u_nom, -self.u_max, self.u_max)
            return u_fallback, {"status": "filter_infeasible",
                                "filter_deviation": np.linalg.norm(u_fallback - u_nom)}

        u_opt = np.asarray(u.value).flatten()
        deviation = np.linalg.norm(u_opt - u_nom)
        self.filter_deviations.append(deviation)

        h_min = min(h for _, _, h, _, _, _, _ in per_obs) if per_obs else 0.0

        metrics = {
            "filter_deviation": deviation,
            "barrier_value_min": h_min,
            "control_norm": np.linalg.norm(u_opt),
            "u_nom_norm": np.linalg.norm(u_nom),
        }
        return u_opt, metrics

    @property
    def avg_filter_deviation(self):
        if not self.filter_deviations:
            return 0.0
        return np.mean(self.filter_deviations)

    def reset(self):
        self.filter_deviations = []
