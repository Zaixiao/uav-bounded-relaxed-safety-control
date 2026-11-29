"""
Wrapper: AdaptiveQP3D → BaseController Interface
==================================================

Adapts our bounded relaxed safety controller to the unified interface.
"""

import numpy as np
from controllers.base_controller import BaseController
from controllers.adaptive_qp_3d import AdaptiveQP3D


class AdaptiveQPController(BaseController):
    """Wrapper making AdaptiveQP3D conform to the unified interface."""

    def __init__(self, goal, delta_max=0.4, k_conflict=2.0, p_base=10.0, beta=2.0,
                 alpha1=2.0, alpha2=2.0, gamma=2.0, alpha_v=1.0,
                 u_max=8.0, safe_margin=0.5, d_safe=0.5, d_collision=0.0,
                 smoothness_weight=0.3, k_p=0.5, k_d=1.0, k_circ=2.0,
                 enable_conflict_aware=True, enable_relaxation=True,
                 enable_circulation=True, enable_smoothness=True,
                 relaxation_scale=1.0, strict_safety_check=True):
        super().__init__(goal)
        self._controller = AdaptiveQP3D(
            goal=goal, delta_max=delta_max, k_conflict=k_conflict,
            p_base=p_base, beta=beta, alpha1=alpha1, alpha2=alpha2,
            gamma=gamma, alpha_v=alpha_v, u_max=u_max,
            safe_margin=safe_margin, d_safe=d_safe, d_collision=d_collision,
            smoothness_weight=smoothness_weight, k_p=k_p, k_d=k_d, k_circ=k_circ,
            enable_conflict_aware=enable_conflict_aware,
            enable_relaxation=enable_relaxation,
            enable_circulation=enable_circulation,
            enable_smoothness=enable_smoothness,
            relaxation_scale=relaxation_scale,
            strict_safety_check=strict_safety_check,
        )

    def compute_control(self, x, obstacles):
        u, metrics = self._controller.solve(x, obstacles)
        return u, metrics

    def reset(self):
        self._controller.reset_log()

    @property
    def name(self):
        return "AdaptiveQP (Ours)"
