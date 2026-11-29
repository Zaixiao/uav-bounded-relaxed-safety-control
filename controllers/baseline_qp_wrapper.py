"""
Wrapper: BaselineQP3D → BaseController Interface
==================================================

Adapts the standard HOCBF-QP to the unified interface.
"""

import numpy as np
from controllers.base_controller import BaseController
from controllers.baseline_qp_3d import BaselineQP3D


class BaselineQPController(BaseController):
    """Wrapper making BaselineQP3D conform to the unified interface."""

    def __init__(self, goal, alpha1=2.0, alpha2=2.0, gamma=2.0,
                 alpha_v=1.0, u_max=8.0, safe_margin=0.5, p_slack=100.0,
                 k_p=0.5, k_d=1.0):
        super().__init__(goal)
        self._controller = BaselineQP3D(
            goal=goal, alpha1=alpha1, alpha2=alpha2, gamma=gamma,
            alpha_v=alpha_v, u_max=u_max, safe_margin=safe_margin,
            p_slack=p_slack, k_p=k_p, k_d=k_d,
        )

    def compute_control(self, x, obstacles):
        u, metrics = self._controller.solve(x, obstacles)
        return u, metrics

    def reset(self):
        self._controller.reset_log()

    @property
    def name(self):
        return "BaselineQP"
