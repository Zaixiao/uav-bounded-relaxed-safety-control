"""
Abstract Base Controller — Unified Interface
==============================================

All controllers (our method and all baselines) implement this interface
to ensure fair, identical-condition comparison.
"""

import numpy as np
from abc import ABC, abstractmethod


class BaseController(ABC):
    """
    Unified controller interface for fair comparative evaluation.

    Every controller must implement:
        compute_control(x, obstacles) → (u, metrics_dict)
    """

    def __init__(self, goal):
        self.goal = np.asarray(goal, dtype=float)

    @abstractmethod
    def compute_control(self, x, obstacles):
        """
        Compute control input given current state and obstacles.

        Parameters
        ----------
        x : np.ndarray, shape (6,)
            Current state [px, py, pz, vx, vy, vz].
        obstacles : list of dict
            Each dict: {'pos': np.array(3,), 'radius': float}.

        Returns
        -------
        u : np.ndarray, shape (3,)
            Control input (acceleration command).
        metrics : dict
            Controller-specific metrics for logging.
        """
        ...

    def reset(self):
        """Reset controller state for new episode."""
        pass

    @property
    def name(self):
        return self.__class__.__name__
