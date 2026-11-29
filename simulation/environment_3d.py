"""
3D UAV Simulation Environment
==============================

A physically grounded simulation environment for testing safety-critical
UAV control in 3D space with obstacles, wind disturbance, and sensor noise.

Physical Safety Layers (see Theorem 2)
---------------------------------------
    Layer 1: d_safe       — Nominal standoff (conservative)
    Layer 2: d_safe - ε   — Relaxed safety bound (provable worst-case)
    Layer 3: d_collision  — True physical contact (must never reach)

The three-layer structure is essential for the theoretical safety guarantee.
"""

import numpy as np
from dynamics.double_integrator_3d import DoubleIntegrator3D


class UAV3DEnvironment:
    """
    3D UAV simulation environment with obstacles, wind, and sensor noise.

    Parameters
    ----------
    dynamics : DoubleIntegrator3D
        The UAV dynamics model.

    obstacles : list of dict
        Each dict: {'pos': np.array([x,y,z]), 'radius': float, 'type': str}
        Types: 'sphere' (default), 'cylinder' (infinite height).

    start : np.ndarray, shape (6,)
        Initial state [px, py, pz, vx, vy, vz].

    goal : np.ndarray, shape (3,)
        Target position.

    d_safe : float
        Nominal safety margin [m].

    d_collision : float
        Physical collision boundary [m].

    goal_tolerance : float
        Distance threshold for reaching goal [m].

    max_steps : int
        Maximum episode length.
    """

    def __init__(
        self,
        dynamics,
        obstacles,
        start,
        goal,
        d_safe=0.5,
        d_collision=0.0,
        goal_tolerance=0.3,
        max_steps=800,
    ):
        self.dynamics = dynamics
        self.obstacles = obstacles
        self.start = np.asarray(start, dtype=float)
        self.goal = np.asarray(goal, dtype=float)
        self.d_safe = d_safe
        self.d_collision = d_collision
        self.goal_tolerance = goal_tolerance
        self.max_steps = max_steps

        self.state = None
        self.step_count = 0
        self.collision_count = 0
        self.goal_reached = False

    def reset(self):
        """Reset environment to initial state."""
        self.state = self.start.copy()
        self.step_count = 0
        self.collision_count = 0
        self.goal_reached = False
        self.dynamics.reset_wind()
        return self.get_observation()

    def step(self, u):
        """
        Apply control and advance dynamics.

        Parameters
        ----------
        u : np.ndarray, shape (3,)
            Acceleration command [ax, ay, az].

        Returns
        -------
        obs : np.ndarray, shape (6,)
            (Possibly noisy) state observation.

        info : dict
            Step information: collision, goal_reached, distance_to_goal, etc.
        """
        # Apply dynamics
        self.state = self.dynamics.discrete_step(self.state, u)
        self.step_count += 1

        # Collision detection (Layer 3: physical contact)
        collision = self._check_collision()
        if collision:
            self.collision_count += 1

        # Goal check
        p = self.dynamics.get_position(self.state)
        dist_to_goal = np.linalg.norm(p - self.goal)
        self.goal_reached = dist_to_goal < self.goal_tolerance

        # Build info
        info = {
            "collision": collision,
            "goal_reached": self.goal_reached,
            "distance_to_goal": dist_to_goal,
            "min_obstacle_distance": self.compute_min_distance(),
            "barrier_values": self.compute_barrier_values(),
            "step": self.step_count,
        }

        # Sensor noise (applied to observation only, not true state)
        obs = self.dynamics.apply_sensor_noise(self.state)

        return obs, info

    def get_observation(self):
        """Get (possibly noisy) state observation."""
        return self.dynamics.apply_sensor_noise(self.state)

    def get_true_state(self):
        """Get ground-truth state (no noise)."""
        return self.state.copy()

    def get_obstacles(self):
        return self.obstacles

    # ==================================================================
    # Safety and Distance Queries
    # ==================================================================

    def _check_collision(self):
        """Check if the UAV is in physical collision with any obstacle."""
        p = self.dynamics.get_position(self.state)
        for obs in self.obstacles:
            pos = np.asarray(obs["pos"], dtype=float)
            radius = obs.get("radius", obs.get("r", 0.5))
            dist = np.linalg.norm(p - pos)
            if dist < radius + self.d_collision:
                return True
        return False

    def compute_min_distance(self):
        """Compute minimum distance from UAV to any obstacle SURFACE."""
        p = self.dynamics.get_position(self.state)
        d_min = 1e9
        for obs in self.obstacles:
            pos = np.asarray(obs["pos"], dtype=float)
            radius = obs.get("radius", obs.get("r", 0.5))
            d = np.linalg.norm(p - pos) - radius
            d_min = min(d_min, d)
        return d_min

    def compute_barrier_values(self, safe_margin=None):
        """
        Compute h(x) = ||p - p_o||² - (r + margin)² for each obstacle.

        Parameters
        ----------
        safe_margin : float or None
            Safety margin. If None, uses self.d_safe.

        Returns
        -------
        h_values : list of float
            Barrier values. h > 0 = safe, h ≤ 0 = margin violated.
        """
        if safe_margin is None:
            safe_margin = self.d_safe
        p = self.dynamics.get_position(self.state)
        h_values = []
        for obs in self.obstacles:
            pos = np.asarray(obs["pos"], dtype=float)
            radius = obs.get("radius", obs.get("r", 0.5))
            safe_r = radius + safe_margin
            diff = p - pos
            h = np.dot(diff, diff) - safe_r ** 2
            h_values.append(h)
        return h_values

    def is_done(self):
        """Check if episode should terminate."""
        return self.goal_reached or self.step_count >= self.max_steps
