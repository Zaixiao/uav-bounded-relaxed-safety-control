"""
3D Double-Integrator UAV Dynamics
===================================

A physically plausible translational UAV model with velocity damping,
acceleration limits, and disturbance injection.

State:  x = [p_x, p_y, p_z, v_x, v_y, v_z] ∈ ℝ^6
Control: u = [a_x, a_y, a_z] ∈ ℝ^3  (commanded acceleration)

Continuous-time dynamics:
    ṗ = v
    v̇ = u - k_drag·v + w(t)

where w(t) is the wind/disturbance vector.

Discrete-time (forward Euler):
    p_{k+1} = p_k + v_k·dt
    v_{k+1} = v_k + (u_k - k_drag·v_k + w_k)·dt

This model captures the essential translational behavior of a multirotor UAV
while remaining tractable for CBF-QP control synthesis.

Key UAV-relevant features:
    - Velocity-limited motion (real UAVs have max airspeed)
    - Acceleration-limited control (motor thrust saturation)
    - Velocity-dependent drag (aerodynamic damping)
    - Wind disturbance injection (for robustness testing)
    - 6D state space (position + velocity in R^3)

Contrast with single-integrator (2D point mass):
    Single integrator: ẋ = u          (unphysical velocity jumps)
    Double integrator: ẍ = u          (smooth acceleration)
"""

import numpy as np


class DoubleIntegrator3D:
    """
    3D double-integrator UAV model with physical constraints and disturbances.

    Parameters
    ----------
    dt : float
        Integration timestep [s].

    v_max : float
        Maximum velocity magnitude [m/s].

    a_max : float
        Maximum commanded acceleration per axis [m/s²].
        Typical multirotor: 5-15 m/s² (0.5-1.5g horizontal).

    k_drag : float
        Linear drag coefficient [1/s]. Models aerodynamic damping.
        Typical values: 0.05-0.3 for small UAVs.

    enable_wind : bool
        Enable wind disturbance model.

    wind_mean : np.ndarray, shape (3,)
        Steady wind velocity [m/s].

    wind_gust_std : float
        Standard deviation of wind gust random walk [m/s²].

    enable_noise : bool
        Enable sensor noise on state measurements.

    pos_noise_std : float
        Position measurement noise std [m].

    vel_noise_std : float
        Velocity measurement noise std [m/s].
    """

    def __init__(
        self,
        dt=0.05,
        v_max=5.0,
        a_max=8.0,
        k_drag=0.1,
        enable_wind=False,
        wind_mean=np.zeros(3),
        wind_gust_std=0.2,
        enable_noise=False,
        pos_noise_std=0.02,
        vel_noise_std=0.05,
    ):
        self.dt = dt
        self.v_max = v_max
        self.a_max = a_max
        self.k_drag = k_drag

        # Wind disturbance
        self.enable_wind = enable_wind
        self.wind_mean = np.asarray(wind_mean, dtype=float)
        self.wind_gust_std = wind_gust_std
        self._wind_gust = np.zeros(3)

        # Sensor noise
        self.enable_noise = enable_noise
        self.pos_noise_std = pos_noise_std
        self.vel_noise_std = vel_noise_std

        # State dimensions
        self.state_dim = 6    # [px, py, pz, vx, vy, vz]
        self.control_dim = 3   # [ax, ay, az]
        self.pos_indices = slice(0, 3)
        self.vel_indices = slice(3, 6)

    # ==================================================================
    # Core Dynamics
    # ==================================================================

    def continuous_dynamics(self, x, u):
        """
        Compute ẋ = f(x, u) for the double-integrator UAV.

        Parameters
        ----------
        x : np.ndarray, shape (6,)
            State [px, py, pz, vx, vy, vz].

        u : np.ndarray, shape (3,)
            Commanded acceleration [ax, ay, az].

        Returns
        -------
        x_dot : np.ndarray, shape (6,)
            State derivative [vx, vy, vz, ax_eff, ay_eff, az_eff].
        """
        p = x[self.pos_indices]
        v = x[self.vel_indices]

        # Saturate control input (actuator limits)
        u_sat = np.clip(u, -self.a_max, self.a_max)

        # Wind disturbance
        wind = self._get_wind()

        # Effective acceleration: control - drag + wind effect
        # Drag opposes velocity: -k_drag * v
        # Wind effect: the UAV experiences additional acceleration
        # due to relative wind (simplified as additive disturbance)
        v_dot = u_sat - self.k_drag * v + wind

        return np.concatenate([v, v_dot])

    def discrete_step(self, x, u):
        """
        Forward Euler integration: x_{k+1} = x_k + dt·f(x_k, u_k).

        Also enforces velocity magnitude limit (real UAVs cannot exceed
        max airspeed regardless of commanded acceleration).
        """
        x_dot = self.continuous_dynamics(x, u)
        x_next = x + x_dot * self.dt

        # Enforce velocity magnitude limit (aerodynamic constraint)
        v_next = x_next[self.vel_indices]
        v_norm = np.linalg.norm(v_next)
        if v_norm > self.v_max:
            v_next = v_next / v_norm * self.v_max
            x_next[self.vel_indices] = v_next

        return x_next

    # ==================================================================
    # Wind Model
    # ==================================================================

    def _get_wind(self):
        """Compute wind disturbance: mean + random walk gust."""
        if not self.enable_wind:
            return np.zeros(3)

        # Random walk for gusts
        self._wind_gust += np.random.randn(3) * self.wind_gust_std * np.sqrt(self.dt)
        # Soft bound on gust magnitude
        gust_mag = np.linalg.norm(self._wind_gust)
        max_gust = 2.0
        if gust_mag > max_gust:
            self._wind_gust = self._wind_gust / gust_mag * max_gust

        return self.wind_mean + self._wind_gust

    def reset_wind(self):
        """Reset wind gust state (call at episode start)."""
        self._wind_gust = np.zeros(3)

    # ==================================================================
    # Sensor Noise
    # ==================================================================

    def apply_sensor_noise(self, x):
        """Apply Gaussian sensor noise to state measurement."""
        if not self.enable_noise:
            return x.copy()

        noisy_x = x.copy()
        noisy_x[self.pos_indices] += np.random.randn(3) * self.pos_noise_std
        noisy_x[self.vel_indices] += np.random.randn(3) * self.vel_noise_std
        return noisy_x

    # ==================================================================
    # State Accessors
    # ==================================================================

    def get_position(self, x):
        return x[self.pos_indices]

    def get_velocity(self, x):
        return x[self.vel_indices]

    def get_state_components(self, x):
        """Return (position, velocity) tuple."""
        return x[self.pos_indices].copy(), x[self.vel_indices].copy()
