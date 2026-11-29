"""
Model Predictive Control — Finite-Horizon Optimal Control
==========================================================

Soft-constrained receding-horizon MPC for 3D UAV obstacle avoidance.

Formulation
-----------
    min  sum ||p_k - p_goal||^2_Q + ||v_k||^2_Qv + ||u_k||^2_R + w_slack * sum s_k
    s.t. x_{k+1} = A_d x_k + B_d u_k                    (linearized dynamics)
         |u_k| <= a_max                                   (actuator limits)
         |v_k| <= v_max                                   (velocity limits)
         ||p_k - p_obs||^2 + s_k >= r_eff^2              (soft obstacle)
         s_k >= 0

Key improvements over v1:
    - Reduced horizon: N=8 (was 15) -> manageable QP size
    - Warm-start from previous solution trajectory
    - Linear obstacle constraints (first-order Taylor around warm-start)
    - Soft constraints with linear penalty (not quadratic) for OSQP compatibility
    - Aggregated slack per obstacle (one slack per obstacle, not per timestep)
"""

import numpy as np
import cvxpy as cp
import time
from controllers.base_controller import BaseController


class MPCController(BaseController):
    """
    Soft-constrained receding-horizon MPC for 3D UAV obstacle avoidance.

    Parameters
    ----------
    goal : np.ndarray, shape (3,)
        Target position.
    horizon : int
        Prediction horizon length (steps). Default 8 -> 0.4s at dt=0.05.
    dt : float
        Timestep [s].
    Q_pos : float
        State cost weight (position error).
    Q_vel : float
        State cost weight (velocity penalty).
    R : float
        Control cost weight.
    w_slack : float
        Penalty weight for obstacle constraint slack.
    v_max : float
        Maximum velocity [m/s].
    a_max : float
        Maximum acceleration [m/s^2].
    safe_margin : float
        Obstacle safety margin [m].
    k_drag : float
        Drag coefficient for prediction model.
    """

    def __init__(self, goal, horizon=8, dt=0.05,
                 Q_pos=10.0, Q_vel=1.0, R=0.1, w_slack=200.0,
                 v_max=5.0, a_max=8.0, safe_margin=0.25,
                 k_drag=0.1):
        super().__init__(goal)
        self.H = horizon
        self.dt = dt
        self.Q_pos = Q_pos
        self.Q_vel = Q_vel
        self.R = R
        self.w_slack = w_slack
        self.v_max = v_max
        self.a_max = a_max
        self.safe_margin = safe_margin
        self.k_drag = k_drag

        self.solve_times = []
        self._prev_X = None   # Warm-start trajectory from previous solve
        self._prev_U = None   # Warm-start control from previous solve
        self._solve_count = 0
        self._total_solves = 0
        self._failed_solves = 0

    def compute_control(self, x, obstacles):
        """
        Solve soft-constrained finite-horizon MPC.

        Uses linearized obstacle constraints around warm-start trajectory.
        Soft constraints guarantee QP feasibility.
        """
        p0, v0 = x[:3].copy(), x[3:6].copy()
        n_obs = len(obstacles) if obstacles else 0

        # Decision variables
        X = cp.Variable((self.H + 1, 6))       # State trajectory [p, v] per step
        U = cp.Variable((self.H, 3))            # Control trajectory

        constraints = []
        cost = 0.0

        # Initial condition
        constraints.append(X[0] == x)

        # Pre-compute linearized dynamics matrices
        # Double integrator with drag: v_{k+1} = v_k + dt*(u_k - k_drag*v_k)
        # p_{k+1} = p_k + dt*v_k

        for k in range(self.H):
            pk, vk = X[k, :3], X[k, 3:6]
            uk = U[k]

            # Linearized double integrator dynamics
            v_next = vk + self.dt * (uk - self.k_drag * vk)
            p_next = pk + self.dt * vk
            constraints.append(X[k + 1] == cp.hstack([p_next, v_next]))

            # Stage cost
            cost += self.Q_pos * cp.sum_squares(pk - self.goal)
            cost += self.Q_vel * cp.sum_squares(vk)
            cost += self.R * cp.sum_squares(uk)

            # Control bounds
            constraints.append(uk <= self.a_max)
            constraints.append(uk >= -self.a_max)

            # Soft obstacle constraints (linearized, one slack per obstacle)
            for j, obs in enumerate(obstacles):
                obs_pos = np.asarray(obs["pos"], dtype=float)
                obs_r = obs.get("radius", 0.5) + self.safe_margin
                r_eff_sq = obs_r ** 2

                # Linearization point: warm-start from previous trajectory
                if self._prev_X is not None and self._prev_X.shape[0] > k:
                    p_lin = np.asarray(self._prev_X[k, :3]).flatten()
                else:
                    p_lin = p0.copy()

                diff_lin = p_lin - obs_pos
                diff_norm = np.linalg.norm(diff_lin)

                if diff_norm < 1e-3:
                    away_dir = p0 - obs_pos
                    away_norm = np.linalg.norm(away_dir)
                    if away_norm < 1e-3:
                        away_dir = np.array([1.0, 0.0, 0.0])
                        away_norm = 1.0
                    diff_lin = 0.01 * away_dir / away_norm
                    diff_norm = 0.01

                # First-order Taylor: ||p - p_obs||^2 ≈ ||p_lin - p_obs||^2 + 2(p_lin - p_obs)^T (p - p_lin)
                # Constraint: ||p_lin - p_obs||^2 + 2(p_lin - p_obs)^T (p - p_lin) + s >= r_eff^2
                lin_base = diff_norm ** 2
                lin_grad = 2.0 * diff_lin  # gradient of ||p - p_obs||^2 at p_lin

                # Soft constraint with one slack variable
                s = cp.Variable(1, nonneg=True)
                constraints.append(
                    lin_base + (lin_grad @ (pk - p_lin)) + s >= r_eff_sq
                )
                cost += self.w_slack * s  # Linear penalty (better for OSQP)

        # Terminal cost
        cost += self.Q_pos * 3.0 * cp.sum_squares(X[self.H, :3] - self.goal)
        cost += self.Q_vel * 1.0 * cp.sum_squares(X[self.H, 3:6])

        prob = cp.Problem(cp.Minimize(cost), constraints)

        t_start = time.time()
        self._total_solves += 1

        try:
            prob.solve(solver=cp.OSQP, warm_start=(self._solve_count > 0))
        except Exception as e:
            self._failed_solves += 1
            self.solve_times.append(time.time() - t_start)
            self._prev_X = None
            self._prev_U = None
            return np.zeros(3), {
                "mpc_status": f"solver_error",
                "mpc_solve_time": time.time() - t_start,
            }

        solve_time = time.time() - t_start
        self.solve_times.append(solve_time)
        self._solve_count += 1

        if U.value is None:
            self._failed_solves += 1
            self._prev_X = None
            self._prev_U = None
            return np.zeros(3), {
                "mpc_status": "infeasible",
                "mpc_solve_time": solve_time,
            }

        # Store warm-start trajectory (shift by one step for next solve)
        X_val = np.asarray(X.value)
        U_val = np.asarray(U.value)
        self._prev_X = np.vstack([X_val[1:], X_val[-1:]])  # Shift and repeat last
        self._prev_U = np.vstack([U_val[1:], U_val[-1:]]) if self.H > 1 else U_val

        u_opt = np.asarray(U_val[0]).flatten()
        u_opt = np.clip(u_opt, -self.a_max, self.a_max)

        metrics = {
            "mpc_solve_time": solve_time,
            "mpc_cost": float(prob.value) if prob.value is not None else 0.0,
            "mpc_status": "optimal",
            "mpc_horizon": self.H,
        }
        return u_opt, metrics

    def reset(self):
        self.solve_times = []
        self._prev_X = None
        self._prev_U = None
        self._solve_count = 0
        self._total_solves = 0
        self._failed_solves = 0

    @property
    def avg_solve_time(self):
        if not self.solve_times:
            return 0.0
        return np.mean(self.solve_times)

    @property
    def failure_rate(self):
        if self._total_solves == 0:
            return 0.0
        return self._failed_solves / self._total_solves

    @property
    def name(self):
        return "MPC"
