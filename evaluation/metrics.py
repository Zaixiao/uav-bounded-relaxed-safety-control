"""
Comprehensive Evaluation Metrics
==================================

Five-dimensional evaluation framework for safety-critical UAV control:

    1. SAFETY:       Collision avoidance, barrier satisfaction
    2. PERFORMANCE:  Goal reaching, path efficiency, convergence
    3. SMOOTHNESS:   Control continuity, oscillation
    4. COMPUTATION:  Solve time, real-time suitability
    5. CONFLICT:     Conflict level, penalty adaptation

Each metric is computed per-episode and aggregated across trials.
"""

import numpy as np


class EvaluationMetrics:
    """Compute comprehensive metrics from a single episode."""

    def __init__(self, traj, metrics_history, info_history, summary,
                 solve_times=None, goal=None):
        """
        Parameters
        ----------
        traj : np.ndarray, shape (N, 6) — State trajectory.
        metrics_history : dict of lists — Controller metrics per step.
        info_history : list of dict — Environment info per step.
        summary : dict — Episode summary from runner.
        solve_times : list of float or None — Per-step solve times.
        goal : np.ndarray, shape (3,) — Goal position.
        """
        self.traj = traj
        self.metrics_history = metrics_history
        self.info_history = info_history
        self.summary = summary
        self.solve_times = solve_times or []
        self.goal = goal

    # ==================================================================
    # 1. SAFETY METRICS
    # ==================================================================

    def min_obstacle_distance(self):
        """Minimum distance to any obstacle surface over trajectory."""
        return self.summary.get("min_obstacle_distance", 0.0)

    def collision_count(self):
        """Number of steps with physical collision."""
        return self.summary.get("collision_count", 0)

    def collision_rate(self):
        """Fraction of steps with collision."""
        n = self.summary.get("total_steps", 1)
        return self.collision_count() / max(n, 1)

    def initial_barrier_margin(self):
        """Barrier value at step 0 (before any control action)."""
        h_vals = self.metrics_history.get("barrier_value_min", [])
        if not h_vals:
            return 0.0
        return float(h_vals[0])

    def barrier_violation_magnitude(self, runtime_only=True):
        """
        Maximum barrier violation: max(0, -min h(t)).

        When runtime_only=True (default), excludes t=0 to avoid
        Monte Carlo initial-condition artifacts. Positive values
        indicate the CBF was violated during trajectory execution.
        """
        h_vals = self.metrics_history.get("barrier_value_min", [])
        if runtime_only:
            if len(h_vals) <= 1:
                return 0.0
            h_vals = h_vals[1:]
        if not h_vals:
            return 0.0
        min_h = min(h_vals)
        return max(0.0, -min_h)

    def barrier_violation_duration(self, runtime_only=True):
        """Number of steps where h(t) < 0 (inside safety margin)."""
        h_vals = self.metrics_history.get("barrier_value_min", [])
        if runtime_only:
            if len(h_vals) <= 1:
                return 0
            h_vals = h_vals[1:]
        return sum(1 for h in h_vals if h < 0)

    def relaxed_bound_satisfaction(self, epsilon=0.0):
        """
        Check if empirical barrier satisfies Theorem 1 bound.

        Returns (satisfied, min_h, epsilon).
        """
        h_vals = self.metrics_history.get("barrier_value_min", [])
        if not h_vals or epsilon == 0:
            return True, 0.0, epsilon
        min_h = min(h_vals)
        return min_h >= -epsilon - 1e-6, min_h, epsilon

    # ==================================================================
    # 2. PERFORMANCE METRICS
    # ==================================================================

    def goal_reached(self):
        return self.summary.get("goal_reached", False)

    def final_distance_to_goal(self):
        return self.summary.get("final_distance", 0.0)

    def path_length(self):
        return self.summary.get("path_length", 0.0)

    def convergence_steps(self):
        """
        Number of steps to reach goal.
        Returns NaN if goal was not reached (non-converged trials
        must be excluded from averaging).
        """
        if self.summary.get("goal_reached", False):
            return float(self.summary.get("total_steps", 0))
        return float('nan')

    def path_efficiency(self):
        """
        Straight-line displacement / actual path length.
        Returns NaN if goal was not reached — path efficiency is
        undefined for trajectories that deadlocked or timed out.
        """
        if not self.summary.get("goal_reached", False):
            return float('nan')
        if self.goal is None or len(self.traj) < 2:
            return float('nan')
        straight_line = np.linalg.norm(self.traj[0, :3] - self.traj[-1, :3])
        actual = self.path_length()
        if actual < 1e-6:
            return 1.0
        return min(straight_line / actual, 1.0)

    def control_energy(self):
        """Total control energy: Σ ||u_k||² · dt."""
        u_norms = self.metrics_history.get("control_norm", [])
        if not u_norms:
            return 0.0
        dt = 0.05
        return sum(u**2 for u in u_norms) * dt

    # ==================================================================
    # 3. SMOOTHNESS METRICS
    # ==================================================================

    def control_jerk(self):
        """
        Average control rate-of-change: mean(||u_k - u_{k-1}||).
        Lower = smoother control.
        """
        u_norms = self.metrics_history.get("control_norm", [])
        if len(u_norms) < 2:
            return 0.0
        # Approximate jerk from control norm differences
        diffs = [abs(u_norms[i] - u_norms[i-1]) for i in range(1, len(u_norms))]
        return np.mean(diffs)

    def velocity_oscillation(self):
        """
        Oscillation metric: std of velocity norm / mean of velocity norm.
        Higher = more oscillatory motion.
        """
        v_norms = self.metrics_history.get("velocity_norm", [])
        if not v_norms or np.mean(v_norms) < 1e-6:
            return 0.0
        return np.std(v_norms) / (np.mean(v_norms) + 1e-6)

    def heading_variance(self):
        """
        Heading Variance (HV): mean squared heading change per step.

        theta_t = atan2(v_y(t), v_x(t))
        delta_theta_t = wrap(theta_t - theta_{t-1})  in (-pi, pi]
        HV = (1/(T-1)) * sum_t (delta_theta_t)^2

        Lower HV = smoother directional avoidance, less oscillation.
        Higher HV = heading jitter, oscillatory left-right switching.
        Directly evaluates the tangential circulation bias.
        """
        if self.traj.shape[0] < 2:
            return 0.0
        vx = self.traj[1:, 3]
        vy = self.traj[1:, 4]
        vx_prev = self.traj[:-1, 3]
        vy_prev = self.traj[:-1, 4]
        theta = np.arctan2(vy, vx)
        theta_prev = np.arctan2(vy_prev, vx_prev)
        dtheta = np.arctan2(np.sin(theta - theta_prev),
                           np.cos(theta - theta_prev))
        mask = np.linalg.norm(np.column_stack([vx, vy]), axis=1) > 0.05
        mask &= np.linalg.norm(np.column_stack([vx_prev, vy_prev]), axis=1) > 0.05
        if not np.any(mask):
            return 0.0
        hv = float(np.mean(dtheta[mask] ** 2))
        return hv

    # ==================================================================
    # 4. COMPUTATIONAL METRICS
    # ==================================================================

    def avg_solve_time(self):
        if not self.solve_times:
            return 0.0
        return np.mean(self.solve_times)

    def max_solve_time(self):
        if not self.solve_times:
            return 0.0
        return np.max(self.solve_times)

    def total_solve_time(self):
        return sum(self.solve_times)

    # ==================================================================
    # 5. CONFLICT METRICS
    # ==================================================================

    def avg_conflict_level(self):
        """Mean QP-feasibility conflict metric c(x) over trajectory."""
        c_vals = self.metrics_history.get("conflict_level", [])
        if not c_vals:
            return 0.0
        return np.mean(c_vals)

    def peak_conflict_level(self):
        c_vals = self.metrics_history.get("conflict_level", [])
        if not c_vals:
            return 0.0
        return np.max(c_vals)

    def high_conflict_fraction(self, threshold=1.5):
        """Fraction of time in high-conflict region (c > 1.5)."""
        c_vals = self.metrics_history.get("conflict_level", [])
        if not c_vals:
            return 0.0
        return np.mean([1.0 if c > threshold else 0.0 for c in c_vals])

    def avg_relaxation(self):
        """Average CBF constraint relaxation delta(x)."""
        d_vals = self.metrics_history.get("delta", [])
        if not d_vals:
            return 0.0
        return np.mean(d_vals)

    def avg_adaptive_penalty(self):
        """Average adaptive penalty lambda(c)."""
        lam_vals = self.metrics_history.get("adaptive_penalty", [])
        if not lam_vals:
            return 0.0
        return np.mean(lam_vals)

    # ── New QP-Feasibility Conflict Components ──

    def constraint_violation_magnitude(self):
        """Average QP constraint violation magnitude by nominal control."""
        vals = self.metrics_history.get("constraint_violation_magnitude", [])
        if not vals:
            return 0.0
        return np.mean(vals)

    def qp_active_constraints_avg(self):
        """Average number of binding CBF constraints in QP."""
        vals = self.metrics_history.get("qp_active_constraints", [])
        if not vals:
            return 0.0
        return np.mean(vals)

    def qp_near_infeasible_rate(self):
        """Fraction of steps where QP is near infeasibility."""
        vals = self.metrics_history.get("qp_near_infeasible", [])
        if not vals:
            return 0.0
        return np.mean(vals)

    # ==================================================================
    # Aggregate Summary
    # ==================================================================

    def compute_all(self, epsilon=0.0):
        """Compute all metrics and return as dict."""
        return {
            # Safety
            "min_obs_distance": self.min_obstacle_distance(),
            "collision_count": self.collision_count(),
            "collision_rate": self.collision_rate(),
            "initial_barrier_margin": self.initial_barrier_margin(),
            "barrier_violation": self.barrier_violation_magnitude(runtime_only=True),
            "barrier_violation_steps": self.barrier_violation_duration(runtime_only=True),
            "bound_satisfied": self.relaxed_bound_satisfaction(epsilon)[0],

            # Performance
            "goal_reached": self.goal_reached(),
            "final_distance": self.final_distance_to_goal(),
            "path_length": self.path_length(),
            "path_efficiency": self.path_efficiency(),
            "convergence_steps": self.convergence_steps(),
            "control_energy": self.control_energy(),

            # Smoothness
            "control_jerk": self.control_jerk(),
            "velocity_oscillation": self.velocity_oscillation(),
            "heading_variance": self.heading_variance(),

            # Computation
            "avg_solve_time": self.avg_solve_time(),
            "max_solve_time": self.max_solve_time(),

            # Conflict (QP-Feasibility Based)
            "avg_conflict": self.avg_conflict_level(),
            "peak_conflict": self.peak_conflict_level(),
            "high_conflict_frac": self.high_conflict_fraction(threshold=1.5),
            "avg_relaxation": self.avg_relaxation(),
            "avg_adaptive_penalty": self.avg_adaptive_penalty(),
            # New QP-feasibility diagnostics
            "constraint_violation_magnitude": self.constraint_violation_magnitude(),
            "qp_active_constraints": self.qp_active_constraints_avg(),
            "qp_near_infeasible": self.qp_near_infeasible_rate(),
        }
