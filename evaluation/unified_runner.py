"""
Unified Experiment Runner — Multi-Method, Multi-Scenario, Multi-Trial
======================================================================

Runs all controllers on all scenarios for multiple trials, collecting
comprehensive evaluation metrics for statistical comparison.

Architecture
------------
    For each (scenario, method, trial):
        1. Create environment with scenario obstacles
        2. Create controller instance
        3. Run episode with unified interface
        4. Compute all evaluation metrics
        5. Aggregate across trials with statistics

This ensures FAIR comparison: every method sees identical initial conditions,
dynamics parameters, and obstacle configurations per trial.
"""

import numpy as np
import time
import copy

from dynamics.double_integrator_3d import DoubleIntegrator3D
from simulation.environment_3d import UAV3DEnvironment
from evaluation.metrics import EvaluationMetrics


# ==============================================================================
# Trial Runner
# ==============================================================================

def run_single_trial(env_class, env_kwargs, controller, max_steps=800):
    """
    Run a single episode and return evaluation metrics.

    Parameters
    ----------
    env_class : type — UAV3DEnvironment or similar.
    env_kwargs : dict — Keyword args for environment constructor.
    controller : BaseController — Must implement compute_control(x, obstacles).
    max_steps : int

    Returns
    -------
    eval_metrics : EvaluationMetrics
    traj : np.ndarray
    metrics_history : dict
    info_history : list
    summary : dict
    """
    env = env_class(**env_kwargs)
    controller.reset()
    env.reset()

    traj = [env.get_true_state().copy()]
    metrics_history_all = {key: [] for key in [
        "control_norm", "velocity_norm", "barrier_value_min",
        "conflict_level", "delta", "adaptive_penalty",
        "slack_value", "clf_value", "cbf_relaxation_total",
        # Constraint-violation conflict components
        "conflict_violation", "conflict_margin", "n_violated_constraints",
        "qp_active_constraints", "qp_total_slack", "qp_near_infeasible",
        "constraint_violation_magnitude",
    ]}
    info_history = []
    solve_times = []

    for step in range(max_steps):
        obs_state = env.get_observation()
        obstacles = env.get_obstacles()

        # Update dynamic obstacles
        obstacles = _update_dynamic_obstacles(obstacles, env.dynamics.dt)

        # Controller compute
        t_start = time.time()
        u, ctrl_metrics = controller.compute_control(obs_state, obstacles)
        solve_time = time.time() - t_start
        solve_times.append(solve_time)

        # Record metrics
        for key in metrics_history_all:
            metrics_history_all[key].append(ctrl_metrics.get(key, 0.0))

        # Step environment
        _, info = env.step(u)
        info_history.append(info)
        traj.append(env.get_true_state().copy())

        if env.is_done():
            break

    traj_arr = np.array(traj)
    summary = {
        "total_steps": env.step_count,
        "goal_reached": env.goal_reached,
        "collision_count": env.collision_count,
        "path_length": _compute_path_length(traj_arr),
        "final_distance": (info_history[-1]["distance_to_goal"]
                           if info_history else np.linalg.norm(env.dynamics.get_position(env.state) - env.goal)),
        "min_obstacle_distance": (min(h["min_obstacle_distance"] for h in info_history)
                                  if info_history else 0.0),
    }

    eval_metrics = EvaluationMetrics(
        traj=traj_arr,
        metrics_history=metrics_history_all,
        info_history=info_history,
        summary=summary,
        solve_times=solve_times,
        goal=env.goal,
    )

    return eval_metrics, traj_arr, metrics_history_all, info_history, summary


# ==============================================================================
# Multi-Trial Runner
# ==============================================================================

def run_trials(controller_factory, scenario_fn, n_trials=10,
               scenario_has_dynamic=False, scenario_has_wind=False,
               wind_mean=None, max_steps=800):
    """
    Run multiple trials of one controller on one scenario.

    Parameters
    ----------
    controller_factory : callable
        Function (goal) → controller instance.

    scenario_fn : callable
        Returns (obstacles, start, goal).

    n_trials : int
        Number of independent trials.

    scenario_has_dynamic : bool
        Whether scenario includes moving obstacles.

    scenario_has_wind : bool
        Whether to enable wind disturbance.

    wind_mean : np.ndarray or None
        Wind mean velocity for disturbance scenarios.

    max_steps : int

    Returns
    -------
    all_eval_metrics : list of EvaluationMetrics
    trial_summaries : list of dict
    """
    all_eval_metrics = []
    trial_summaries = []

    for trial in range(n_trials):
        # Set random seed for reproducibility per trial
        np.random.seed(trial * 42 + 123)

        obstacles, start, goal = scenario_fn()

        # Dynamics
        dynamics = DoubleIntegrator3D(
            dt=0.05, v_max=5.0, a_max=8.0, k_drag=0.1,
            enable_wind=scenario_has_wind,
            wind_mean=wind_mean if wind_mean is not None else np.array([0.0, 1.5, 0.0]),
            wind_gust_std=0.3 if scenario_has_wind else 0.0,
            enable_noise=scenario_has_wind,
            pos_noise_std=0.02 if scenario_has_wind else 0.0,
            vel_noise_std=0.05 if scenario_has_wind else 0.0,
        )

        env_kwargs = dict(
            dynamics=dynamics,
            obstacles=copy.deepcopy(obstacles),
            start=start.copy(),
            goal=goal.copy(),
            d_safe=0.5,
            d_collision=0.0,
            goal_tolerance=0.3,
            max_steps=max_steps,
        )

        # Create controller
        controller = controller_factory(goal)

        # Run trial
        eval_metrics, traj, metrics_hist, info_hist, summary = run_single_trial(
            UAV3DEnvironment, env_kwargs, controller, max_steps=max_steps
        )

        all_eval_metrics.append(eval_metrics)
        trial_summaries.append(summary)

    return all_eval_metrics, trial_summaries


# ==============================================================================
# Helpers
# ==============================================================================

def _update_dynamic_obstacles(obstacles, dt):
    """Update positions of dynamic obstacles."""
    updated = []
    for obs in obstacles:
        obs_copy = dict(obs)
        if obs_copy.get("dynamic", False):
            vel = np.asarray(obs_copy.get("velocity", np.zeros(3)), dtype=float)
            obs_copy["pos"] = np.asarray(obs_copy["pos"], dtype=float) + vel * dt
        updated.append(obs_copy)
    return updated


def _compute_path_length(traj):
    length = 0.0
    for i in range(1, len(traj)):
        dp = traj[i, :3] - traj[i - 1, :3]
        length += np.linalg.norm(dp)
    return length
