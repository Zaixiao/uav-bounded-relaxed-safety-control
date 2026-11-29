"""
Parameter Sensitivity Analysis — Continuous Metrics
=====================================================

Uses continuous trajectory-level metrics (not binary success/failure) to
measure parameter influence. This avoids the degeneracy where all parameter
values achieve 100% success and 0 collisions.

Metrics analyzed:
    - control_energy:     mean(||u||^2) along trajectory
    - control_smoothness: mean(||u_k - u_{k-1}||^2)
    - avg_conflict:       mean conflict level
    - peak_conflict:      max conflict level
    - path_efficiency:    direct_distance / path_length
    - min_obs_distance:   minimum distance to any obstacle
    - convergence_steps:  steps to reach goal
    - avg_velocity:       mean velocity magnitude
    - avg_relaxation:     mean CBF relaxation delta

Outputs:
    - Sensitivity curves (metric vs parameter value)
    - Heatmaps (2-parameter interactions)
    - Sensitivity ranking (normalized influence scores)
"""

import numpy as np
import time

from dynamics.double_integrator_3d import DoubleIntegrator3D
from simulation.environment_3d import UAV3DEnvironment
from controllers.adaptive_qp_wrapper import AdaptiveQPController


# Continuous metrics to track
CONTINUOUS_METRICS = [
    "control_energy",
    "control_smoothness",
    "avg_conflict",
    "peak_conflict",
    "path_efficiency",
    "min_obs_distance",
    "convergence_steps",
    "avg_velocity",
    "avg_relaxation",
]


def _run_trial_and_collect(controller, env, obstacles, max_steps=600):
    """Run a single trial and collect continuous metrics."""
    obs_state = env.reset()
    u_history = []
    conflict_history = []
    relaxation_history = []
    velocity_history = []
    info_history = []
    pos_history = [env.get_true_state()[:3].copy()]

    for step in range(max_steps):
        obs_state = env.get_observation()
        current_obstacles = _update_dynamic(obstacles, env.dynamics.dt)
        u, ctrl_metrics = controller.compute_control(obs_state, current_obstacles)
        u_history.append(u.copy())

        conflict_history.append(ctrl_metrics.get("conflict_level", 0.0))
        relaxation_history.append(ctrl_metrics.get("delta", 0.0))
        velocity_history.append(np.linalg.norm(obs_state[3:6]))

        _, info = env.step(u)
        info_history.append(info)
        pos_history.append(env.get_true_state()[:3].copy())

        if env.is_done():
            break

    u_arr = np.array(u_history)
    n = len(u_arr)

    # Control energy: mean(||u||^2)
    control_energy = float(np.mean(np.sum(u_arr**2, axis=1))) if n > 0 else 0.0

    # Control smoothness: mean(||u_k - u_{k-1}||^2)
    if n > 1:
        du = np.diff(u_arr, axis=0)
        control_smoothness = float(np.mean(np.sum(du**2, axis=1)))
    else:
        control_smoothness = 0.0

    # Conflict metrics
    avg_conflict = float(np.mean(conflict_history)) if conflict_history else 0.0
    peak_conflict = float(np.max(conflict_history)) if conflict_history else 0.0

    # Path efficiency
    path_length = 0.0
    for i in range(1, len(pos_history)):
        path_length += np.linalg.norm(pos_history[i] - pos_history[i-1])
    direct_dist = np.linalg.norm(env.goal - env.start[:3])
    path_efficiency = direct_dist / path_length if path_length > 1e-6 else 0.0

    # Min obstacle distance
    min_obs_dist = min((h.get("min_obstacle_distance", 999.0) for h in info_history),
                       default=999.0)

    # Velocity
    avg_velocity = float(np.mean(velocity_history)) if velocity_history else 0.0

    # Relaxation
    avg_relaxation = float(np.mean(relaxation_history)) if relaxation_history else 0.0

    return {
        "control_energy": control_energy,
        "control_smoothness": control_smoothness,
        "avg_conflict": avg_conflict,
        "peak_conflict": peak_conflict,
        "path_efficiency": path_efficiency,
        "min_obs_distance": min_obs_dist,
        "convergence_steps": float(n),
        "avg_velocity": avg_velocity,
        "avg_relaxation": avg_relaxation,
        # Keep binary for reference
        "goal_reached": float(env.goal_reached),
        "collision_count": float(env.collision_count),
    }


def sensitivity_sweep_1d(param_name, param_values, base_kwargs,
                          obstacles, start, goal, n_trials=3):
    """One-dimensional sensitivity sweep using continuous metrics."""
    sweep_results = {}

    for p_val in param_values:
        kwargs = dict(base_kwargs)
        kwargs[param_name] = p_val

        all_metrics = []
        for trial in range(n_trials):
            np.random.seed(trial * 42 + hash(param_name) % 1000)

            dynamics = DoubleIntegrator3D(dt=0.05, v_max=5.0, a_max=8.0, k_drag=0.1)
            env = UAV3DEnvironment(
                dynamics=dynamics, obstacles=obstacles,
                start=start.copy(), goal=goal.copy(),
                d_safe=0.25, d_collision=0.0,
                goal_tolerance=0.3, max_steps=600,
            )

            controller = AdaptiveQPController(goal=goal, **kwargs)
            controller.reset()
            trial_metrics = _run_trial_and_collect(controller, env, obstacles)
            all_metrics.append(trial_metrics)

        # Average across trials
        avg_metrics = {}
        for key in all_metrics[0]:
            avg_metrics[key] = float(np.mean([m[key] for m in all_metrics]))
            avg_metrics[f"{key}_std"] = float(np.std([m[key] for m in all_metrics]))
        sweep_results[p_val] = avg_metrics

    return sweep_results


def sensitivity_heatmap_2d(param_x, values_x, param_y, values_y,
                             base_kwargs, obstacles, start, goal,
                             metric="min_obs_distance"):
    """Two-dimensional sensitivity heatmap using a continuous metric."""
    heatmap = np.zeros((len(values_y), len(values_x)))
    success_map = np.zeros((len(values_y), len(values_x)))

    for i, vy in enumerate(values_y):
        for j, vx in enumerate(values_x):
            kwargs = dict(base_kwargs)
            kwargs[param_x] = vx
            kwargs[param_y] = vy

            metrics_list = []
            for trial in range(2):
                np.random.seed(trial * 42 + i * 100 + j)
                dynamics = DoubleIntegrator3D(dt=0.05, v_max=5.0, a_max=8.0, k_drag=0.1)
                env = UAV3DEnvironment(
                    dynamics=dynamics, obstacles=obstacles,
                    start=start.copy(), goal=goal.copy(),
                    d_safe=0.25, d_collision=0.0,
                    goal_tolerance=0.3, max_steps=400,
                )
                controller = AdaptiveQPController(goal=goal, **kwargs)
                controller.reset()
                tm = _run_trial_and_collect(controller, env, obstacles)
                metrics_list.append(tm)

            heatmap[i, j] = np.mean([m[metric] for m in metrics_list])
            success_map[i, j] = np.mean([m["goal_reached"] for m in metrics_list])

    return heatmap, success_map, values_x, values_y


def compute_sensitivity_ranking(sweep_results_1d, metric_keys=None):
    """
    Rank parameters by normalized sensitivity across continuous metrics.

    Sensitivity = (max - min) / mean across parameter range.
    Higher value → parameter has stronger influence on that metric.

    Returns {param→metric: sensitivity_score} sorted by score descending.
    """
    if metric_keys is None:
        metric_keys = CONTINUOUS_METRICS

    rankings = {}
    for param_name, results in sweep_results_1d.items():
        for metric_key in metric_keys:
            values = np.array([r.get(metric_key, 0.0) for r in results.values()])
            mean_val = np.mean(np.abs(values))
            if len(values) > 1 and mean_val > 1e-8:
                sensitivity = (np.max(values) - np.min(values)) / mean_val
                rankings[f"{param_name} -> {metric_key}"] = float(sensitivity)

    return dict(sorted(rankings.items(), key=lambda x: -x[1]))


# ==============================================================================
# Helpers
# ==============================================================================

def _update_dynamic(obstacles, dt):
    updated = []
    for obs in obstacles:
        o = dict(obs)
        if o.get("dynamic", False):
            vel = np.asarray(o.get("velocity", np.zeros(3)), dtype=float)
            o["pos"] = np.asarray(o["pos"], dtype=float) + vel * dt
        updated.append(o)
    return updated
