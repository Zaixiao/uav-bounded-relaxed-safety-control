"""
Episode Runner — Execute and Log UAV Safety-Critical Control
==============================================================

Runs a full episode with a given controller and environment,
collecting trajectory data and theory verification metrics.
"""

import numpy as np


def run_episode(env, controller, verbose=False):
    """
    Run a single episode.

    Parameters
    ----------
    env : UAV3DEnvironment
        Simulation environment.

    controller : BaselineQP3D or AdaptiveQP3D
        QP-based safety-critical controller.

    verbose : bool
        Print per-step diagnostics.

    Returns
    -------
    traj : np.ndarray, shape (N, 6)
        State trajectory [px, py, pz, vx, vy, vz] for each step.

    metrics_history : dict of lists
        All theory verification metrics accumulated over time.

    info_history : list of dict
        Environment info at each step.

    summary : dict
        Episode summary statistics.
    """
    obs = env.reset()
    controller.reset_log()

    traj = [env.get_true_state().copy()]
    info_history = []

    for step in range(env.max_steps):
        # Get observation (may be noisy)
        obs = env.get_observation()

        # Controller solve
        u, controller_metrics = controller.solve(obs, env.get_obstacles())

        # Step environment
        _, info = env.step(u)
        info_history.append(info)

        # Record true state
        traj.append(env.get_true_state().copy())

        if verbose and step % 50 == 0:
            p = env.dynamics.get_position(env.state)
            v = env.dynamics.get_velocity(env.state)
            print(f"  step {step:4d}: pos=({p[0]:5.2f},{p[1]:5.2f},{p[2]:5.2f}) "
                  f"vel=({np.linalg.norm(v):5.2f}) "
                  f"d_goal={info['distance_to_goal']:.3f} "
                  f"d_obs={info['min_obstacle_distance']:.3f} "
                  f"collision={info['collision']}")

        if env.is_done():
            break

    # Collect metrics from controller log
    metrics_history = {key: list(val) for key, val in controller.theory_log.items()}

    # Episode summary
    traj_arr = np.array(traj)
    summary = {
        "total_steps": env.step_count,
        "goal_reached": env.goal_reached,
        "collision_count": env.collision_count,
        "path_length": _compute_path_length(traj_arr),
        "final_distance": info_history[-1]["distance_to_goal"] if info_history else 0.0,
        "min_obstacle_distance": min(h["min_obstacle_distance"] for h in info_history) if info_history else 0.0,
    }

    return traj_arr, metrics_history, info_history, summary


def _compute_path_length(traj):
    """Compute total path length from trajectory."""
    length = 0.0
    for i in range(1, len(traj)):
        dp = traj[i, :3] - traj[i - 1, :3]
        length += np.linalg.norm(dp)
    return length
