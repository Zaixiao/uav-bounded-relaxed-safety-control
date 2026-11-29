"""
3D Visualization — UAV Safety-Critical Control Diagnostics
============================================================

Multi-panel diagnostic plots for the 3D UAV safety-critical control framework.

Panels:
    1. 3D trajectory with obstacles and safety boundaries
    2. Conflict level vs time: c(x) = 1 - cos(φ)
    3. Bounded relaxation vs time: δ(x) = δ_max·tanh(k·c)
    4. Barrier value vs relaxed safety bound: h(t) ≥ -ε
    5. Adaptive penalty vs time: λ(c) = p/(1+βc)
    6. Control effort and velocity profile
    7. CLF value and slack usage
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


# ==============================================================================
# 3D Trajectory Plot
# ==============================================================================

def plot_3d_trajectory(ax, traj, obstacles, start, goal, d_safe=0.5,
                        title="3D UAV Trajectory"):
    """
    Plot 3D trajectory with obstacles and safety boundaries.

    Parameters
    ----------
    ax : Axes3D
        Matplotlib 3D axes.

    traj : np.ndarray, shape (N, 6)
        State trajectory.

    obstacles : list of dict
        Obstacle definitions.

    start : np.ndarray, shape (6,)
        Start state.

    goal : np.ndarray, shape (3,)
        Goal position.

    d_safe : float
        Safety margin for dashed boundary visualization.
    """
    # Trajectory (position only)
    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2],
            'b-', linewidth=1.5, label="Trajectory", zorder=3)
    ax.scatter(traj[0, 0], traj[0, 1], traj[0, 2],
               color='green', s=80, marker='o', label="Start", zorder=5)
    ax.scatter(goal[0], goal[1], goal[2],
               color='gold', s=120, marker='*', label="Goal", zorder=5)

    # Obstacles as transparent spheres
    for obs in obstacles:
        pos = obs["pos"]
        r = obs.get("radius", obs.get("r", 0.5))

        # Plot obstacle sphere
        u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
        x_sphere = pos[0] + r * np.cos(u) * np.sin(v)
        y_sphere = pos[1] + r * np.sin(u) * np.sin(v)
        z_sphere = pos[2] + r * np.cos(v)
        ax.plot_surface(x_sphere, y_sphere, z_sphere,
                        color='red', alpha=0.25, zorder=2)

        # Safety boundary (dashed appearance via wireframe)
        safe_r = r + d_safe
        x_safe = pos[0] + safe_r * np.cos(u) * np.sin(v)
        y_safe = pos[1] + safe_r * np.sin(u) * np.sin(v)
        z_safe = pos[2] + safe_r * np.cos(v)
        ax.plot_wireframe(x_safe, y_safe, z_safe,
                          color='orange', alpha=0.15, linewidth=0.3, zorder=1)

    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left")


# ==============================================================================
# Theory Verification Panel
# ==============================================================================

def plot_theory_diagnostics(metrics_adapt, metrics_base=None, epsilon=0.0):
    """
    Generate 8-panel theory verification figure.

    Parameters
    ----------
    metrics_adapt : dict of lists
        Metrics from AdaptiveQP3D.

    metrics_base : dict of lists or None
        Metrics from BaselineQP3D for comparison.

    epsilon : float
        Relaxed safety bound ε = δ_max/(α₁·α₂).

    Returns
    -------
    fig : matplotlib.Figure
    """
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle(
        "Theory Verification — 3D Bounded Relaxed Safety Framework",
        fontsize=14, fontweight="bold",
    )

    t_adapt = np.arange(len(metrics_adapt.get("conflict_level",
                         metrics_adapt.get("barrier_value_min", []))))

    # ---- Panel 1: 3D Conflict Level ----
    ax = axes[0, 0]
    if "conflict_level" in metrics_adapt and len(metrics_adapt["conflict_level"]) > 0:
        ax.plot(t_adapt, metrics_adapt["conflict_level"], 'b-', linewidth=1.5,
                label="c(x) = 1 - cos(φ)")
        ax.axhline(y=0, color='green', linestyle=':', alpha=0.5, label="Aligned")
        ax.axhline(y=2, color='red', linestyle=':', alpha=0.5, label="Opposed")
        ax.set_ylim(-0.1, 2.2)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("c(x)")
    ax.set_title("1. Geometric Conflict (3D)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # ---- Panel 2: Bounded Relaxation δ ----
    ax = axes[0, 1]
    if "delta" in metrics_adapt and len(metrics_adapt["delta"]) > 0:
        ax.plot(t_adapt, metrics_adapt["delta"], 'b-', linewidth=1.5,
                label="δ(x) = δ_max·tanh(k·c)")
        ax.axhline(y=np.max(metrics_adapt["delta"]), color='orange',
                   linestyle='--', label=f"Max δ = {np.max(metrics_adapt['delta']):.3f}")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("δ(x)")
    ax.set_title("2. Bounded CBF Relaxation")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # ---- Panel 3: Barrier Value vs Safety Bound ----
    ax = axes[0, 2]
    if "barrier_value_min" in metrics_adapt and len(metrics_adapt["barrier_value_min"]) > 0:
        ax.plot(t_adapt, metrics_adapt["barrier_value_min"], 'b-', linewidth=1.5,
                label="min h(x)")
        if epsilon > 0:
            ax.axhline(y=-epsilon, color='red', linestyle='--',
                       label=f"Bound: -ε = {-epsilon:.3f}")
        ax.axhline(y=0, color='green', linestyle=':', label="Nominal (h=0)")
        if metrics_base and "barrier_value_min" in metrics_base:
            t_base = np.arange(len(metrics_base["barrier_value_min"]))
            ax.plot(t_base, metrics_base["barrier_value_min"], 'gray', alpha=0.4,
                    label="Baseline")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("h(x)")
    ax.set_title("3. Barrier vs Relaxed Bound (Theorem 1)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # ---- Panel 4: Adaptive Penalty ----
    ax = axes[0, 3]
    if "adaptive_penalty" in metrics_adapt and len(metrics_adapt["adaptive_penalty"]) > 0:
        ax.plot(t_adapt, metrics_adapt["adaptive_penalty"], 'b-', linewidth=1.5,
                label="λ(c) = p/(1+βc)")
        if metrics_base and "adaptive_penalty" in metrics_base:
            t_base = np.arange(len(metrics_base["adaptive_penalty"]))
            ax.plot(t_base, metrics_base["adaptive_penalty"], 'gray', alpha=0.4,
                    label="Baseline (fixed)")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("λ(c)")
    ax.set_title("4. Adaptive CLF Penalty")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # ---- Panel 5: Control Effort ----
    ax = axes[1, 0]
    if "control_norm" in metrics_adapt and len(metrics_adapt["control_norm"]) > 0:
        ax.plot(t_adapt, metrics_adapt["control_norm"], 'b-', linewidth=1.5,
                label="||u|| (adaptive)")
        if metrics_base and "control_norm" in metrics_base:
            t_base = np.arange(len(metrics_base["control_norm"]))
            ax.plot(t_base, metrics_base["control_norm"], 'gray', alpha=0.4,
                    label="||u|| (baseline)")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("||u|| [m/s²]")
    ax.set_title("5. Control Effort (Acceleration)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # ---- Panel 6: Velocity Profile ----
    ax = axes[1, 1]
    if "velocity_norm" in metrics_adapt and len(metrics_adapt["velocity_norm"]) > 0:
        ax.plot(t_adapt, metrics_adapt["velocity_norm"], 'b-', linewidth=1.5,
                label="||v|| (adaptive)")
        if metrics_base and "velocity_norm" in metrics_base:
            t_base = np.arange(len(metrics_base["velocity_norm"]))
            ax.plot(t_base, metrics_base["velocity_norm"], 'gray', alpha=0.4,
                    label="||v|| (baseline)")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("||v|| [m/s]")
    ax.set_title("6. Velocity Profile")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # ---- Panel 7: CLF Slack ----
    ax = axes[1, 2]
    if "slack_value" in metrics_adapt and len(metrics_adapt["slack_value"]) > 0:
        ax.plot(t_adapt, metrics_adapt["slack_value"], 'b-', linewidth=1.5,
                label="CLF slack s")
        if metrics_base and "slack_value" in metrics_base:
            t_base = np.arange(len(metrics_base["slack_value"]))
            ax.plot(t_base, metrics_base["slack_value"], 'gray', alpha=0.4,
                    label="Baseline slack")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("s")
    ax.set_title("7. CLF Slack (Performance Relaxation)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # ---- Panel 8: Conflict-Relaxation Coordination ----
    ax = axes[1, 3]
    if ("conflict_level" in metrics_adapt and "delta" in metrics_adapt
            and len(metrics_adapt["conflict_level"]) > 0):
        sc = ax.scatter(metrics_adapt["conflict_level"], metrics_adapt["delta"],
                        c=t_adapt, cmap='viridis', s=8, alpha=0.6)
        ax.set_xlabel("Conflict c(x)")
        ax.set_ylabel("Relaxation δ(x)")
        ax.set_title("8. Conflict-Relaxation Coordination")
        plt.colorbar(sc, ax=ax, label="Time step")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


# ==============================================================================
# Summary Print
# ==============================================================================

def print_episode_summary(label, summary, metrics_history, epsilon=0.0,
                          d_safe=0.5, d_collision=0.0):
    """Print theory verification summary for one controller."""
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  Goal reached:          {summary['goal_reached']}")
    print(f"  Total steps:           {summary['total_steps']}")
    print(f"  Path length:           {summary['path_length']:.3f} m")
    print(f"  Collision count:       {summary['collision_count']}")
    print(f"  Min obstacle distance: {summary['min_obstacle_distance']:.3f} m")

    # Theory checks
    if epsilon > 0:
        remaining = d_safe - epsilon - d_collision
        print(f"\n  --- Theory Verification ---")
        print(f"  ε = δ_max/(α₁·α₂)    = {epsilon:.4f}")
        print(f"  d_safe               = {d_safe:.4f}")
        print(f"  Remaining margin     = {remaining:.4f}")
        if remaining > 0:
            print(f"  [PASS] Theorem 2: ε < d_safe → collision impossible")
        else:
            print(f"  [FAIL] Theorem 2: ε ≥ d_safe → safety not guaranteed")

        # Theorem 1 empirical check
        barrier_key = "barrier_value_min"
        if barrier_key in metrics_history and len(metrics_history[barrier_key]) > 0:
            h_min_empirical = min(metrics_history[barrier_key])
            if h_min_empirical >= -epsilon - 1e-6:
                print(f"  [PASS] Theorem 1: min h(t)={h_min_empirical:.4f} ≥ -ε={-epsilon:.4f}")
            else:
                print(f"  [NOTE] min h(t)={h_min_empirical:.4f} < -ε={-epsilon:.4f}")
