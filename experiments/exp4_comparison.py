"""
Experiment 4: Baseline vs Proposed Method Comparison
======================================================

Comprehensive comparison between:
    1. BaselineQP3D:   Standard HOCBF-CLF-QP (strict CBF, no bounded relaxation)
    2. AdaptiveQP3D:   Conflict-aware bounded relaxed safety controller (ours)

Compares trajectory quality, safety metrics, and theory verification
across the high-conflict scenario.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from dynamics.double_integrator_3d import DoubleIntegrator3D
from simulation.environment_3d import UAV3DEnvironment
from simulation.scenarios import scenario_high_conflict
from simulation.runner import run_episode
from controllers.baseline_qp_3d import BaselineQP3D
from controllers.adaptive_qp_3d import AdaptiveQP3D
from visualization.plotter_3d import (
    plot_3d_trajectory,
    plot_theory_diagnostics,
    print_episode_summary,
)


def main():
    print("=" * 60)
    print("  Experiment 4: Baseline vs Bounded Relaxed Safety (Ours)")
    print("=" * 60)

    obstacles, start, goal = scenario_high_conflict()

    # ---- Baseline ----
    dynamics_base = DoubleIntegrator3D(dt=0.05, v_max=5.0, a_max=8.0, k_drag=0.1)
    env_base = UAV3DEnvironment(
        dynamics=dynamics_base, obstacles=obstacles,
        start=start.copy(), goal=goal, d_safe=0.5, d_collision=0.0,
        goal_tolerance=0.3, max_steps=1000,
    )
    baseline = BaselineQP3D(
        goal=goal, alpha1=2.0, alpha2=2.0, gamma=2.0,
        alpha_v=1.0, u_max=8.0, safe_margin=0.5, p_slack=100.0,
    )

    # ---- Adaptive (Ours) ----
    dynamics_adapt = DoubleIntegrator3D(dt=0.05, v_max=5.0, a_max=8.0, k_drag=0.1)
    env_adapt = UAV3DEnvironment(
        dynamics=dynamics_adapt, obstacles=obstacles,
        start=start.copy(), goal=goal, d_safe=0.5, d_collision=0.0,
        goal_tolerance=0.3, max_steps=1000,
    )
    adaptive = AdaptiveQP3D(
        goal=goal, delta_max=0.4, k_conflict=2.0,
        p_base=10.0, beta=2.0, alpha1=2.0, alpha2=2.0,
        gamma=2.0, alpha_v=1.0, u_max=8.0,
        safe_margin=0.5, d_safe=0.5, d_collision=0.0,
        smoothness_weight=0.3,
    )

    print(f"\n  Our method: ε = {adaptive.relaxed_safety_bound:.4f}, "
          f"physically safe = {adaptive.is_physically_safe}")

    # ---- Run both ----
    print("\n  Running BASELINE (standard HOCBF-QP)...")
    traj_base, metrics_base, info_base, summary_base = run_episode(
        env_base, baseline, verbose=True
    )

    print("\n  Running ADAPTIVE (bounded relaxed safety — OURS)...")
    traj_adapt, metrics_adapt, info_adapt, summary_adapt = run_episode(
        env_adapt, adaptive, verbose=True
    )

    # ---- Comparison summary ----
    print("\n" + "=" * 60)
    print("  COMPARISON SUMMARY")
    print("=" * 60)
    print(f"  {'Metric':<30} {'Baseline':>12} {'Adaptive':>12}")
    print(f"  {'-'*30} {'-'*12} {'-'*12}")
    print(f"  {'Goal reached':<30} {str(summary_base['goal_reached']):>12} {str(summary_adapt['goal_reached']):>12}")
    print(f"  {'Path length [m]':<30} {summary_base['path_length']:>12.3f} {summary_adapt['path_length']:>12.3f}")
    print(f"  {'Total steps':<30} {summary_base['total_steps']:>12} {summary_adapt['total_steps']:>12}")
    print(f"  {'Collision count':<30} {summary_base['collision_count']:>12} {summary_adapt['collision_count']:>12}")
    print(f"  {'Min obstacle dist [m]':<30} {summary_base['min_obstacle_distance']:>12.3f} {summary_adapt['min_obstacle_distance']:>12.3f}")

    # ---- 3D Trajectory Comparison ----
    fig3d = plt.figure(figsize=(16, 6))

    ax1 = fig3d.add_subplot(121, projection='3d')
    plot_3d_trajectory(ax1, traj_base, obstacles, start, goal, d_safe=env_base.d_safe,
                       title="Baseline: Standard HOCBF-QP")

    ax2 = fig3d.add_subplot(122, projection='3d')
    plot_3d_trajectory(ax2, traj_adapt, obstacles, start, goal, d_safe=env_adapt.d_safe,
                       title="Ours: Bounded Relaxed Safety")

    fig3d.tight_layout()

    # ---- Theory Diagnostics (ours only) ----
    fig_theory = plot_theory_diagnostics(
        metrics_adapt, metrics_base=metrics_base,
        epsilon=adaptive.relaxed_safety_bound,
    )

    plt.show()


if __name__ == "__main__":
    main()
