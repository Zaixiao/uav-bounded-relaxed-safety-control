"""
Experiment 1: 3D Obstacle Navigation
=====================================

Tests the bounded relaxed safety controller in a narrow-passage 3D scenario.
The UAV must navigate between two closely-spaced spherical obstacles.

Goal: Demonstrate that the controller successfully navigates the 3D corridor
while maintaining bounded safety violation.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from dynamics.double_integrator_3d import DoubleIntegrator3D
from simulation.environment_3d import UAV3DEnvironment
from simulation.scenarios import scenario_narrow_passage
from simulation.runner import run_episode
from controllers.adaptive_qp_3d import AdaptiveQP3D
from visualization.plotter_3d import (
    plot_3d_trajectory,
    plot_theory_diagnostics,
    print_episode_summary,
)


def main():
    print("=" * 60)
    print("  Experiment 1: 3D Narrow Passage Navigation")
    print("=" * 60)

    # ---- Setup ----
    obstacles, start, goal = scenario_narrow_passage()
    dynamics = DoubleIntegrator3D(dt=0.05, v_max=5.0, a_max=8.0, k_drag=0.1)
    env = UAV3DEnvironment(
        dynamics=dynamics, obstacles=obstacles,
        start=start, goal=goal, d_safe=0.5, d_collision=0.0,
        goal_tolerance=0.3, max_steps=800,
    )

    # δ_max=0.3, α₁=α₂=2.0 → ε=0.3/4=0.075 < d_safe=0.5 ✓
    controller = AdaptiveQP3D(
        goal=goal, delta_max=0.3, k_conflict=2.0,
        p_base=10.0, beta=2.0, alpha1=2.0, alpha2=2.0,
        gamma=2.0, alpha_v=1.0, u_max=8.0,
        safe_margin=0.5, d_safe=0.5, d_collision=0.0,
        smoothness_weight=0.5,
    )

    print(f"\n  Scenario: {len(obstacles)} obstacles, narrow passage")
    print(f"  ε = δ_max/(α₁·α₂) = {controller.relaxed_safety_bound:.4f}")
    print(f"  Physically safe: {controller.is_physically_safe}")

    # ---- Run ----
    traj, metrics, info_history, summary = run_episode(env, controller, verbose=True)

    # ---- Results ----
    print_episode_summary("Adaptive 3D (Ours)", summary, metrics,
                          epsilon=controller.relaxed_safety_bound,
                          d_safe=env.d_safe, d_collision=env.d_collision)

    # ---- Visualization ----
    fig3d = plt.figure(figsize=(10, 8))
    ax3d = fig3d.add_subplot(111, projection='3d')
    plot_3d_trajectory(ax3d, traj, obstacles, start, goal, d_safe=env.d_safe)
    fig3d.tight_layout()

    fig_theory = plot_theory_diagnostics(metrics, epsilon=controller.relaxed_safety_bound)

    plt.show()


if __name__ == "__main__":
    main()
