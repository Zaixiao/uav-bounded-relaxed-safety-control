"""
Experiment 2: High-Conflict Scenario
======================================

Goal lies directly behind a large central obstacle, creating maximum geometric
conflict (c ≈ 2). This stress-tests the conflict-aware coordination mechanism.

Key questions:
    - Does the controller detect the high conflict?
    - Does δ(x) approach δ_max when c ≈ 2?
    - Does λ(c) decrease, allowing CBF to dominate?
    - Is the barrier violation bounded by ε?
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt

from dynamics.double_integrator_3d import DoubleIntegrator3D
from simulation.environment_3d import UAV3DEnvironment
from simulation.scenarios import scenario_high_conflict
from simulation.runner import run_episode
from controllers.adaptive_qp_3d import AdaptiveQP3D
from visualization.plotter_3d import (
    plot_3d_trajectory,
    plot_theory_diagnostics,
    print_episode_summary,
)


def main():
    print("=" * 60)
    print("  Experiment 2: High-Conflict (Goal Behind Obstacle)")
    print("=" * 60)

    obstacles, start, goal = scenario_high_conflict()
    dynamics = DoubleIntegrator3D(dt=0.05, v_max=5.0, a_max=8.0, k_drag=0.1)
    env = UAV3DEnvironment(
        dynamics=dynamics, obstacles=obstacles,
        start=start, goal=goal, d_safe=0.5, d_collision=0.0,
        goal_tolerance=0.3, max_steps=1000,
    )

    # Slightly higher δ_max for the high-conflict case
    # Still: ε = 0.4/4 = 0.10 < 0.5 ✓
    controller = AdaptiveQP3D(
        goal=goal, delta_max=0.4, k_conflict=2.0,
        p_base=10.0, beta=2.0, alpha1=2.0, alpha2=2.0,
        gamma=2.0, alpha_v=1.0, u_max=8.0,
        safe_margin=0.5, d_safe=0.5, d_collision=0.0,
        smoothness_weight=0.3,
    )

    print(f"\n  Scenario: {len(obstacles)} obstacles, goal behind large sphere")
    print(f"  ε = δ_max/(α₁·α₂) = {controller.relaxed_safety_bound:.4f}")
    print(f"  Physically safe: {controller.is_physically_safe}")
    print(f"  Expected: HIGH conflict (c ≈ 2) throughout trajectory")

    traj, metrics, info_history, summary = run_episode(env, controller, verbose=True)

    print_episode_summary("Adaptive 3D (Ours)", summary, metrics,
                          epsilon=controller.relaxed_safety_bound,
                          d_safe=env.d_safe, d_collision=env.d_collision)

    # Additional high-conflict specific analysis
    if "conflict_level" in metrics and len(metrics["conflict_level"]) > 0:
        c_arr = np.array(metrics["conflict_level"])
        high_conflict_frac = np.mean(c_arr > 1.0)
        print(f"\n  --- Conflict Analysis ---")
        print(f"  Mean conflict:         {c_arr.mean():.4f}")
        print(f"  Max conflict:          {c_arr.max():.4f}")
        print(f"  Fraction c > 1.0:      {high_conflict_frac:.2%}")
        print(f"  Mean adaptive penalty:  {np.mean(metrics['adaptive_penalty']):.4f}")

    fig3d = plt.figure(figsize=(10, 8))
    ax3d = fig3d.add_subplot(111, projection='3d')
    plot_3d_trajectory(ax3d, traj, obstacles, start, goal, d_safe=env.d_safe,
                       title="High-Conflict: Goal Behind Obstacle")
    fig3d.tight_layout()

    fig_theory = plot_theory_diagnostics(metrics, epsilon=controller.relaxed_safety_bound)

    plt.show()


if __name__ == "__main__":
    main()
