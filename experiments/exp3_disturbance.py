"""
Experiment 3: Disturbance Rejection
=====================================

Tests robustness against wind disturbance. A cross-wind pushes the UAV
toward obstacles, testing whether the bounded relaxed safety guarantee
holds under external perturbations.

Key questions:
    - Does the controller maintain h(t) ≥ -ε under wind?
    - Is collision still avoided?
    - How does the relaxation δ(x) respond to disturbance-induced conflict?
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt

from dynamics.double_integrator_3d import DoubleIntegrator3D
from simulation.environment_3d import UAV3DEnvironment
from simulation.scenarios import scenario_disturbance
from simulation.runner import run_episode
from controllers.adaptive_qp_3d import AdaptiveQP3D
from visualization.plotter_3d import (
    plot_3d_trajectory,
    plot_theory_diagnostics,
    print_episode_summary,
)


def main():
    print("=" * 60)
    print("  Experiment 3: Disturbance Rejection (Wind)")
    print("=" * 60)

    obstacles, start, goal = scenario_disturbance()

    # Enable wind: cross-wind pushing +Y (toward obstacles at +Y side)
    dynamics = DoubleIntegrator3D(
        dt=0.05, v_max=5.0, a_max=8.0, k_drag=0.1,
        enable_wind=True,
        wind_mean=np.array([0.0, 1.5, 0.0]),  # cross-wind in +Y
        wind_gust_std=0.3,
    )

    env = UAV3DEnvironment(
        dynamics=dynamics, obstacles=obstacles,
        start=start, goal=goal, d_safe=0.5, d_collision=0.0,
        goal_tolerance=0.3, max_steps=1000,
    )

    controller = AdaptiveQP3D(
        goal=goal, delta_max=0.35, k_conflict=2.0,
        p_base=10.0, beta=2.0, alpha1=2.0, alpha2=2.0,
        gamma=2.0, alpha_v=1.0, u_max=8.0,
        safe_margin=0.5, d_safe=0.5, d_collision=0.0,
        smoothness_weight=0.5,
    )

    print(f"\n  Scenario: {len(obstacles)} obstacles with cross-wind disturbance")
    print(f"  Wind: mean={dynamics.wind_mean}, gust_std={dynamics.wind_gust_std}")
    print(f"  ε = δ_max/(α₁·α₂) = {controller.relaxed_safety_bound:.4f}")
    print(f"  Physically safe: {controller.is_physically_safe}")

    traj, metrics, info_history, summary = run_episode(env, controller, verbose=True)

    print_episode_summary("Adaptive 3D + Wind", summary, metrics,
                          epsilon=controller.relaxed_safety_bound,
                          d_safe=env.d_safe, d_collision=env.d_collision)

    # Disturbance-specific analysis
    if "delta" in metrics and len(metrics["delta"]) > 0:
        delta_arr = np.array(metrics["delta"])
        print(f"\n  --- Disturbance Response ---")
        print(f"  Mean δ (relaxation):   {delta_arr.mean():.4f}")
        print(f"  Max δ (relaxation):    {delta_arr.max():.4f}")
        print(f"  Mean control ||u||:    {np.mean(metrics['control_norm']):.4f}")
        print(f"  Max control ||u||:     {np.max(metrics['control_norm']):.4f}")

    fig3d = plt.figure(figsize=(10, 8))
    ax3d = fig3d.add_subplot(111, projection='3d')
    plot_3d_trajectory(ax3d, traj, obstacles, start, goal, d_safe=env.d_safe,
                       title="Disturbance Rejection: Cross-Wind +Y")
    fig3d.tight_layout()

    fig_theory = plot_theory_diagnostics(metrics, epsilon=controller.relaxed_safety_bound)

    plt.show()


if __name__ == "__main__":
    main()
