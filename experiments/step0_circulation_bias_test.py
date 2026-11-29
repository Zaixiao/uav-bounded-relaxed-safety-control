"""
Step 0 — Circulation Bias Test (HARD STOP if no directional separation)

Tests multiple fork spacings to find the threshold where the drone can pass
through the first fork layer. Then verifies circulation directional bias.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from dynamics.double_integrator_3d import DoubleIntegrator3D
from simulation.environment_3d import UAV3DEnvironment
from controllers.adaptive_qp_wrapper import AdaptiveQPController


def run_single_test(y_spacing, label=""):
    """Run a single deterministic test with fork obstacles at y=+/-y_spacing."""
    obstacles = []
    for x_pos in [1.5, 3.0, 4.5, 6.0]:
        obstacles.append(
            {"pos": np.array([x_pos, y_spacing, 0.0]), "radius": 0.55, "type": "sphere"})
        obstacles.append(
            {"pos": np.array([x_pos, -y_spacing, 0.0]), "radius": 0.55, "type": "sphere"})

    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([8.0, 0.0, 0.0])

    np.random.seed(42)
    dynamics = DoubleIntegrator3D(dt=0.05, v_max=5.0, a_max=8.0, k_drag=0.1)
    env = UAV3DEnvironment(
        dynamics=dynamics, obstacles=obstacles,
        start=start.copy(), goal=goal.copy(),
        d_safe=0.25, d_collision=0.0,
        goal_tolerance=0.3, max_steps=2000,
    )

    controller = AdaptiveQPController(
        goal=goal,
        delta_max=0.4, k_conflict=2.0, p_base=10.0, beta=2.0,
        alpha1=2.0, alpha2=2.0, gamma=2.0, alpha_v=1.0, u_max=8.0,
        safe_margin=0.25, d_safe=0.25, d_collision=0.0, smoothness_weight=0.3,
        k_p=1.0, k_d=2.0, k_circ=3.0,
        enable_relaxation=True, enable_conflict_aware=True,
        enable_circulation=True, enable_smoothness=True,
    )
    controller.reset()
    env.reset()

    for step in range(2000):
        obs_state = env.get_observation()
        current_obs = [dict(o) for o in obstacles]
        u, ctrl_metrics = controller.compute_control(obs_state, current_obs)
        _, info = env.step(u)
        if env.is_done():
            break

    traj_px = [env.get_true_state()[0]]  # we lost traj, just re-read final state
    # Actually, we only have the final state. Let me reconstruct.

    # Better: just capture the env state directly after simulation
    final_x = env.get_true_state()[0]

    return {
        "goal_reached": env.goal_reached,
        "final_x": final_x,
        "collision_count": env.collision_count,
    }


def run_full_test_with_trajectory(y_spacing, label=""):
    """Run with full trajectory logging."""
    obstacles = []
    for x_pos in [1.5, 3.0, 4.5, 6.0]:
        obstacles.append(
            {"pos": np.array([x_pos, y_spacing, 0.0]), "radius": 0.55, "type": "sphere"})
        obstacles.append(
            {"pos": np.array([x_pos, -y_spacing, 0.0]), "radius": 0.55, "type": "sphere"})

    # Use tiny initial vy perturbation to break perfect symmetry
    start = np.array([0.0, 0.0, 0.0, 0.0, 0.001, 0.0])
    goal = np.array([8.0, 0.0, 0.0])

    np.random.seed(42)
    dynamics = DoubleIntegrator3D(dt=0.05, v_max=5.0, a_max=8.0, k_drag=0.1)
    env = UAV3DEnvironment(
        dynamics=dynamics, obstacles=obstacles,
        start=start.copy(), goal=goal.copy(),
        d_safe=0.25, d_collision=0.0,
        goal_tolerance=0.3, max_steps=2000,
    )

    controller = AdaptiveQPController(
        goal=goal,
        delta_max=0.4, k_conflict=2.0, p_base=10.0, beta=2.0,
        alpha1=2.0, alpha2=2.0, gamma=2.0, alpha_v=1.0, u_max=8.0,
        safe_margin=0.25, d_safe=0.25, d_collision=0.0, smoothness_weight=0.3,
        k_p=1.0, k_d=2.0, k_circ=3.0,
        enable_relaxation=True, enable_conflict_aware=True,
        enable_circulation=True, enable_smoothness=True,
    )
    controller.reset()
    env.reset()

    traj = [env.get_true_state().copy()]

    for step in range(2000):
        obs_state = env.get_observation()
        current_obs = [dict(o) for o in obstacles]
        u, ctrl_metrics = controller.compute_control(obs_state, current_obs)
        _, info = env.step(u)
        traj.append(env.get_true_state().copy())
        if env.is_done():
            break

    traj = np.array(traj)
    px = traj[:, 0]
    py = traj[:, 1]
    pz = traj[:, 2]

    # Per-layer analysis
    layer_xs = [1.5, 3.0, 4.5, 6.0]
    decisions = []
    for xi in layer_xs:
        mask = (px >= xi) & (px <= xi + 0.5)
        n_pts = np.sum(mask)
        if n_pts < 5:
            continue
        x_span = np.max(px[mask]) - np.min(px[mask])
        if x_span < 0.25:
            continue
        mean_y = np.mean(py[mask])
        if abs(mean_y) < 0.10:
            continue
        decisions.append(1 if mean_y > 0 else -1)

    switches = np.sum(np.diff(np.array(decisions)) != 0) if len(decisions) >= 2 else float('nan')

    return {
        "goal_reached": env.goal_reached,
        "steps": len(traj) - 1,
        "final_x": px[-1],
        "max_y": float(np.max(np.abs(py))),
        "max_z": float(np.max(np.abs(pz))),
        "collision_count": env.collision_count,
        "n_decisions": len(decisions),
        "decisions": decisions,
        "switches": switches,
    }


def main():
    print("=" * 70)
    print("  STEP 0: Circulation Bias Test")
    print("=" * 70)

    # ── Phase 1: Find min viable y_spacing ──
    print("\n  Phase 1: Find minimum viable y_spacing...")
    print(f"  {'y_spacing':>12s}  {'goal':>6s}  {'final_x':>10s}  {'collisions':>12s}")
    print("  " + "-" * 48)

    # Safe radius = 0.55 + 0.25 = 0.80. At centerline h = y_spacing - 0.80.
    # Relaxed bound: h >= -0.10. So y_spacing - 0.80 >= -0.10 → y_spacing >= 0.70.
    # For strict CBF: y_spacing >= 0.80.
    # Try spacings from wide to narrow.

    for y_sp in [1.50, 1.20, 1.00, 0.90, 0.85, 0.80, 0.75]:
        result = run_single_test(y_sp)
        print(f"  {y_sp:12.2f}  {'YES' if result['goal_reached'] else 'NO':>6s}  "
              f"{result['final_x']:10.3f}  {result['collision_count']:>12d}")

    # ── Phase 2: Full trajectory test at the threshold spacing ──
    print("\n  Phase 2: Full trajectory analysis with circulation bias check...")
    for y_sp in [1.50, 1.20, 1.00, 0.90, 0.85]:
        result = run_full_test_with_trajectory(y_sp)
        print(f"\n  y_spacing = {y_sp:.2f}:")
        print(f"    Goal: {result['goal_reached']}, Steps: {result['steps']}")
        print(f"    Final x: {result['final_x']:.3f}, max|y|: {result['max_y']:.4f}, "
              f"max|z|: {result['max_z']:.4f}")
        print(f"    Decisions: {result['decisions']} (n={result['n_decisions']})")
        if result['n_decisions'] >= 2:
            print(f"    Side switches: {result['switches']}")
            if result['switches'] == 0:
                side = "RIGHT" if result['decisions'][0] == 1 else "LEFT"
                print(f"    *** PERSISTENT {side} BIAS — Step 0 PASSED ***")
            else:
                print(f"    Oscillation detected — {result['switches']} switches")

    return 0


if __name__ == "__main__":
    sys.exit(main())
