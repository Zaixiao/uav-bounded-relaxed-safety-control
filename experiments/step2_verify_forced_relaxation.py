"""
Step 2 — Verify new forced_relaxation scenario.

Tests:
  1. BaselineQP detours around gate (higher |y| near x=3.5)
  2. FullMethod passes nearer center (lower |y| near x=3.5)
  3. Path efficiency measurable gap
  4. Theorem 1: worst h > -epsilon
  5. Ceiling: max|pz| <= 0.45
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from dynamics.double_integrator_3d import DoubleIntegrator3D
from simulation.environment_3d import UAV3DEnvironment
from controllers.adaptive_qp_wrapper import AdaptiveQPController
from controllers.baseline_qp_wrapper import BaselineQPController
from simulation.scenarios import scenario_forced_relaxation


def run_trial(make_controller, label, seed=42):
    """Run single deterministic trial and return trajectory + metrics."""
    obstacles, start, goal = scenario_forced_relaxation()

    np.random.seed(seed)
    dynamics = DoubleIntegrator3D(dt=0.05, v_max=5.0, a_max=8.0, k_drag=0.1)
    env = UAV3DEnvironment(
        dynamics=dynamics, obstacles=obstacles,
        start=start.copy(), goal=goal.copy(),
        d_safe=0.25, d_collision=0.0,
        goal_tolerance=0.3, max_steps=800,
    )

    controller = make_controller(goal)
    controller.reset()
    env.reset()

    traj = [env.get_true_state().copy()]
    h_min_all = []

    for step in range(800):
        obs_state = env.get_observation()
        current_obs = [dict(o) for o in obstacles]
        u, ctrl_metrics = controller.compute_control(obs_state, current_obs)
        _, info = env.step(u)
        traj.append(env.get_true_state().copy())

        bv = info.get("barrier_values", [])
        if bv:
            h_min_all.append(min(bv))
        elif "min_obstacle_distance" in info:
            h_min_all.append(info["min_obstacle_distance"] - 0.25)

        if env.is_done():
            break

    traj = np.array(traj)
    px, py, pz = traj[:, 0], traj[:, 1], traj[:, 2]

    # Path efficiency
    path_len = np.sum(np.linalg.norm(traj[1:, :3] - traj[:-1, :3], axis=1))
    direct = np.linalg.norm(goal - start[:3])
    path_eff = direct / path_len if path_len > 1e-6 else 0.0

    # |y| near gate (x in [3.2, 3.8])
    gate_mask = (px >= 3.2) & (px <= 3.8)
    mean_abs_y_gate = np.mean(np.abs(py[gate_mask])) if np.any(gate_mask) else float('nan')

    return {
        "label": label,
        "goal_reached": env.goal_reached,
        "steps": len(traj) - 1,
        "collisions": env.collision_count,
        "path_eff": path_eff,
        "path_len": path_len,
        "mean_abs_y_gate": mean_abs_y_gate,
        "max_abs_z": float(np.max(np.abs(pz))),
        "h_min_worst": float(min(h_min_all)) if h_min_all else float('nan'),
        "final_pos": traj[-1, :3],
    }


def main():
    print("=" * 70)
    print("  Verification: New forced_relaxation Scenario")
    print("=" * 70)

    obstacles, start, goal = scenario_forced_relaxation()
    print(f"\n  Scenario: {len(obstacles)} obstacles")
    print(f"  Start: {start[:3]}, Goal: {goal}")

    # Geometric checks
    print(f"\n  Geometric verification:")
    for i, o in enumerate(obstacles):
        op, r = o["pos"], o["radius"]
        safe_r = r + 0.25
        print(f"    obs[{i}]: pos={op}, r={r:.2f}, safe_r={safe_r:.2f}")

    # h at centerline for gate obstacles
    gate_obs = [o for o in obstacles if abs(o["pos"][0] - 3.5) < 0.01 and abs(o["pos"][2]) < 0.01]
    for o in gate_obs:
        op, r = o["pos"], o["radius"]
        safe_r = r + 0.25
        h_center = abs(op[1]) - safe_r  # at y=0, x=3.5
        print(f"    Gate obs y={op[1]:+.2f}: h at centerline = {h_center:.4f} "
              f"({'INFEASIBLE' if h_center < 0 else 'feasible'})")

    # ── Run BaselineQP ──
    print(f"\n  Running BaselineQP...")
    res_bl = run_trial(
        lambda goal: BaselineQPController(
            goal=goal, alpha1=2.0, alpha2=2.0, gamma=2.0, alpha_v=1.0,
            u_max=8.0, safe_margin=0.25, p_slack=100.0, k_p=1.0, k_d=2.0,
        ),
        "BaselineQP"
    )
    _print_result(res_bl)

    # ── Run FullMethod ──
    print(f"\n  Running FullMethod...")
    res_fm = run_trial(
        lambda goal: AdaptiveQPController(
            goal=goal,
            delta_max=0.4, k_conflict=2.0, p_base=10.0, beta=2.0,
            alpha1=2.0, alpha2=2.0, gamma=2.0, alpha_v=1.0, u_max=8.0,
            safe_margin=0.25, d_safe=0.25, d_collision=0.0, smoothness_weight=0.3,
            k_p=1.0, k_d=2.0, k_circ=3.0,
            enable_relaxation=True, enable_conflict_aware=True,
            enable_circulation=True, enable_smoothness=True,
        ),
        "FullMethod"
    )
    _print_result(res_fm)

    # ── Checks ──
    epsilon = 0.10
    print(f"\n  {'='*50}")
    print(f"  CHECKS")
    print(f"  {'='*50}")

    all_pass = True

    # Check 1: Path efficiency gap
    pe_gap = res_fm["path_eff"] - res_bl["path_eff"]
    print(f"\n  [1] Path efficiency gap (FM - BL): {pe_gap:+.4f}")
    if pe_gap > 0.01:
        print(f"      PASS: Measurable gap exists")
    else:
        print(f"      WARN: Gap <= 0.01, check if meaningful")

    # Check 2: Gate |y| comparison
    print(f"\n  [2] Mean |y| near gate (x in [3.2, 3.8]):")
    print(f"      BaselineQP:  {res_bl['mean_abs_y_gate']:.4f}")
    print(f"      FullMethod:  {res_fm['mean_abs_y_gate']:.4f}")
    if not np.isnan(res_bl["mean_abs_y_gate"]) and not np.isnan(res_fm["mean_abs_y_gate"]):
        ratio = res_bl["mean_abs_y_gate"] / max(res_fm["mean_abs_y_gate"], 1e-6)
        print(f"      Ratio (BL/FM): {ratio:.2f}x")
        if ratio > 1.5:
            print(f"      PASS: BaselineQP takes clear detour")
        elif ratio > 1.1:
            print(f"      WEAK: Small detour difference")
        else:
            print(f"      WARN: No clear detour difference")

    # Check 3: Theorem 1
    print(f"\n  [3] Theorem 1 (h >= -epsilon = -{epsilon}):")
    print(f"      BaselineQP worst h: {res_bl['h_min_worst']:.4f}")
    print(f"      FullMethod worst h: {res_fm['h_min_worst']:.4f}")
    for res in [res_bl, res_fm]:
        holds = res["h_min_worst"] >= -epsilon
        print(f"      {res['label']}: {'PASS' if holds else 'FAIL'} "
              f"(worst h={res['h_min_worst']:.4f}, margin={res['h_min_worst']+epsilon:+.4f})")
        if not holds:
            all_pass = False

    # Check 4: Ceiling
    print(f"\n  [4] Ceiling (max|pz| <= 0.45):")
    for res in [res_bl, res_fm]:
        ok = res["max_abs_z"] <= 0.45
        print(f"      {res['label']}: max|z|={res['max_abs_z']:.4f} {'PASS' if ok else 'FAIL'}")
        if not ok:
            all_pass = False

    # Check 5: Goal reached
    print(f"\n  [5] Goal reached:")
    for res in [res_bl, res_fm]:
        print(f"      {res['label']}: {res['goal_reached']} "
              f"({'PASS' if res['goal_reached'] else 'FAIL'})")
        if not res['goal_reached']:
            all_pass = False

    # Check 6: h margin
    print(f"\n  [6] h margin (worst h should be -0.03 to -0.07, margin >= 0.03):")
    for res in [res_bl, res_fm]:
        margin = res["h_min_worst"] + epsilon
        ok = margin >= 0.03
        print(f"      {res['label']}: worst h={res['h_min_worst']:.4f}, "
              f"margin={margin:+.4f} {'PASS' if ok else 'WARN'}")

    print(f"\n  {'='*50}")
    if all_pass:
        print(f"  ALL CHECKS PASSED")
    else:
        print(f"  SOME CHECKS FAILED — review before pipeline")
    print(f"  {'='*50}")

    return 0 if all_pass else 1


def _print_result(res):
    print(f"    {res['label']}: goal={res['goal_reached']}, steps={res['steps']}, "
          f"coll={res['collisions']}, path_eff={res['path_eff']:.4f}, "
          f"path_len={res['path_len']:.2f}m, "
          f"mean|y|_gate={res['mean_abs_y_gate']:.4f}, "
          f"max|z|={res['max_abs_z']:.4f}, "
          f"worst_h={res['h_min_worst']:.4f}")


if __name__ == "__main__":
    sys.exit(main())
