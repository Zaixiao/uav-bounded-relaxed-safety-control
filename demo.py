"""
One-episode demonstration of the bounded relaxed safety controller.

Runs the hard-CBF baseline and the proposed controller on the
``forced_relaxation`` scenario, prints a comparison table, and writes a
trajectory/barrier plot plus a JSON summary to ``demo_output/``.

Usage
-----
    python demo.py
    python demo.py --scenario dense_clutter --max-steps 500
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from controllers.adaptive_qp_wrapper import AdaptiveQPController
from controllers.baseline_qp_wrapper import BaselineQPController
from dynamics.double_integrator_3d import DoubleIntegrator3D
from simulation.environment_3d import UAV3DEnvironment
from simulation.scenarios import SCENARIOS

# Parameters used for the paper's main comparison (Part A).
PAPER_KWARGS = dict(
    delta_max=0.4, k_conflict=2.0, p_base=10.0, beta=2.0,
    alpha1=2.0, alpha2=2.0, gamma=2.0, alpha_v=1.0, u_max=8.0,
    safe_margin=0.25, d_safe=0.25, d_collision=0.0, smoothness_weight=0.3,
    k_p=1.0, k_d=2.0, k_circ=3.0,
)


def make_controller(name: str, goal: np.ndarray):
    if name == "BaselineQP":
        return BaselineQPController(
            goal=goal, alpha1=2.0, alpha2=2.0, gamma=2.0, alpha_v=1.0,
            u_max=8.0, safe_margin=0.25, p_slack=100.0, k_p=1.0, k_d=2.0,
        )
    return AdaptiveQPController(
        goal=goal, **PAPER_KWARGS,
        enable_relaxation=True, enable_conflict_aware=True,
        enable_circulation=True, enable_smoothness=True,
    )


def run_episode(method_name: str, obstacles, start, goal, max_steps: int) -> dict:
    env = UAV3DEnvironment(
        dynamics=DoubleIntegrator3D(),
        obstacles=obstacles,
        start=np.asarray(start, dtype=float),
        goal=np.asarray(goal, dtype=float),
        d_safe=0.25,
        d_collision=0.0,
        goal_tolerance=0.3,
        max_steps=max_steps,
    )
    controller = make_controller(method_name, env.goal)
    controller.reset()
    env.reset()

    trajectory = [env.get_true_state().copy()]
    barrier_history = [min(env.compute_barrier_values())]
    distance_history = [env.compute_min_distance()]
    delta_history = [0.0]

    for _ in range(max_steps):
        u, metrics = controller.compute_control(env.get_observation(), env.get_obstacles())
        _, info = env.step(u)

        trajectory.append(env.get_true_state().copy())
        barrier_history.append(float(min(info["barrier_values"])))
        distance_history.append(float(info["min_obstacle_distance"]))
        delta_history.append(float(metrics.get("delta", 0.0)))

        if env.is_done():
            break

    traj = np.asarray(trajectory)
    path_length = float(np.sum(np.linalg.norm(np.diff(traj[:, :3], axis=0), axis=1)))
    straight_line = float(np.linalg.norm(env.goal - np.asarray(start)[:3]))

    return {
        "method": method_name,
        "success": bool(env.goal_reached),
        "steps": int(env.step_count),
        "collisions": int(env.collision_count),
        "min_surface_distance": float(min(distance_history)),
        "min_barrier_value": float(min(barrier_history)),
        "violation_steps": int(sum(1 for h in barrier_history if h < 0.0)),
        "max_delta": float(max(delta_history)),
        "path_efficiency": float(straight_line / path_length) if path_length > 0 else 0.0,
        "final_distance_to_goal": float(np.linalg.norm(traj[-1, :3] - env.goal)),
        "trajectory": traj,
        "barrier_history": np.asarray(barrier_history),
        "delta_history": np.asarray(delta_history),
    }


def plot_results(results: list[dict], obstacles, start, goal, out_path: Path) -> None:
    fig, (ax_xy, ax_h) = plt.subplots(1, 2, figsize=(12, 4.8))

    # XY projection; only draw obstacles near the flight plane to avoid clutter.
    for obs in obstacles:
        pos = np.asarray(obs["pos"], dtype=float)
        radius = float(obs.get("radius", obs.get("r", 0.5)))
        if abs(pos[2]) > 0.45:
            continue
        ax_xy.add_patch(plt.Circle(pos[:2], radius, color="0.55", alpha=0.55, zorder=1))
        ax_xy.add_patch(plt.Circle(pos[:2], radius + 0.25, fill=False,
                                   linestyle="--", linewidth=0.7, color="0.35", zorder=1))

    colors = {"BaselineQP": "#c0392b", "AdaptiveQP": "#1f6feb"}
    labels = {"BaselineQP": "Hard CBF (baseline)", "AdaptiveQP": "Bounded relaxed (ours)"}
    for result in results:
        traj = result["trajectory"]
        ax_xy.plot(traj[:, 0], traj[:, 1], color=colors[result["method"]],
                   linewidth=1.8, label=labels[result["method"]])
        ax_h.plot(result["barrier_history"], color=colors[result["method"]],
                  linewidth=1.2, label=labels[result["method"]])

    ax_xy.scatter(*np.asarray(start)[:2], marker="o", s=60, color="black", zorder=5)
    ax_xy.scatter(*np.asarray(goal)[:2], marker="*", s=180, color="gold",
                  edgecolor="black", zorder=5)
    ax_xy.set_xlabel("x [m]")
    ax_xy.set_ylabel("y [m]")
    ax_xy.set_title("Trajectory (XY projection)")
    ax_xy.axis("equal")
    ax_xy.grid(alpha=0.3)
    ax_xy.legend(loc="best", fontsize=9)

    ax_h.axhline(0.0, color="black", linewidth=0.8)
    ax_h.axhline(-0.10, color="black", linestyle="--", linewidth=0.8)
    ax_h.text(0.5, -0.098, r"theoretical bound $-\varepsilon$",
              transform=ax_h.get_yaxis_transform(), fontsize=8, va="bottom")
    ax_h.set_xlabel("step")
    ax_h.set_ylabel(r"$\min_i h_i$ [m$^2$]")
    ax_h.set_title("Barrier value")
    ax_h.grid(alpha=0.3)
    ax_h.legend(loc="best", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounded relaxed safety controller demo")
    parser.add_argument("--scenario", default="forced_relaxation", choices=sorted(SCENARIOS))
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--out-dir", default="demo_output")
    args = parser.parse_args()

    obstacles, start, goal = SCENARIOS[args.scenario]()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Scenario: {args.scenario}")
    print(f"Steps:    {args.max_steps}\n")

    results = []
    for method in ("BaselineQP", "AdaptiveQP"):
        result = run_episode(method, obstacles, start, goal, args.max_steps)
        results.append(result)

    header = f"{'method':<12} {'success':>7} {'steps':>6} {'coll':>5} {'min dist':>9} {'min h':>8} {'viol. steps':>11} {'eff.':>6}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['method']:<12} {str(r['success']):>7} {r['steps']:>6} "
              f"{r['collisions']:>5} {r['min_surface_distance']:>9.3f} "
              f"{r['min_barrier_value']:>8.3f} {r['violation_steps']:>11} "
              f"{r['path_efficiency']:>6.3f}")

    plot_path = out_dir / "trajectory.png"
    plot_results(results, obstacles, start, goal, plot_path)

    summary = {
        "scenario": args.scenario,
        "parameters": {k: float(v) for k, v in PAPER_KWARGS.items()},
        "results": [
            {k: v for k, v in r.items() if k not in ("trajectory", "barrier_history", "delta_history")}
            for r in results
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSaved {plot_path} and {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
