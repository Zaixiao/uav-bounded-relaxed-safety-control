"""
Paper Experiment Pipeline — Bounded Relaxed Safety Framework
=============================================================

Master experiment script producing all paper-ready results:

  Part A — Baseline Comparison:  4 methods x Monte Carlo (50 trials)
  Part B — Theorem 1 Verification:  per-step barrier metrics + plots
          (delegated to theorem_verification.py)
  Part C — Theorem 2 Verification:  delta_max sensitivity sweep
  Part D — Cross-Scenario:         4 scenarios x 4 methods

All output is actual experimental data. No fabricated metrics.

Usage:
  python experiments/paper_experiments.py --quick          # 5-trial smoke test
  python experiments/paper_experiments.py                  # full 50-trial run
  python experiments/paper_experiments.py --parts A,C      # run specific parts
  python experiments/paper_experiments.py --output-dir ./my_results
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
import time
import json
import csv
from datetime import datetime
from collections import defaultdict

from evaluation.monte_carlo import (
    MonteCarloRunner, compare_all_methods, _extract_raw_values,
    plot_mc_comparison, plot_mc_violin,
)
from evaluation.failure_analyzer import FailureAnalyzer
from simulation.scenarios import (
    scenario_forced_relaxation, scenario_oscillation_trap,
    scenario_tight_slalom, scenario_dense_clutter,
    scenario_head_on_collision, scenario_high_conflict,
    scenario_narrow_passage, scenario_cluttered, SCENARIOS,
)
from controllers.adaptive_qp_wrapper import AdaptiveQPController
from controllers.baseline_qp_wrapper import BaselineQPController


# ==============================================================================
# Method Factories (4 methods for ablation study)
# ==============================================================================

# Shared parameters for all AdaptiveQP-based methods
_SHARED_KWARGS = dict(
    delta_max=0.4, k_conflict=2.0, p_base=10.0, beta=2.0,
    alpha1=2.0, alpha2=2.0, gamma=2.0, alpha_v=1.0, u_max=8.0,
    safe_margin=0.25, d_safe=0.25, d_collision=0.0, smoothness_weight=0.3,
    k_p=1.0, k_d=2.0, k_circ=3.0,
)


def make_baseline_qp(goal):
    """Hard CBF — no relaxation whatsoever."""
    return BaselineQPController(
        goal=goal, alpha1=2.0, alpha2=2.0, gamma=2.0, alpha_v=1.0,
        u_max=8.0, safe_margin=0.25, p_slack=100.0, k_p=1.0, k_d=2.0,
    )


def make_constant_relaxation(goal):
    """Constant CBF relaxation — no conflict-aware modulation, no circulation."""
    return AdaptiveQPController(
        goal=goal, **_SHARED_KWARGS,
        enable_relaxation=True, enable_conflict_aware=False,
        enable_circulation=False, enable_smoothness=True,
    )


def make_conflict_aware_no_circ(goal):
    """Conflict-aware bounded relaxation WITHOUT circulation."""
    return AdaptiveQPController(
        goal=goal, **_SHARED_KWARGS,
        enable_relaxation=True, enable_conflict_aware=True,
        enable_circulation=False, enable_smoothness=True,
    )


def make_full_method(goal):
    """All features: conflict-aware relaxation + circulation + smoothness."""
    return AdaptiveQPController(
        goal=goal, **_SHARED_KWARGS,
        enable_relaxation=True, enable_conflict_aware=True,
        enable_circulation=True, enable_smoothness=True,
    )


PAPER_METHODS = {
    "BaselineQP":              ("Hard CBF (no relaxation)",           make_baseline_qp),
    "ConstantRelaxation":      ("Constant CBF relaxation",           make_constant_relaxation),
    "ConflictAwareRelaxation": ("Conflict-aware, no circulation",    make_conflict_aware_no_circ),
    "FullMethod (Ours)":       ("All features (proposed)",           make_full_method),
}

PROPOSED_NAME = "FullMethod (Ours)"

# Display-name-only dict for plot labels
METHOD_DISPLAY = {k: v[0] for k, v in PAPER_METHODS.items()}


# ==============================================================================
# Output Infrastructure
# ==============================================================================

def make_output_dirs(base_dir):
    """Create timestamped output directory structure."""
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(base_dir, f"run_{ts}")
    for sub in ["figures", "tables", "data"]:
        os.makedirs(os.path.join(run_dir, sub), exist_ok=True)
    return run_dir


def save_json(data, path):
    """Save data as JSON with numpy conversion."""
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [convert(v) for v in obj]
        return obj

    with open(path, 'w') as f:
        json.dump(convert(data), f, indent=2)
    print(f"  JSON saved: {path}")


def save_mc_csv(all_mc_results, metrics, path):
    """Save Monte Carlo aggregated results as flat CSV."""
    rows = []
    for method_name, mc_results in all_mc_results.items():
        for metric in metrics:
            if metric in mc_results:
                s = mc_results[metric]
                rows.append({
                    "method": method_name,
                    "metric": metric,
                    "mean": s.get("mean", None),
                    "std": s.get("std", None),
                    "median": s.get("median", None),
                    "min": s.get("min", None),
                    "max": s.get("max", None),
                    "ci_95_lower": s.get("ci_95_lower", None),
                    "ci_95_upper": s.get("ci_95_upper", None),
                    "n": s.get("n", None),
                })

    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            "method", "metric", "mean", "std", "median",
            "min", "max", "ci_95_lower", "ci_95_upper", "n",
        ])
        writer.writeheader()
        writer.writerows(rows)
    print(f"  CSV saved: {path}")


def save_table_txt(table_lines, title, path):
    """Save a formatted text table."""
    with open(path, 'w') as f:
        f.write(f"{title}\n")
        f.write("=" * 80 + "\n")
        for line in table_lines:
            f.write(line + "\n")
    print(f"  Table saved: {path}")


# ==============================================================================
# Part A: Baseline Comparison (Monte Carlo)
# ==============================================================================

def run_part_a_baseline_comparison(args, run_dir):
    """4 methods x 50 MC trials — controlled scenario for core mechanism."""
    print("\n" + "=" * 70)
    print("  PART A: Baseline Comparison — Monte Carlo")
    print("=" * 70)

    n_trials = 5 if args.quick else 50
    print(f"  Trials per method: {n_trials}")
    print(f"  Scenario: forced_relaxation")

    obstacles, start, goal = scenario_forced_relaxation()

    # Part A: disable obstacle noise to preserve the geometric property
    # (overlapping CBF safe zones). Initial state noise still provides
    # statistical variation for Monte Carlo.
    mc = MonteCarloRunner(
        n_trials=n_trials,
        randomize_initial_state=True,
        randomize_obstacles=False,
        noise_std_pos=0.2,
        noise_std_obs=0.0,
        seed=42,
    )

    all_mc_results = {}
    all_failure_analyzers = {}

    for method_name, (display, factory) in PAPER_METHODS.items():
        print(f"\n  [{method_name}] Running {n_trials} trials...")
        t0 = time.time()

        fa = FailureAnalyzer(method_name)
        mc_results, trial_data = mc.run(
            controller_factory=factory,
            base_obstacles=obstacles,
            base_start=start,
            base_goal=goal,
            max_steps=800,
            failure_analyzer=fa,
        )

        elapsed = time.time() - t0
        all_mc_results[method_name] = mc_results
        all_failure_analyzers[method_name] = fa

        sr = mc_results.get("goal_reached", {}).get("mean", 0)
        co = mc_results.get("collision_count", {}).get("mean", 0)
        bv = mc_results.get("barrier_violation", {}).get("mean", 0)
        print(f"    {elapsed:.1f}s | Success: {sr:.1%} | "
              f"Collisions: {co:.3f} | CBF Violation: {bv:.4f}")

    # ── Statistical comparison ──
    key_metrics = ["goal_reached", "collision_count", "min_obs_distance",
                   "barrier_violation", "path_efficiency", "convergence_steps"]
    comparison = compare_all_methods(all_mc_results, PROPOSED_NAME, key_metrics)

    # ── Print comparison table ──
    table_lines = _format_baseline_table(all_mc_results, comparison, key_metrics)
    print("\n".join(table_lines))

    # ── Generate outputs ──
    # Table
    save_table_txt(table_lines,
                   "Table 1: Baseline Comparison — Monte Carlo (50 trials)",
                   os.path.join(run_dir, "tables", "table_baseline_comparison.txt"))

    # JSON
    mc_export = {}
    for method_name, results in all_mc_results.items():
        mc_export[method_name] = {}
        for k, v in results.items():
            if isinstance(v, dict) and "mean" in v:
                mc_export[method_name][k] = {kk: float(vv) if not isinstance(vv, np.ndarray) else vv.tolist()
                                             for kk, vv in v.items()}
            elif k == "_raw_values":
                mc_export[method_name][k] = {
                    mk: mv.tolist() for mk, mv in v.items()}
        # Attach failure summary
        if method_name in all_failure_analyzers:
            mc_export[method_name]["_failure_summary"] = \
                all_failure_analyzers[method_name].summary()

    mc_export["_comparison"] = comparison
    mc_export["_metadata"] = {
        "experiment": "Part A — Baseline Comparison",
        "scenario": "forced_relaxation",
        "n_trials": n_trials,
        "n_methods": len(PAPER_METHODS),
        "randomize_initial_state": True,
        "randomize_obstacles": False,
        "noise_std_pos": 0.2,
        "noise_std_obs": 0.0,
        "seed": 42,
    }
    save_json(mc_export, os.path.join(run_dir, "data", "baseline_comparison.json"))

    # CSV
    save_mc_csv(all_mc_results, key_metrics,
                os.path.join(run_dir, "data", "baseline_comparison.csv"))

    # Figures
    _plot_baseline_bars(all_mc_results, key_metrics,
                        os.path.join(run_dir, "figures", "fig_baseline_comparison.pdf"))
    _plot_baseline_violins(all_mc_results,
                           os.path.join(run_dir, "figures", "fig_baseline_violins.pdf"))

    # Significance text
    sig_lines = _format_significance_table(comparison)
    save_table_txt(sig_lines,
                   "Table S1: Statistical Significance (FullMethod vs baselines)",
                   os.path.join(run_dir, "tables", "table_baseline_significance.txt"))

    return all_mc_results, comparison


def _format_baseline_table(all_mc_results, comparison, key_metrics):
    """Format paper-ready baseline comparison table."""
    lines = []
    lines.append("")
    lines.append(f"{'Metric':<28s} " +
                 "".join(f"{m:<22s}" for m in all_mc_results.keys()))
    lines.append("-" * (28 + 22 * len(all_mc_results)))

    metric_labels = {
        "goal_reached": "Success Rate [%]",
        "collision_count": "Avg Collisions",
        "min_obs_distance": "Min Obstacle Dist [m]",
        "barrier_violation": "Runtime CBF Violation",
        "path_efficiency": "Path Eff. (converged)",
        "convergence_steps": "Steps to Goal (converged)",
    }

    for metric in key_metrics:
        label = metric_labels.get(metric, metric)
        row = f"{label:<28s} "
        for method_name in all_mc_results:
            if method_name in all_mc_results and metric in all_mc_results[method_name]:
                s = all_mc_results[method_name][metric]
                mean = s.get("mean", 0)
                std = s.get("std", 0)
                n_valid = s.get("n_valid", s.get("n", 0))
                if np.isnan(mean) if isinstance(mean, float) else False:
                    row += f"{'N/A':>20s}   "
                elif n_valid < s.get("n", n_valid):
                    row += f"{mean:6.3f} +/- {std:.3f}   "
                else:
                    row += f"{mean:6.3f} +/- {std:.3f}   "
            else:
                row += f"{'N/A':>20s}   "
        lines.append(row)

    lines.append("")
    lines.append("Significance markers: * p<0.05, ** p<0.01, *** p<0.001")
    lines.append("(FullMethod (Ours) compared against each baseline)")
    lines.append("")

    # Add significance row per metric
    for metric in key_metrics:
        if metric not in comparison:
            continue
        sig_info = comparison[metric].get("significance", {})
        if not sig_info:
            continue
        row = f"{'  significance':<28s} "
        for method_name in all_mc_results:
            pair_key = f"{PROPOSED_NAME} vs {method_name}"
            if method_name == PROPOSED_NAME:
                row += f"{'(proposed)':>20s}  "
            elif pair_key in sig_info:
                p = sig_info[pair_key]["t_test_p"]
                d = sig_info[pair_key]["cohens_d"]
                stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
                row += f"p={p:.4f}{stars} d={d:+.2f}  "
            else:
                row += f"{'':>20s}"
        lines.append(row)

    return lines


def _format_significance_table(comparison):
    """Format detailed significance statistics."""
    lines = []
    for metric, comp in comparison.items():
        lines.append(f"\n  {metric}:")
        lines.append(f"    FullMethod mean: {comp['methods'].get(PROPOSED_NAME, {}).get('mean', 'N/A')}")
        sig = comp.get("significance", {})
        for pair, stats in sig.items():
            lines.append(
                f"    {pair}: t={stats['t_statistic']:+.3f}, "
                f"p={stats['t_test_p']:.4f}{'*' if stats['significant_0.05'] else ''}, "
                f"d={stats['cohens_d']:+.3f} [{stats['effect_size']}]"
            )
    return lines


# ==============================================================================
# Part A — Plot Helpers
# ==============================================================================

def _plot_baseline_bars(all_mc_results, key_metrics, save_path):
    """Bar chart comparing methods across metrics."""
    method_names = list(all_mc_results.keys())
    n_methods = len(method_names)
    colors = ['#BBBBBB'] * (n_methods - 1) + ['#2196F3']

    metric_labels = {
        "goal_reached": "Success Rate [%]",
        "collision_count": "Avg Collision Count",
        "min_obs_distance": "Min Obstacle Distance [m]",
        "barrier_violation": "Runtime CBF Violation (t>0)",
        "path_efficiency": "Path Eff. (converged only)",
        "convergence_steps": "Steps to Goal (converged only)",
    }

    # 6 metrics → 2×3 grid
    n_metrics = len(key_metrics)
    n_cols = 3
    n_rows = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 10))
    fig.suptitle("Baseline Comparison — Forced Relaxation Scenario",
                 fontweight="bold", fontsize=13)

    axes_flat = axes.flatten()
    for idx, (ax, metric) in enumerate(zip(axes_flat, key_metrics)):
        means = []
        stds = []
        labels_present = []
        for m in method_names:
            if m in all_mc_results and metric in all_mc_results[m]:
                s = all_mc_results[m][metric]
                mean_v = s.get("mean", 0)
                if isinstance(mean_v, float) and np.isnan(mean_v):
                    continue  # Skip methods with NaN (e.g. 0% converged)
                means.append(mean_v)
                stds.append(s.get("std", 0))
                labels_present.append(m)
            else:
                means.append(0)
                stds.append(0)
                labels_present.append(m)

        x = np.arange(len(means))
        bar_colors = ['#BBBBBB'] * (len(means) - 1) + ['#2196F3'] if len(means) == n_methods else \
                     ['#2196F3' if lb == PROPOSED_NAME else '#BBBBBB' for lb in labels_present]
        bars = ax.bar(x, means, yerr=stds, capsize=4, color=bar_colors,
                      edgecolor='black', linewidth=0.5)
        for i, bar in enumerate(bars):
            if labels_present[i] == PROPOSED_NAME:
                bar.set_edgecolor('#1565C0')
                bar.set_linewidth(2.5)

        ax.set_xticks(x)
        ax.set_xticklabels(labels_present, rotation=20, ha='right', fontsize=7)
        ax.set_title(metric_labels.get(metric, metric), fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Figure saved: {save_path}")
    plt.close(fig)


def _plot_baseline_violins(all_mc_results, save_path):
    """Violin plots of trial-level distributions."""
    plot_mc_violin(
        all_mc_results,
        metrics=["path_efficiency", "min_obs_distance", "goal_reached"],
        methods_dict=METHOD_DISPLAY,
        figsize=(14, 4.5),
        save_path=save_path,
    )


# ==============================================================================
# Part C: Theorem 2 Verification (delta_max Sensitivity)
# ==============================================================================

def run_part_c_theorem2_sensitivity(args, run_dir):
    """Sweep delta_max to empirically validate Theorem 2 threshold."""
    print("\n" + "=" * 70)
    print("  PART C: Theorem 2 Verification — delta_max Sensitivity")
    print("=" * 70)

    n_trials = 3 if args.quick else 20
    delta_values = np.linspace(0.0, 1.5, 8) if args.quick else np.linspace(0.0, 1.5, 15)

    # Theorem 2 bound: delta_max < alpha1*alpha2*(d_safe - d_collision)
    alpha1, alpha2 = 2.0, 2.0
    d_safe, d_collision = 0.25, 0.0
    k_h = alpha1 * alpha2  # 4.0
    epsilon_threshold = d_safe - d_collision  # 0.25
    delta_max_critical = k_h * epsilon_threshold  # 1.0

    print(f"  delta_max range: [{delta_values[0]:.2f}, {delta_values[-1]:.2f}]")
    print(f"  Theoretical critical delta_max = {delta_max_critical:.2f}")
    print(f"    (alpha1*alpha2*(d_safe - d_collision) = {k_h}*{epsilon_threshold})")
    print(f"  Trials per value: {n_trials}")

    obstacles, start, goal = scenario_forced_relaxation()

    sweep_results = {}  # {delta_max: {metric: mean, metric_std: std}}

    for d_val in delta_values:
        print(f"\n  delta_max = {d_val:.3f} ...", end=" ", flush=True)

        all_metrics = []
        for trial in range(n_trials):
            np.random.seed(trial * 42 + int(d_val * 1000))

            from dynamics.double_integrator_3d import DoubleIntegrator3D
            from simulation.environment_3d import UAV3DEnvironment

            dynamics = DoubleIntegrator3D(dt=0.05, v_max=5.0, a_max=8.0, k_drag=0.1)
            env = UAV3DEnvironment(
                dynamics=dynamics, obstacles=obstacles,
                start=start.copy(), goal=goal.copy(),
                d_safe=d_safe, d_collision=d_collision,
                goal_tolerance=0.3, max_steps=800,
            )

            kwargs = dict(_SHARED_KWARGS)
            kwargs["delta_max"] = float(d_val)
            kwargs["d_safe"] = d_safe
            kwargs["d_collision"] = d_collision
            controller = AdaptiveQPController(
                goal=goal, **kwargs,
                enable_relaxation=True, enable_conflict_aware=True,
                enable_circulation=True, enable_smoothness=True,
                strict_safety_check=False,  # allow unsafe delta_max for Theorem 2
            )
            controller.reset()

            obs_state = env.reset()
            info_history = []
            pos_history = [env.get_true_state()[:3].copy()]

            for step in range(800):
                obs_state = env.get_observation()
                current_obs = _copy_obstacles(obstacles)
                u, ctrl_metrics = controller.compute_control(obs_state, current_obs)
                _, info = env.step(u)
                info_history.append(info)
                pos_history.append(env.get_true_state()[:3].copy())
                if env.is_done():
                    break

            # Compute trial-level metrics
            path_len = sum(np.linalg.norm(pos_history[i] - pos_history[i-1])
                          for i in range(1, len(pos_history)))
            direct = np.linalg.norm(goal - start[:3])
            path_eff = direct / path_len if path_len > 1e-6 else 0.0
            min_dist = min((h.get("min_obstacle_distance", 999.0)
                           for h in info_history), default=999.0)

            all_metrics.append({
                "goal_reached": float(env.goal_reached),
                "collision_count": float(env.collision_count),
                "min_obs_distance": min_dist,
                "path_efficiency": path_eff,
            })

        # Aggregate
        agg = {}
        for key in all_metrics[0]:
            vals = [m[key] for m in all_metrics]
            agg[key] = float(np.mean(vals))
            agg[f"{key}_std"] = float(np.std(vals)) if len(vals) > 1 else 0.0
        sweep_results[float(d_val)] = agg

        print(f"collision_rate={agg['goal_reached']:.2f}, "
              f"min_dist={agg['min_obs_distance']:.3f}")

    # ── Plot ──
    _plot_thm2_sensitivity(sweep_results, delta_max_critical,
                           os.path.join(run_dir, "figures",
                                       "fig_thm2_delta_max_sensitivity.pdf"))

    # ── Table ──
    table_lines = _format_thm2_table(sweep_results, delta_max_critical)
    print("\n".join(table_lines))
    save_table_txt(table_lines,
                   "Table 2: Theorem 2 Verification — delta_max Sensitivity",
                   os.path.join(run_dir, "tables", "table_thm2_sensitivity.txt"))

    # ── Data ──
    export = {
        "sweep_results": sweep_results,
        "delta_max_critical": delta_max_critical,
        "k_h": k_h,
        "epsilon_threshold": epsilon_threshold,
        "d_safe": d_safe,
        "d_collision": d_collision,
        "n_trials_per_value": n_trials,
        "scenario": "forced_relaxation",
    }
    save_json(export, os.path.join(run_dir, "data", "thm2_sensitivity.json"))

    # CSV
    csv_rows = []
    for d_val in sorted(sweep_results.keys()):
        row = {"delta_max": d_val}
        row.update(sweep_results[d_val])
        csv_rows.append(row)
    _save_csv(csv_rows, os.path.join(run_dir, "data", "thm2_sensitivity.csv"))

    return sweep_results


def _plot_thm2_sensitivity(sweep_results, delta_critical, save_path):
    """Two-panel: collision_rate and min_obs_distance vs delta_max."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Theorem 2 Verification: delta_max Sensitivity",
                 fontweight="bold", fontsize=13)

    d_vals = np.array(sorted(sweep_results.keys()))
    collision = np.array([sweep_results[v]["collision_count"] for v in d_vals])
    collision_std = np.array([sweep_results[v].get("collision_count_std", 0)
                              for v in d_vals])
    min_dist = np.array([sweep_results[v]["min_obs_distance"] for v in d_vals])
    min_dist_std = np.array([sweep_results[v].get("min_obs_distance_std", 0)
                             for v in d_vals])
    success = np.array([sweep_results[v]["goal_reached"] for v in d_vals])

    # Panel 1: Collision rate
    ax1.fill_between(d_vals, collision - collision_std, collision + collision_std,
                     alpha=0.15, color='red')
    ax1.plot(d_vals, collision, 'ro-', markersize=6, linewidth=1.5, label='Collision count')
    ax1.axvline(x=delta_critical, color='red', linestyle='--', linewidth=1.5,
               label=f'Theorem 2 bound\n(delta_max = {delta_critical:.2f})')
    ax1.fill_betweenx([0, max(collision) * 1.2 if max(collision) > 0 else 1],
                      delta_critical, max(d_vals[-1], delta_critical + 0.1),
                      alpha=0.05, color='red')
    ax1.set_xlabel('delta_max')
    ax1.set_ylabel('Avg Collision Count')
    ax1.set_title('(a) Collision Rate vs delta_max')
    ax1.legend(loc='upper left', fontsize=8)
    ax1.grid(True, alpha=0.25)

    # Panel 2: Min obstacle distance
    ax2.fill_between(d_vals, min_dist - min_dist_std, min_dist + min_dist_std,
                     alpha=0.15, color='blue')
    ax2.plot(d_vals, min_dist, 'bo-', markersize=6, linewidth=1.5,
            label='Min obstacle distance')
    ax2.axvline(x=delta_critical, color='red', linestyle='--', linewidth=1.5,
               label=f'Theorem 2 bound')
    ax2.axhline(y=0.0, color='gray', linestyle=':', linewidth=0.8, alpha=0.5,
               label='Collision boundary (d=0)')
    ax2.set_xlabel('delta_max')
    ax2.set_ylabel('Min Obstacle Distance [m]')
    ax2.set_title('(b) Safety Margin vs delta_max')
    ax2.legend(loc='upper right', fontsize=8)
    ax2.grid(True, alpha=0.25)

    # Annotation
    safe_vals = d_vals[d_vals < delta_critical]
    unsafe_vals = d_vals[d_vals >= delta_critical]
    safe_collisions = float(np.mean([sweep_results[v]["collision_count"]
                                     for v in safe_vals])) if len(safe_vals) > 0 else 0
    unsafe_collisions = float(np.mean([sweep_results[v]["collision_count"]
                                       for v in unsafe_vals])) if len(unsafe_vals) > 0 else 0

    ax1.text(0.98, 0.96,
             f'Mean collisions:\n'
             f'  delta < {delta_critical:.1f} (Collision-Free): {safe_collisions:.3f}\n'
             f'  delta >= {delta_critical:.1f} (At Risk): {unsafe_collisions:.3f}',
             transform=ax1.transAxes, ha='right', va='top', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Figure saved: {save_path}")
    plt.close(fig)


def _format_thm2_table(sweep_results, delta_critical):
    """Format Theorem 2 sensitivity table."""
    lines = []
    lines.append("")
    lines.append(f"Theorem 2 predicts: no collisions when delta_max < {delta_critical:.2f}")
    lines.append(f"  (alpha1*alpha2*(d_safe - d_collision) = 4.0 * 0.25 = {delta_critical:.2f})")
    lines.append("")
    header = f"{'delta_max':>10s}  {'success_rate':>14s}  {'collisions':>12s}  {'min_dist [m]':>14s}  {'collision-free?':>16s}"
    lines.append(header)
    lines.append("-" * len(header))

    for d_val in sorted(sweep_results.keys()):
        r = sweep_results[d_val]
        collision_free = "Collision-Free" if d_val < delta_critical else "At Risk"
        lines.append(
            f"{d_val:10.3f}  {r['goal_reached']:14.2%}  "
            f"{r['collision_count']:12.4f}  {r['min_obs_distance']:14.4f}  {collision_free:>16s}"
        )

    lines.append("")
    return lines


# ==============================================================================
# Part D: Cross-Scenario Evaluation
# ==============================================================================

def run_part_d_cross_scenario(args, run_dir):
    """4 scenarios x 4 methods with Monte Carlo."""
    print("\n" + "=" * 70)
    print("  PART D: Cross-Scenario Evaluation")
    print("=" * 70)

    n_trials = 3 if args.quick else 30
    scenario_names = ["forced_relaxation", "oscillation_trap",
                      "tight_slalom", "dense_clutter"]

    print(f"  Scenarios: {scenario_names}")
    print(f"  Methods: {list(PAPER_METHODS.keys())}")
    print(f"  Trials per cell: {n_trials}")

    # cross_results[scenario][method] = mc_results
    cross_results = {}

    for scenario_name in scenario_names:
        print(f"\n  --- {scenario_name} ---")
        obstacles, start, goal = SCENARIOS[scenario_name]()

        mc = MonteCarloRunner(
            n_trials=n_trials,
            randomize_initial_state=True,
            randomize_obstacles=False,
            noise_std_pos=0.2,
            noise_std_obs=0.0,
            seed=42,
        )

        scenario_methods = {}
        for method_name, (display, factory) in PAPER_METHODS.items():
            t0 = time.time()
            mc_results, trial_data = mc.run(
                controller_factory=factory,
                base_obstacles=obstacles,
                base_start=start,
                base_goal=goal,
                max_steps=800,
                failure_analyzer=None,  # skip per-step analysis for speed
            )
            elapsed = time.time() - t0
            scenario_methods[method_name] = mc_results

            sr = mc_results.get("goal_reached", {}).get("mean", 0)
            co = mc_results.get("collision_count", {}).get("mean", 0)
            print(f"    {method_name:<25s}: {elapsed:.1f}s | "
                  f"success={sr:.1%} | collisions={co:.2f}")

        cross_results[scenario_name] = scenario_methods

    # ── Cross-scenario table ──
    table_lines = _format_cross_scenario_table(cross_results, scenario_names)
    print("\n".join(table_lines))
    save_table_txt(table_lines,
                   "Table 3: Cross-Scenario Comparison",
                   os.path.join(run_dir, "tables", "table_cross_scenario.txt"))

    # ── Heatmap figure ──
    _plot_cross_scenario_heatmap(cross_results, scenario_names,
                                 os.path.join(run_dir, "figures",
                                             "fig_cross_scenario_heatmap.pdf"))

    # ── Data ──
    export = {}
    for scenario_name in scenario_names:
        export[scenario_name] = {}
        for method_name, mc_results in cross_results[scenario_name].items():
            export[scenario_name][method_name] = {
                k: {kk: float(vv) if not isinstance(vv, np.ndarray) else vv.tolist()
                    for kk, vv in v.items()}
                for k, v in mc_results.items()
                if isinstance(v, dict) and "mean" in v
            }
    export["_metadata"] = {
        "experiment": "Part D — Cross-Scenario",
        "scenarios": scenario_names,
        "n_methods": len(PAPER_METHODS),
        "n_trials": n_trials,
        "seed": 42,
    }
    save_json(export, os.path.join(run_dir, "data", "cross_scenario.json"))

    # CSV
    csv_rows = []
    for scenario_name in scenario_names:
        for method_name in PAPER_METHODS:
            mc_results = cross_results[scenario_name][method_name]
            row = {"scenario": scenario_name, "method": method_name}
            for metric in ["goal_reached", "collision_count", "min_obs_distance",
                          "path_efficiency"]:
                if metric in mc_results:
                    row[metric] = mc_results[metric]["mean"]
                    row[f"{metric}_std"] = mc_results[metric]["std"]
            csv_rows.append(row)
    _save_csv(csv_rows, os.path.join(run_dir, "data", "cross_scenario.csv"))

    return cross_results


def _format_cross_scenario_table(cross_results, scenario_names):
    """Format cross-scenario comparison table."""
    lines = []
    metrics = ["goal_reached", "collision_count", "min_obs_distance", "path_efficiency"]
    metric_labels = {
        "goal_reached": "Success Rate",
        "collision_count": "Avg Collisions",
        "min_obs_distance": "Min Obs Dist [m]",
        "path_efficiency": "Path Efficiency",
    }

    for metric in metrics:
        label = metric_labels.get(metric, metric)
        lines.append(f"\n  {label}:")
        header = f"  {'Method':<27s} " + "".join(f"{s:<25s}" for s in scenario_names)
        lines.append(header)
        lines.append("  " + "-" * (27 + 25 * len(scenario_names)))

        for method_name in PAPER_METHODS:
            row = f"  {method_name:<27s} "
            for scenario_name in scenario_names:
                mc = cross_results[scenario_name].get(method_name, {})
                if metric in mc:
                    m = mc[metric]["mean"]
                    s = mc[metric]["std"]
                    row += f"{m:.3f} +/- {s:.3f}     "
                else:
                    row += f"{'N/A':>20s}     "
            lines.append(row)

    lines.append("")
    return lines


def _plot_cross_scenario_heatmap(cross_results, scenario_names, save_path):
    """Heatmap: rows=methods, cols=scenarios, cells=success_rate."""
    method_names = list(PAPER_METHODS.keys())
    n_methods = len(method_names)
    n_scenarios = len(scenario_names)

    success = np.zeros((n_methods, n_scenarios))
    min_dist = np.zeros((n_methods, n_scenarios))

    for i, method_name in enumerate(method_names):
        for j, scenario_name in enumerate(scenario_names):
            mc = cross_results[scenario_name].get(method_name, {})
            success[i, j] = mc.get("goal_reached", {}).get("mean", 0)
            min_dist[i, j] = mc.get("min_obs_distance", {}).get("mean", 0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Cross-Scenario Evaluation", fontweight="bold", fontsize=13)

    # Success rate heatmap
    im1 = ax1.imshow(success, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
    ax1.set_xticks(range(n_scenarios))
    ax1.set_xticklabels([s.replace('_', '\n') for s in scenario_names], fontsize=9)
    ax1.set_yticks(range(n_methods))
    ax1.set_yticklabels(method_names, fontsize=9)
    ax1.set_title("Success Rate")
    for i in range(n_methods):
        for j in range(n_scenarios):
            ax1.text(j, i, f'{success[i,j]:.2f}', ha='center', va='center',
                    fontsize=9, fontweight='bold',
                    color='white' if success[i,j] < 0.5 else 'black')
    plt.colorbar(im1, ax=ax1)

    # Min distance heatmap
    im2 = ax2.imshow(min_dist, aspect='auto', cmap='Blues')
    ax2.set_xticks(range(n_scenarios))
    ax2.set_xticklabels([s.replace('_', '\n') for s in scenario_names], fontsize=9)
    ax2.set_yticks(range(n_methods))
    ax2.set_yticklabels(method_names, fontsize=9)
    ax2.set_title("Min Obstacle Distance [m]")
    for i in range(n_methods):
        for j in range(n_scenarios):
            ax2.text(j, i, f'{min_dist[i,j]:.2f}', ha='center', va='center',
                    fontsize=9, fontweight='bold')
    plt.colorbar(im2, ax=ax2)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Figure saved: {save_path}")
    plt.close(fig)


# ==============================================================================
# Part B Runner (delegates to theorem_verification module)
# ==============================================================================

def run_part_b_theorem1_verification(args, run_dir):
    """Run theorem verification via theorem_verification module."""
    print("\n" + "=" * 70)
    print("  PART B: Theorem 1 Verification — Per-Step Barrier Metrics")
    print("=" * 70)

    from experiments.theorem_verification import (
        run_verification,
        plot_h_vs_epsilon, plot_delta_vs_conflict,
        plot_psi1_trajectory, plot_combined_dashboard,
    )

    if args.scenario_override:
        scenario_names = [args.scenario_override]
    else:
        scenario_names = ["forced_relaxation", "oscillation_trap",
                         "tight_slalom", "dense_clutter"]

    print(f"  Scenarios: {scenario_names}")

    all_summaries = {}
    csv_all_rows = []

    for scenario_name in scenario_names:
        print(f"\n  --- {scenario_name} ---")
        scenario_fn = SCENARIOS[scenario_name]

        obstacles, start, goal = scenario_fn()
        logger, env = run_verification(
            scenario_fn, scenario_name, run_dir, max_steps=args.max_steps or 800)

        # Plots
        tag = scenario_name
        plot_h_vs_epsilon(logger, obstacles,
                          os.path.join(run_dir, "figures",
                                      f"fig_thm1_h_vs_epsilon_{tag}.pdf"))
        plot_delta_vs_conflict(logger,
                               os.path.join(run_dir, "figures",
                                           f"fig_thm1_delta_vs_conflict_{tag}.pdf"))
        plot_psi1_trajectory(logger, obstacles,
                            os.path.join(run_dir, "figures",
                                        f"fig_thm1_psi1_{tag}.pdf"))
        plot_combined_dashboard(logger, obstacles,
                                os.path.join(run_dir, "figures",
                                            f"fig_thm1_dashboard_{tag}.pdf"))

        summary = logger.summary()
        summary["goal_reached"] = env.goal_reached
        all_summaries[scenario_name] = summary

        # JSON
        data_dict = logger.to_dict()
        data_dict["scenario"] = scenario_name
        data_dict["goal_reached"] = env.goal_reached
        data_dict["collision_count"] = env.collision_count
        save_json(data_dict, os.path.join(run_dir, "data",
                                          f"theorem1_{tag}.json"))

        # CSV — one row per step
        n_steps = len(logger.steps)
        t = np.array(logger.steps) * 0.05
        for i in range(n_steps):
            row = {
                "scenario": scenario_name,
                "step": logger.steps[i],
                "time": float(t[i]) if i < len(t) else logger.steps[i] * 0.05,
                "h_min": logger.h_min[i],
                "delta": logger.deltas[i],
                "conflict": logger.conflicts[i],
                "epsilon": logger.epsilon,
                "bound_satisfied": int(logger.bound_satisfied[i]),
                "control_norm": logger.control_norms[i],
                "velocity_norm": logger.velocity_norms[i],
            }
            # Per-obstacle columns
            h_vals = logger.h_values[i] if i < len(logger.h_values) else []
            for oi, hv in enumerate(h_vals):
                row[f"h_{oi}"] = float(hv)
            psi_vals = logger.psi1_values[i] if i < len(logger.psi1_values) else []
            for oi, pv in enumerate(psi_vals):
                row[f"psi1_{oi}"] = float(pv)
            csv_all_rows.append(row)

    # Per-scenario CSV
    for scenario_name in scenario_names:
        scenario_rows = [r for r in csv_all_rows if r["scenario"] == scenario_name]
        _save_csv(scenario_rows, os.path.join(run_dir, "data",
                                              f"theorem1_{scenario_name}.csv"))

    # Cross-scenario summary table
    summary_lines = _format_theorem1_summary(all_summaries)
    print("\n".join(summary_lines))
    save_table_txt(summary_lines,
                   "Table S2: Theorem 1 Verification — Cross-Scenario Summary",
                   os.path.join(run_dir, "tables", "table_theorem1_summary.txt"))

    save_json(all_summaries, os.path.join(run_dir, "data",
                                          "theorem1_summary.json"))

    return all_summaries


def _format_theorem1_summary(all_summaries):
    """Format Theorem 1 cross-scenario summary table."""
    lines = []
    lines.append("")
    lines.append("Theorem 1 (Relaxed Forward Invariance): h_i(t) >= -epsilon for all i, t")
    lines.append("")
    header = (f"{'Scenario':<22s}  {'Steps':>6s}  {'Goal':>6s}  "
              f"{'epsilon':>10s}  {'Thm1':>6s}  {'Bound%':>8s}  "
              f"{'Worst h':>10s}  {'Margin':>10s}")
    lines.append(header)
    lines.append("-" * len(header))

    for scenario_name, s in all_summaries.items():
        if "error" in s:
            lines.append(f"{scenario_name:<22s}  ERROR: {s['error']}")
            continue
        lines.append(
            f"{scenario_name:<22s}  {s['total_steps']:>6d}  "
            f"{'YES' if s.get('goal_reached', False) else 'NO':>6s}  "
            f"{s['epsilon']:>10.4f}  "
            f"{'YES' if s['theorem_1_holds'] else 'NO':>6s}  "
            f"{s['bound_satisfied_frac']:>7.1%}  "
            f"{s['h_min_worst']:>10.4f}  {s['margin_to_bound']:>10.4f}"
        )

    lines.append("")
    return lines


# ==============================================================================
# Helpers
# ==============================================================================

def _copy_obstacles(obstacles):
    """Deep-copy obstacle list."""
    return [dict(o) for o in obstacles]


def _save_csv(rows, path):
    """Save list of dicts as CSV."""
    if not rows:
        print(f"  [WARNING] No rows for CSV: {path}")
        return
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  CSV saved: {path}")


def _write_summary_txt(run_dir, part_results):
    """Write a one-page SUMMARY.txt overview."""
    lines = []
    lines.append("=" * 70)
    lines.append("  PAPER EXPERIMENT SUMMARY")
    lines.append("=" * 70)
    lines.append(f"  Run: {os.path.basename(run_dir)}")
    lines.append("")

    for part_name, msg in part_results.items():
        lines.append(f"  {part_name}: {msg}")

    lines.append("")
    lines.append("  Output Structure:")
    lines.append(f"    {run_dir}/")
    for sub in ["figures", "tables", "data"]:
        sub_path = os.path.join(run_dir, sub)
        if os.path.exists(sub_path):
            lines.append(f"      {sub}/")
            for f in sorted(os.listdir(sub_path)):
                lines.append(f"        {f}")

    lines.append("")
    lines.append("=" * 70)

    with open(os.path.join(run_dir, "SUMMARY.txt"), 'w') as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Summary written: {run_dir}/SUMMARY.txt")


# ==============================================================================
# Main
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Paper Experiment Pipeline — Bounded Relaxed Safety Framework")
    parser.add_argument("--quick", action="store_true",
                        help="Reduced trials for development (5 trials)")
    parser.add_argument("--parts", type=str, default="A,B,C,D",
                        help="Which parts to run (comma-separated: A,B,C,D)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Override output root directory")
    parser.add_argument("--scenario", type=str, default=None, dest="scenario_override",
                        help="Override scenario for Part B (single scenario)")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Override max steps for Part B")
    args = parser.parse_args()

    parts_to_run = set(p.strip() for p in args.parts.split(","))

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    print("=" * 70)
    print(f"  PAPER EXPERIMENT PIPELINE")
    print(f"  Started: {timestamp}")
    print(f"  Mode: {'QUICK' if args.quick else 'FULL'}")
    print(f"  Parts: {sorted(parts_to_run)}")
    print("=" * 70)

    # Output directory
    base_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "paper_results")
    run_dir = make_output_dirs(base_dir)
    print(f"  Output: {run_dir}")

    part_results = {}

    # Part A
    if "A" in parts_to_run:
        try:
            mc_results, comparison = run_part_a_baseline_comparison(args, run_dir)
            part_results["Part A"] = (f"4 methods compared on forced_relaxation. "
                                      f"FullMethod success={mc_results.get(PROPOSED_NAME, {}).get('goal_reached', {}).get('mean', 'N/A')}")
        except Exception as e:
            print(f"\n  [ERROR] Part A failed: {e}")
            import traceback
            traceback.print_exc()
            part_results["Part A"] = f"FAILED: {e}"

    # Part B
    if "B" in parts_to_run:
        try:
            summaries = run_part_b_theorem1_verification(args, run_dir)
            n_holds = sum(1 for s in summaries.values()
                         if s.get("theorem_1_holds", False))
            part_results["Part B"] = (f"Theorem 1 verified on {len(summaries)} scenarios. "
                                      f"Holds in {n_holds}/{len(summaries)}")
        except Exception as e:
            print(f"\n  [ERROR] Part B failed: {e}")
            import traceback
            traceback.print_exc()
            part_results["Part B"] = f"FAILED: {e}"

    # Part C
    if "C" in parts_to_run:
        try:
            sweep_results = run_part_c_theorem2_sensitivity(args, run_dir)
            part_results["Part C"] = f"delta_max sensitivity sweep complete ({len(sweep_results)} values)"
        except Exception as e:
            print(f"\n  [ERROR] Part C failed: {e}")
            import traceback
            traceback.print_exc()
            part_results["Part C"] = f"FAILED: {e}"

    # Part D
    if "D" in parts_to_run:
        try:
            cross_results = run_part_d_cross_scenario(args, run_dir)
            part_results["Part D"] = f"Cross-scenario evaluation complete ({len(cross_results)} scenarios x {len(PAPER_METHODS)} methods)"
        except Exception as e:
            print(f"\n  [ERROR] Part D failed: {e}")
            import traceback
            traceback.print_exc()
            part_results["Part D"] = f"FAILED: {e}"

    # Summary
    _write_summary_txt(run_dir, part_results)

    print(f"\n{'='*70}")
    print(f"  PIPELINE COMPLETE")
    print(f"  Output: {run_dir}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
