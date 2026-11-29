"""
Comprehensive SOTA Comparative Evaluation
===========================================

Multi-method, multi-scenario, multi-trial evaluation for 3D UAV
safety-critical control.

Methods compared (7 total):
    1. BaselineQP          — Standard HOCBF-CLF-QP (strict CBF)
    2. FixedSlackQP        — Fixed-penalty slack (no conflict awareness)
    3. RelaxedBarrierQP    — Fixed CBF relaxation (heuristic δ)
    4. PriorityQP          — Hierarchical safety-first QP
    5. MPC                 — Model Predictive Control (finite horizon)
    6. APF                 — Artificial Potential Field
    7. LearningCBF         — Learned policy + CBF safety filter
    8. AdaptiveQP (Ours)   — Conflict-aware bounded relaxed safety

Scenarios (5 total):
    1. Low-Conflict        — Convergence efficiency test
    2. High-Conflict       — Primary stress-test (goal behind obstacle)
    3. Narrow Passage      — Tests APF local-minima, MPC burden
    4. Dynamic Obstacle    — Online adaptability
    5. Disturbance         — Wind + noise robustness

Usage:
    python experiments/comprehensive_eval.py [--quick] [--scenario all]
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import argparse
import time

from evaluation.unified_runner import run_trials
from evaluation.metrics import EvaluationMetrics
from evaluation.statistical import (
    compute_statistics, compare_all_methods, format_results_table,
)
from evaluation.scenarios_extended import get_extended_scenario, SCENARIOS_EXTENDED

# Import all controllers
from controllers.baseline_qp_wrapper import BaselineQPController
from controllers.adaptive_qp_wrapper import AdaptiveQPController
from controllers.fixed_slack_qp import FixedSlackQP
from controllers.relaxed_barrier_qp import RelaxedBarrierQP
from controllers.priority_qp import PriorityQP
from controllers.mpc_controller import MPCController
from controllers.apf_controller import APFController
from controllers.learning_cbf import LearningCBF


# ==============================================================================
# Controller Factory Registry
# ==============================================================================

def _make_baseline(goal):
    return BaselineQPController(goal=goal, alpha1=2.0, alpha2=2.0, gamma=2.0,
                                alpha_v=1.0, u_max=8.0, safe_margin=0.5)

def _make_fixed_slack(goal):
    return FixedSlackQP(goal=goal, p_slack=100.0, alpha1=2.0, alpha2=2.0,
                        gamma=2.0, alpha_v=1.0, u_max=8.0, safe_margin=0.5)

def _make_relaxed_barrier(goal):
    return RelaxedBarrierQP(goal=goal, delta_fixed=0.2, p_slack=10.0,
                            alpha1=2.0, alpha2=2.0, gamma=2.0, alpha_v=1.0,
                            u_max=8.0, safe_margin=0.5)

def _make_priority(goal):
    return PriorityQP(goal=goal, p_slack=100.0, alpha1=2.0, alpha2=2.0,
                      gamma=2.0, alpha_v=1.0, u_max=8.0, safe_margin=0.5)

def _make_mpc(goal):
    return MPCController(goal=goal, horizon=8, dt=0.05, Q_pos=10.0,
                         Q_vel=1.0, R=0.1, v_max=5.0, a_max=8.0,
                         safe_margin=0.5, k_drag=0.1)

def _make_apf(goal):
    return APFController(goal=goal, k_att=2.0, k_rep=5.0, k_damp=3.0,
                         rep_range=3.0, rep_epsilon=0.1, a_max=8.0)

def _make_learning_cbf(goal):
    return LearningCBF(goal=goal, Kp=2.0, Kd=1.5, alpha1=2.0, alpha2=2.0,
                       u_max=8.0, safe_margin=0.5, noise_std=0.05)

def _make_adaptive(goal):
    return AdaptiveQPController(
        goal=goal, delta_max=0.4, k_conflict=2.0, p_base=10.0, beta=2.0,
        alpha1=2.0, alpha2=2.0, gamma=2.0, alpha_v=1.0, u_max=8.0,
        safe_margin=0.5, d_safe=0.5, d_collision=0.0, smoothness_weight=0.3,
    )


ALL_METHODS = {
    "BaselineQP":          ("Standard CLF-CBF-QP", _make_baseline),
    "FixedSlackQP":        ("Fixed Slack QP", _make_fixed_slack),
    "RelaxedBarrierQP":    ("Relaxed Barrier (fixed δ)", _make_relaxed_barrier),
    "PriorityQP":          ("Priority-Based QP", _make_priority),
    "MPC":                 ("Model Predictive Control", _make_mpc),
    "APF":                 ("Artificial Potential Field", _make_apf),
    "LearningCBF":         ("Learning + CBF Filter", _make_learning_cbf),
    "AdaptiveQP (Ours)":   ("Bounded Relaxed Safety", _make_adaptive),
}


# ==============================================================================
# Main Evaluation
# ==============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: fewer trials (3 instead of 20)")
    parser.add_argument("--scenario", type=str, default="all",
                        help="Scenario name or 'all'")
    parser.add_argument("--methods", type=str, default="all",
                        help="Comma-separated method names or 'all'")
    args = parser.parse_args()

    n_trials = 3 if args.quick else 50
    scenario_names = (list(SCENARIOS_EXTENDED.keys()) if args.scenario == "all"
                      else [args.scenario])

    if args.methods == "all":
        method_names = list(ALL_METHODS.keys())
    else:
        method_names = [m.strip() for m in args.methods.split(",")]

    print("=" * 70)
    print("  COMPREHENSIVE SOTA COMPARATIVE EVALUATION")
    print("  " + "=" * 66)
    print(f"  Methods:  {len(method_names)}")
    print(f"  Scenarios: {len(scenario_names)}")
    print(f"  Trials per: {n_trials}")
    print(f"  Total episodes: {len(method_names) * len(scenario_names) * n_trials}")
    print("=" * 70)

    all_results = {}  # {scenario: {method: {metric: [values]}}}

    for scenario_name in scenario_names:
        obstacles, start, goal, display_name, has_dyn, has_wind = \
            get_extended_scenario(scenario_name)

        print(f"\n{'='*70}")
        print(f"  Scenario: {display_name}")
        print(f"  Obstacles: {len(obstacles)}, Dynamic: {has_dyn}, Wind: {has_wind}")
        print(f"{'='*70}")

        scenario_results = {}

        for method_name in method_names:
            display_m, factory = ALL_METHODS[method_name]
            print(f"\n  [{method_name}] Running {n_trials} trials...")

            t_start = time.time()
            all_eval, summaries = run_trials(
                controller_factory=factory,
                scenario_fn=lambda: (obstacles, start, goal),
                n_trials=n_trials,
                scenario_has_dynamic=has_dyn,
                scenario_has_wind=has_wind,
                max_steps=800,
            )
            elapsed = time.time() - t_start

            # Collect metrics across trials
            metric_values = _collect_metric_values(all_eval)
            scenario_results[method_name] = metric_values

            # Quick summary
            success_rate = np.mean([s["goal_reached"] for s in summaries])
            collision_rate = np.mean([s["collision_count"] for s in summaries])
            print(f"    Done in {elapsed:.1f}s | Success: {success_rate:.1%} | "
                  f"Collisions: {collision_rate:.2f}/episode")

        all_results[scenario_name] = scenario_results

    # ==================================================================
    # Cross-Scenario Analysis
    # ==================================================================
    _print_comprehensive_analysis(all_results, method_names, scenario_names)
    _plot_comprehensive_comparison(all_results, method_names, scenario_names)


def _collect_metric_values(all_eval_metrics):
    """Collect metric values across trials into {metric: [values]}."""
    metric_keys = [
        "min_obs_distance", "collision_count", "collision_rate",
        "barrier_violation", "barrier_violation_steps",
        "goal_reached", "final_distance", "path_length",
        "path_efficiency", "convergence_steps", "control_energy",
        "control_jerk", "velocity_oscillation",
        "avg_solve_time", "max_solve_time",
        "avg_conflict", "peak_conflict", "high_conflict_frac",
        "avg_relaxation", "avg_adaptive_penalty",
    ]
    result = {k: [] for k in metric_keys}
    for em in all_eval_metrics:
        all_m = em.compute_all()
        for k in metric_keys:
            result[k].append(all_m.get(k, 0.0))
    return result


def _print_comprehensive_analysis(all_results, method_names, scenario_names):
    """Print multi-dimensional research-level analysis."""
    from evaluation.scoring import (
        ResearchScoringFramework, MetricCategory,
        format_category_table, format_tradeoff_report,
        analyze_tradeoffs,
    )

    print("\n" + "=" * 70)
    print("  COMPREHENSIVE MULTI-DIMENSIONAL ANALYSIS")
    print("=" * 70)

    for scenario_name in scenario_names:
        scenario_results = all_results[scenario_name]
        display_name = SCENARIOS_EXTENDED[scenario_name][0]
        print(f"\n{'─'*70}")
        print(f"  Scenario: {display_name}")
        print(f"{'─'*70}")

        # Compute mean metrics for each method
        all_means = {}
        for method_name in method_names:
            if method_name in scenario_results:
                all_means[method_name] = {
                    key: np.mean(values) if values else 0.0
                    for key, values in scenario_results[method_name].items()
                }

        if not all_means:
            continue

        # Build scoring framework
        baseline_name = "AdaptiveQP (Ours)"
        if baseline_name not in all_means:
            baseline_name = list(all_means.keys())[0]

        framework = ResearchScoringFramework(baseline_name=baseline_name)
        baseline_means = all_means.get(baseline_name, {})

        profiles = []
        for name in all_means:
            profile = framework.profile_method(name, all_means[name], baseline_means)
            profiles.append(profile)

        # Category table
        print(format_category_table(profiles))

        # Pareto analysis
        print(f"\n  Pareto Frontier (Safety vs Efficiency):")
        framework.compute_pareto_front(profiles)
        for p in profiles:
            marker = "◆" if p.is_pareto_optimal else " "
            safety_flag = " !!" if p.safety_violated else ""
            print(f"    {marker} {p.name:<25s} Pareto rank={p.pareto_rank}{safety_flag}")

        # Tradeoff analysis
        tradeoff_analyses = analyze_tradeoffs(profiles, all_means)
        print(f"\n{format_tradeoff_report(tradeoff_analyses)}")

        # Key metrics raw values (for supplementary material)
        print(f"\n  Key Metrics (Raw Values):")
        key_metrics = [
            ("goal_reached", "Success Rate"),
            ("collision_rate", "Collision Rate"),
            ("barrier_violation", "CBF Violation"),
            ("path_efficiency", "Path Efficiency"),
            ("control_energy", "Control Energy"),
            ("control_jerk", "Control Jerk"),
            ("avg_solve_time", "QP Solve Time [s]"),
        ]
        for metric_key, display in key_metrics:
            print(f"\n    {display}:")
            for method_name in method_names:
                values = scenario_results.get(method_name, {}).get(metric_key, [])
                if values:
                    stats = compute_statistics(values)
                    print(f"      {method_name:<22s}: "
                          f"{stats['mean']:.4f} ± {stats['std']:.4f}")


def _plot_comprehensive_comparison(all_results, method_names, scenario_names):
    """Generate comprehensive comparison plots including Pareto frontier."""
    from evaluation.scoring import (
        ResearchScoringFramework, MetricCategory, METRIC_REGISTRY,
    )
    from evaluation.pareto_visualization import (
        plot_pareto_frontier, plot_radar_chart, plot_category_bars,
    )

    primary_scenario = "high_conflict"
    if primary_scenario not in all_results:
        primary_scenario = list(all_results.keys())[0]

    scenario_results = all_results[primary_scenario]

    # ── Compute profiles for Pareto/Radar ──
    all_means = {}
    for method_name in method_names:
        if method_name in scenario_results:
            all_means[method_name] = {
                key: np.mean(values) if values else 0.0
                for key, values in scenario_results[method_name].items()
            }

    baseline_name = "AdaptiveQP (Ours)"
    if baseline_name not in all_means:
        baseline_name = list(all_means.keys())[0]

    framework = ResearchScoringFramework(baseline_name=baseline_name)
    baseline_means = all_means.get(baseline_name, {})
    profiles = [framework.profile_method(n, all_means[n], baseline_means)
                for n in all_means]

    # ── Bar chart comparison ──
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Comprehensive SOTA Comparison — {SCENARIOS_EXTENDED[primary_scenario][0]}",
                 fontsize=13, fontweight="bold")

    metrics_to_plot = [
        ("goal_reached", "Success Rate", axes[0, 0], True),
        ("collision_count", "Collision Count", axes[0, 1], False),
        ("min_obs_distance", "Min Obstacle Distance [m]", axes[0, 2], True),
        ("path_efficiency", "Path Efficiency", axes[1, 0], True),
        ("control_jerk", "Control Smoothness (Jerk)", axes[1, 1], False),
        ("avg_solve_time", "Avg Solve Time [ms]", axes[1, 2], False),
    ]

    method_labels = [m.replace(" (Ours)", "\n(Ours)") for m in method_names]
    colors = ['gray'] * (len(method_names) - 1) + ['#2196F3']

    for metric_key, ylabel, ax, _ in metrics_to_plot:
        means = []
        stds = []
        labels_present = []

        for i, method_name in enumerate(method_names):
            if method_name in scenario_results:
                values = scenario_results[method_name].get(metric_key, [])
                if values:
                    if metric_key == "avg_solve_time":
                        values = [v * 1000 for v in values]
                    stats = compute_statistics(values)
                    means.append(stats["mean"])
                    stds.append(stats["std"])
                    labels_present.append(method_labels[i])

        x = np.arange(len(means))
        bars = ax.bar(x, means, yerr=stds, capsize=4,
                      color=[colors[method_names.index(
                          m.replace("\n(Ours)", " (Ours)"))] for m in labels_present],
                      edgecolor='black', linewidth=0.5)

        if len(bars) > 0:
            bars[-1].set_edgecolor('#1565C0')
            bars[-1].set_linewidth(2.5)

        ax.set_xticks(x)
        ax.set_xticklabels(labels_present, rotation=30, ha='right', fontsize=7)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.show()

    # ── Pareto Frontier ──
    plot_pareto_frontier(profiles, highlight_name=baseline_name)

    # ── Radar Chart ──
    plot_radar_chart(profiles, highlight_name=baseline_name)

    # ── Category Bars ──
    plot_category_bars(profiles)


if __name__ == "__main__":
    main()
