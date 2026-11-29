"""
Theorem 2 Sensitivity Experiment — Corrected Metrics
=====================================================
Separates initial-condition feasibility from runtime trajectory safety.

Metrics (per-trial):
  initial_feasible      : h(0) >= 0  (excludes initial perturbation artifact)
  runtime_h_min         : min_{t>0} h(t)
  runtime_cbf_viol_frac : fraction of t>0 steps with h(t) < 0
  runtime_budget_cons   : max(0, -runtime_h_min) / epsilon
  goal_reached          : reached goal within max_steps
  min_obs_distance      : minimum physical distance to any obstacle

Panels:
  (a) Min Obstacle Distance — physical safety (Theorem 2)
  (b) Runtime h_min — barrier function degradation (excludes t=0)
  (c) Goal Rate + Initial Feasibility Rate
  (d) Runtime Budget Consumption — safety budget usage
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

from dynamics.double_integrator_3d import DoubleIntegrator3D
from simulation.environment_3d import UAV3DEnvironment
from simulation.scenarios import (
    scenario_forced_relaxation, scenario_oscillation_trap,
    scenario_tight_slalom, scenario_dense_clutter,
)
from controllers.adaptive_qp_wrapper import AdaptiveQPController

_SHARED_KWARGS = dict(
    k_conflict=2.0, p_base=10.0, beta=2.0,
    alpha1=2.0, alpha2=2.0, gamma=2.0, alpha_v=1.0, u_max=8.0,
    safe_margin=0.25, d_safe=0.25, d_collision=0.0, smoothness_weight=0.3,
    k_p=1.0, k_d=2.0, k_circ=3.0,
)

# ============================================================================
# Scenario nominal margin analysis
# ============================================================================

def analyze_scenario_margin(scenario_fn, name, sigma_pos=0.2):
    """Compute nominal h(0) and perturbation sensitivity."""
    obstacles, start, goal = scenario_fn()
    margins = []
    for obs in obstacles:
        center = np.asarray(obs["pos"])
        radius = obs["radius"]
        dist = np.linalg.norm(start[:3] - center)
        h = dist - radius - 0.25
        margins.append(h)
    h0_nominal = min(margins)
    worst_obs_idx = int(np.argmin(margins))

    # Perturbation effect
    np.random.seed(42)
    h0_samples = []
    for _ in range(10000):
        start_p = start.copy()
        start_p[:3] += np.random.randn(3) * sigma_pos
        min_h = float('inf')
        for obs in obstacles:
            center = np.asarray(obs["pos"])
            dist = np.linalg.norm(start_p[:3] - center)
            h = dist - obs["radius"] - 0.25
            min_h = min(min_h, h)
        h0_samples.append(min_h)
    h0_samples = np.array(h0_samples)
    pct_negative = np.mean(h0_samples < 0) * 100

    return {
        "scenario": name,
        "h0_nominal": float(h0_nominal),
        "perturb_sigma": sigma_pos,
        "perturb_ratio": sigma_pos / max(abs(h0_nominal), 1e-9),
        "pct_h0_negative": float(pct_negative),
        "worst_obs_idx": worst_obs_idx,
        "num_obstacles": len(obstacles),
    }


def run_one_trial(scenario_fn, delta_max, seed, max_steps=600):
    """Run a single trial with corrected metrics (separate t=0 from t>0)."""
    np.random.seed(seed)
    obstacles, start, goal = scenario_fn()

    start_perturbed = start.copy()
    start_perturbed[:3] += np.random.randn(3) * 0.2
    start_perturbed[3:6] += np.random.randn(3) * 0.1

    dynamics = DoubleIntegrator3D(dt=0.05, v_max=5.0, a_max=8.0, k_drag=0.1)
    env = UAV3DEnvironment(
        dynamics=dynamics, obstacles=obstacles,
        start=start_perturbed, goal=goal.copy(),
        d_safe=0.25, d_collision=0.0,
        goal_tolerance=0.3, max_steps=max_steps,
    )

    kwargs = dict(_SHARED_KWARGS)
    kwargs["delta_max"] = float(delta_max)
    kwargs["d_safe"] = 0.25
    kwargs["d_collision"] = 0.0
    controller = AdaptiveQPController(
        goal=goal, **kwargs,
        enable_relaxation=True, enable_conflict_aware=True,
        enable_circulation=True, enable_smoothness=True,
        strict_safety_check=False,
    )
    controller.reset()
    env.reset()

    # --- Step 0: initial condition ---
    obs_state = env.get_observation()
    current_obs = [dict(o) for o in obstacles]
    _, ctrl_metrics_0 = controller.compute_control(obs_state, current_obs)
    h_vals_0 = ctrl_metrics_0.get("h_values", [])
    h0 = min(h_vals_0) if h_vals_0 else ctrl_metrics_0.get("barrier_value_min", 0)
    initial_feasible = 1.0 if h0 >= -1e-9 else 0.0

    # Take step 0
    u, _ = controller.compute_control(obs_state, current_obs)
    _, info = env.step(u)

    h_min_history = [h0]          # t=0 value
    conflict_history = []
    delta_history = []
    min_dist_history = [info.get("min_obstacle_distance", 999.0)]
    pos_history = [env.get_true_state()[:3].copy()]

    # --- Steps t > 0 ---
    for step in range(1, max_steps):
        obs_state = env.get_observation()
        current_obs = [dict(o) for o in obstacles]
        u, ctrl_metrics = controller.compute_control(obs_state, current_obs)
        _, info = env.step(u)

        h_vals = ctrl_metrics.get("h_values", [])
        h_min = min(h_vals) if h_vals else ctrl_metrics.get("barrier_value_min", 0)
        h_min_history.append(h_min)
        conflict_history.append(ctrl_metrics.get("conflict_level", 0))
        delta_history.append(ctrl_metrics.get("delta", 0))
        min_dist_history.append(info.get("min_obstacle_distance", 999.0))
        pos_history.append(env.get_true_state()[:3].copy())

        if env.is_done():
            break

    # --- Runtime metrics (all trials) ---
    h_runtime = np.array(h_min_history[1:]) if len(h_min_history) > 1 else np.array([0.0])
    runtime_h_min = float(np.min(h_runtime)) if len(h_runtime) > 0 else 0.0
    runtime_viol_count = float(np.sum(h_runtime < -1e-9))
    runtime_total = len(h_runtime)
    runtime_viol_frac = runtime_viol_count / runtime_total if runtime_total > 0 else 0.0

    epsilon = delta_max / (2.0 * 2.0)
    runtime_viol_mag = max(0.0, -runtime_h_min)
    runtime_budget = runtime_viol_mag / epsilon if epsilon > 1e-9 else 0.0

    # --- Runtime metrics (feasible-only: only trials where h(0) >= 0) ---
    if initial_feasible:
        rt_h_min_feas = runtime_h_min
        rt_viol_feas = runtime_viol_frac
        rt_budget_feas = runtime_budget
    else:
        rt_h_min_feas = None
        rt_viol_feas = None
        rt_budget_feas = None

    # All-step metrics (for comparison with old definition)
    h_all = np.array(h_min_history)
    all_h_min = float(np.min(h_all))
    all_viol_frac = float(np.mean(h_all < -1e-9))

    path_len = sum(np.linalg.norm(pos_history[i] - pos_history[i-1])
                   for i in range(1, len(pos_history)))
    direct = np.linalg.norm(goal - start[:3])
    path_eff = direct / path_len if path_len > 1e-6 else 0.0

    return {
        # --- Initial condition ---
        "initial_feasible": initial_feasible,
        "h0": float(h0),
        # --- Runtime (all trials) ---
        "runtime_h_min": runtime_h_min,
        "runtime_cbf_viol_frac": runtime_viol_frac,
        "runtime_budget_cons": runtime_budget,
        # --- Runtime (feasible-only, None if infeasible initial) ---
        "rt_h_min_feas": rt_h_min_feas,
        "rt_viol_feas": rt_viol_feas,
        "rt_budget_feas": rt_budget_feas,
        # --- Physical safety ---
        "goal_reached": float(env.goal_reached),
        "collision_count": float(env.collision_count),
        "min_obs_distance": float(np.min(min_dist_history)),
        "path_efficiency": path_eff,
        "convergence_steps": len(h_min_history),
        # --- Old (all-step) metrics for comparison ---
        "all_h_min": all_h_min,
        "all_viol_frac": all_viol_frac,
        # --- Auxiliary ---
        "epsilon": epsilon,
        "conflict_mean": float(np.mean(conflict_history)) if conflict_history else 0.0,
        "delta_mean": float(np.mean(delta_history)) if delta_history else 0.0,
    }


def run_sensitivity(scenario_fn, scenario_name, n_trials=10):
    """Sweep delta_max for one scenario, return aggregated results."""
    delta_critical = 1.0
    delta_values = np.concatenate([
        np.linspace(0.0, 0.8, 5),
        np.linspace(0.85, 1.3, 10),
        np.linspace(1.4, 2.0, 4),
    ])
    delta_values = np.unique(np.round(delta_values, 3))

    print(f"\n{'='*60}")
    print(f"  Scenario: {scenario_name}")
    print(f"  delta_max: {len(delta_values)} values in [{delta_values[0]:.2f}, {delta_values[-1]:.2f}]")
    print(f"  Trials per value: {n_trials}")
    print(f"  delta_critical = {delta_critical:.2f}")

    results = {}
    for d_val in delta_values:
        trial_metrics = []
        for trial in range(n_trials):
            seed = trial * 42 + int(d_val * 1000)
            metrics = run_one_trial(scenario_fn, d_val, seed)
            trial_metrics.append(metrics)

        agg = {}
        for key in trial_metrics[0]:
            vals = [m[key] for m in trial_metrics]
            # Filter None for feasible-only metrics
            if key.startswith("rt_") and key.endswith("_feas"):
                vals_filt = [v for v in vals if v is not None]
                if len(vals_filt) > 0:
                    agg[key] = float(np.mean(vals_filt))
                    agg[f"{key}_std"] = float(np.std(vals_filt)) if len(vals_filt) > 1 else 0.0
                else:
                    agg[key] = float('nan')
                    agg[f"{key}_std"] = float('nan')
            else:
                agg[key] = float(np.mean(vals))
                agg[f"{key}_std"] = float(np.std(vals)) if len(vals) > 1 else 0.0
        results[float(d_val)] = agg

        print(f"  delta={d_val:.3f}: init_feas={agg['initial_feasible']:.2f}, "
              f"goal={agg['goal_reached']:.2f}, "
              f"rt_h_min={agg['runtime_h_min']:.4f}, "
              f"rt_viol={agg['runtime_cbf_viol_frac']:.3f}, "
              f"min_dist={agg['min_obs_distance']:.4f}, "
              f"rt_budget={agg['runtime_budget_cons']:.3f}")

    return results, delta_critical


# ============================================================================
# Strict CBF diagnostic
# ============================================================================

def print_strict_cbf_diagnostic(all_results):
    """Verify strict CBF (delta=0): runtime_h_min >= 0 when conditioned on h(0) >= 0."""
    print(f"\n{'='*70}")
    print("  STRICT CBF DIAGNOSTIC (delta_max = 0)")
    print("  Conditioned on initial_feasible = 1 (h(0) >= 0)")
    print(f"{'='*70}")

    for sname, (results, _) in all_results.items():
        r0 = results[0.0]
        init_feas = r0['initial_feasible']
        rt_h_all = r0['runtime_h_min']
        rt_h_feas = r0.get('rt_h_min_feas', float('nan'))
        rt_viol_all = r0['runtime_cbf_viol_frac']
        rt_viol_feas = r0.get('rt_viol_feas', float('nan'))

        consistent = "YES" if (np.isnan(rt_h_feas) or rt_h_feas >= -1e-6) else "NO — VIOLATION"

        print(f"\n  [{sname}]")
        print(f"    Initial Feasibility Rate:      {init_feas:.2f} ({init_feas*100:.0f}% of trials)")
        print(f"    Runtime h_min (all trials):    {rt_h_all:.4f}")
        print(f"    Runtime h_min (feasible only): {rt_h_feas:.4f}" if not np.isnan(rt_h_feas) else f"    Runtime h_min (feasible only): N/A (no feasible trials)")
        print(f"    Runtime Viol% (all trials):    {rt_viol_all*100:.2f}%")
        print(f"    Runtime Viol% (feasible only): {rt_viol_feas*100:.2f}%" if not np.isnan(rt_viol_feas) else f"    Runtime Viol% (feasible only): N/A")
        print(f"    Theorem consistent?            {consistent}")

        if not np.isnan(rt_h_feas) and rt_h_feas < -1e-6:
            print(f"    *** VIOLATION: strict CBF failed even with h(0)>=0! ***")
        elif init_feas < 1.0:
            print(f"    NOTE: {(1-init_feas)*100:.0f}% trials excluded (h(0)<0 from MC perturbation)")


# ============================================================================
# Plotting
# ============================================================================

def plot_improved_sensitivity(all_results, scenario_margins, delta_critical, save_path):
    """5-panel figure (2x3 with last hidden) with corrected metrics."""
    setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(24, 12))
    (ax1, ax2, ax3), (ax4, ax5, ax6) = axes
    ax6.set_visible(False)

    colors = {
        'forced_relaxation': '#2196F3',
        'oscillation_trap': '#FF9800',
        'tight_slalom': '#4CAF50',
        'dense_clutter': '#9C27B0',
    }
    markers = {'forced_relaxation': 'o', 'oscillation_trap': 's',
               'tight_slalom': '^', 'dense_clutter': 'D'}

    for scenario_name, (results, _) in all_results.items():
        d_vals = np.array(sorted(results.keys()))
        color = colors.get(scenario_name, 'gray')
        marker = markers.get(scenario_name, 'x')
        label = scenario_name.replace('_', ' ').title()

        # Extract corrected metrics
        min_dist = np.array([results[v]["min_obs_distance"] for v in d_vals])
        min_dist_std = np.array([results[v].get("min_obs_distance_std", 0) for v in d_vals])
        rt_h_min = np.array([results[v]["runtime_h_min"] for v in d_vals])
        rt_h_min_std = np.array([results[v].get("runtime_h_min_std", 0) for v in d_vals])
        goal = np.array([results[v]["goal_reached"] for v in d_vals])
        init_feas = np.array([results[v]["initial_feasible"] for v in d_vals])
        rt_budget = np.array([results[v]["runtime_budget_cons"] for v in d_vals])
        rt_budget_std = np.array([results[v].get("runtime_budget_cons_std", 0) for v in d_vals])
        rt_viol = np.array([results[v]["runtime_cbf_viol_frac"] for v in d_vals])
        all_h_min = np.array([results[v]["all_h_min"] for v in d_vals])

        # (a) Min Obstacle Distance
        ax1.fill_between(d_vals, np.clip(min_dist - min_dist_std, 0, None),
                        min_dist + min_dist_std, alpha=0.10, color=color)
        ax1.plot(d_vals, min_dist, color=color, marker=marker,
                markersize=5, linewidth=1.8, label=label, alpha=0.85)
        ax1.set_xlabel(r'$\delta_{\max}$', fontsize=11)
        ax1.set_ylabel('Min Obstacle Distance [m]', fontsize=11)
        ax1.set_title(r'(a) Physical Safety: Min Obstacle Distance vs $\delta_{\max}$',
                      fontsize=12, fontweight='bold')
        ax1.axhline(y=0.25, color='green', linestyle='--', linewidth=1.0, alpha=0.5,
                   label=r'$d_{\mathrm{safe}}$')
        ax1.axhline(y=0.0, color='red', linestyle='--', linewidth=1.0, alpha=0.5,
                   label=r'$d_{\mathrm{col}}$')
        ax1.axvline(x=delta_critical, color='red', linestyle='--', linewidth=1.5, alpha=0.4)
        ax1.legend(loc='lower left', fontsize=7, ncol=2)
        ax1.grid(True, alpha=0.2)
        ax1.set_ylim(bottom=-0.02)

        # (b) Runtime h_min (excludes t=0)
        ax2.fill_between(d_vals, rt_h_min - rt_h_min_std, rt_h_min + rt_h_min_std,
                        alpha=0.10, color=color)
        ax2.plot(d_vals, rt_h_min, color=color, marker=marker,
                markersize=5, linewidth=1.8, label=label, alpha=0.85)
        ax2.set_xlabel(r'$\delta_{\max}$', fontsize=11)
        ax2.set_ylabel(r'Runtime $h_{\min}$ (t>0) [m$^2$]', fontsize=11)
        ax2.set_title(r'(b) Runtime Barrier: $\min_{t>0} h$ vs $\delta_{\max}$',
                      fontsize=12, fontweight='bold')
        ax2.axhline(y=0, color='gray', linestyle='-', linewidth=0.8, alpha=0.4)
        ax2.axvline(x=delta_critical, color='red', linestyle='--', linewidth=1.5, alpha=0.4)
        ax2.legend(loc='lower left', fontsize=7)
        ax2.grid(True, alpha=0.2)

        # (c) Goal Rate + Initial Feasibility
        ax3.plot(d_vals, goal * 100, color=color, marker=marker,
                markersize=6, linewidth=2.0, linestyle='-', label=f'{label} goal', alpha=0.85)
        ax3.plot(d_vals, init_feas * 100, color=color, marker=marker,
                markersize=4, linewidth=1.2, linestyle=':', alpha=0.5)
        ax3.set_xlabel(r'$\delta_{\max}$', fontsize=11)
        ax3.set_ylabel('Rate [%]', fontsize=11)
        ax3.set_title(r'(c) Goal Rate (solid) & Initial Feasibility (dotted) vs $\delta_{\max}$',
                      fontsize=12, fontweight='bold')
        ax3.axvline(x=delta_critical, color='red', linestyle='--', linewidth=1.5, alpha=0.4)
        ax3.legend(loc='lower right', fontsize=7)
        ax3.grid(True, alpha=0.2)
        ax3.set_ylim(-5, 105)

        # (d) Runtime Budget Consumption
        ax4.fill_between(d_vals, np.clip(rt_budget - rt_budget_std, 0, None),
                        rt_budget + rt_budget_std, alpha=0.10, color=color)
        ax4.plot(d_vals, rt_budget, color=color, marker=marker,
                markersize=5, linewidth=1.8, label=label, alpha=0.85)
        ax4.set_xlabel(r'$\delta_{\max}$', fontsize=11)
        ax4.set_ylabel(r'$\max(0, -h_{\min}^{\rm rt}) / \varepsilon$', fontsize=11)
        ax4.set_title(r'(d) Runtime Safety Budget: $\max(0,-h_{\min}^{\rm rt})/\varepsilon$',
                      fontsize=12, fontweight='bold')
        ax4.axhline(y=1.0, color='red', linestyle='--', linewidth=1.5, alpha=0.6,
                   label=r'Theorem 1 boundary')
        ax4.axvline(x=delta_critical, color='red', linestyle='--', linewidth=1.5, alpha=0.4)
        ax4.legend(loc='upper left', fontsize=7)
        ax4.grid(True, alpha=0.2)

        # (e) Runtime CBF Violation % (t>0 only)
        ax5.plot(d_vals, rt_viol * 100, color=color, marker=marker,
                markersize=5, linewidth=1.8, label=label, alpha=0.85)
        ax5.set_xlabel(r'$\delta_{\max}$', fontsize=11)
        ax5.set_ylabel('Runtime CBF Viol. Steps [%]', fontsize=11)
        ax5.set_title(r'(e) Runtime Violation: $h(t)<0$ for $t>0$ vs $\delta_{\max}$',
                      fontsize=12, fontweight='bold')
        ax5.axvline(x=delta_critical, color='red', linestyle='--', linewidth=1.5, alpha=0.4)
        ax5.legend(loc='upper left', fontsize=7)
        ax5.grid(True, alpha=0.2)

    # Nominal margin annotation
    margin_lines = [r'Scenario nominal $h(0)$ and perturbation sensitivity:']
    for m in scenario_margins:
        flag = ' !!' if m['pct_h0_negative'] > 5 else ''
        margin_lines.append(
            f"  {m['scenario']}: h0={m['h0_nominal']:.3f}m, "
            fr"$\sigma$={m['perturb_sigma']}m, "
            fr"$\sigma/|h0|$={m['perturb_ratio']:.1f}$\times$, "
            f"Pr[h0<0]={m['pct_h0_negative']:.1f}%{flag}")

    fig.suptitle('Theorem 2 Sensitivity — Corrected Metrics (t=0 excluded from runtime)',
                 fontweight='bold', fontsize=14, y=0.995)

    summary_lines = [
        r'Theorem 2: $\delta_{\max}^{\rm crit} = \alpha_1\alpha_2(d_s - d_{\rm col}) = 1.0$',
        'Metrics use RUNTIME values (t>0) — initial-condition artifact separated',
    ] + margin_lines
    fig.text(0.02, 0.01, '\n'.join(summary_lines), fontsize=7.5, family='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

    plt.tight_layout(rect=[0, 0.12, 1, 0.96])
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n  Figure saved: {save_path}")
    plt.close(fig)


def setup_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8,
        "figure.dpi": 150, "savefig.dpi": 300,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    })


# ============================================================================
# Paper-format table generator
# ============================================================================

def print_paper_table(all_results, scenario_margins):
    """Print paper-ready sensitivity table with corrected (feasible-only) metrics."""
    print(f"\n{'='*110}")
    print("  PAPER TABLE: Theorem 2 Sensitivity — Runtime Metrics (Feasible Trials Only)")
    print(f"{'='*110}")

    for sname, (results, _) in all_results.items():
        d_vals = sorted(results.keys())
        margin_info = next((m for m in scenario_margins if m['scenario'] == sname), None)

        header = (f"{'δ_max':>7s} | {'InitFeas':>8s} | {'Goal':>5s} | "
                  f"{'Rt h_min(f)':>11s} | {'Rt Viol(f)':>9s} | "
                  f"{'MinDist':>8s} | {'RtBudget(f)':>11s}")
        sep = "-" * len(header)

        print(f"\n  [{sname}]" +
              (f"  Nominal h(0)={margin_info['h0_nominal']:.3f}, "
               f"σ/|h0|={margin_info['perturb_ratio']:.1f}×, "
               f"Pr[h0<0]={margin_info['pct_h0_negative']:.1f}%"
               if margin_info else ""))
        print(f"  {header}")
        print(f"  {sep}")

        for d in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 2.0]:
            closest = min(d_vals, key=lambda x: abs(x - d))
            r = results[closest]
            marker = " ← δ_crit" if abs(closest - 1.0) < 0.01 else ""
            init_feas = r['initial_feasible']
            rt_h = r.get('rt_h_min_feas', float('nan'))
            rt_v = r.get('rt_viol_feas', float('nan'))
            rt_b = r.get('rt_budget_feas', float('nan'))
            rt_h_str = f"{rt_h:11.4f}" if not np.isnan(rt_h) else "        N/A"
            rt_v_str = f"{rt_v*100:8.2f}%" if not np.isnan(rt_v) else "     N/A"
            rt_b_str = f"{rt_b:11.4f}" if not np.isnan(rt_b) else "        N/A"
            note = " [infeas pop]" if init_feas < 1.0 and abs(d - 0.0) < 0.01 else ""
            print(f"  {closest:7.3f} | {init_feas:7.2f}  | "
                  f"{r['goal_reached']:4.2f} | "
                  f"{rt_h_str} | {rt_v_str} | "
                  f"{r['min_obs_distance']:8.4f} | {rt_b_str}{marker}{note}")


# ============================================================================
# Main
# ============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="3 trials per point")
    args = parser.parse_args()

    n_trials = 3 if args.quick else 10
    output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "results_2026-05-23/improved_sensitivity")
    os.makedirs(output_dir, exist_ok=True)

    scenarios = {
        'forced_relaxation': scenario_forced_relaxation,
        'oscillation_trap': scenario_oscillation_trap,
        'tight_slalom': scenario_tight_slalom,
        'dense_clutter': scenario_dense_clutter,
    }

    # --- Pre-flight: nominal margin analysis ---
    print("=" * 70)
    print("  SCENARIO NOMINAL MARGIN ANALYSIS")
    print("=" * 70)
    scenario_margins = []
    for name, fn in scenarios.items():
        m = analyze_scenario_margin(fn, name)
        scenario_margins.append(m)
        flag = " *** DESIGN ISSUE ***" if m['pct_h0_negative'] > 5 else ""
        print(f"  {name}: h0_nom={m['h0_nominal']:.4f}m, "
              f"σ/|h0|={m['perturb_ratio']:.1f}×, "
              f"Pr[h0<0]={m['pct_h0_negative']:.1f}%{flag}")

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    all_results = {}
    delta_critical = 1.0

    print(f"\n{'='*70}")
    print(f"  THEOREM 2 SENSITIVITY — CORRECTED METRICS")
    print(f"  {len(scenarios)} scenarios × {19} δ_max values × {n_trials} trials")
    print(f"  Output: {output_dir}")
    print(f"{'='*70}")

    for scenario_name, scenario_fn in scenarios.items():
        results, dc = run_sensitivity(scenario_fn, scenario_name, n_trials)
        all_results[scenario_name] = (results, dc)

    # --- Diagnostics ---
    print_strict_cbf_diagnostic(all_results)

    # --- Paper table ---
    print_paper_table(all_results, scenario_margins)

    # --- Save data ---
    serializable = {}
    for name, (results, _) in all_results.items():
        serializable[name] = {
            "delta_values": sorted(results.keys()),
            "results": results,
            "delta_critical": delta_critical,
        }
    serializable["_scenario_margins"] = scenario_margins
    serializable["_metadata"] = {
        "corrected_metrics": True,
        "runtime_only": "t>0 metrics exclude initial condition artifact",
        "n_trials": n_trials,
    }

    data_path = os.path.join(output_dir, f"corrected_sensitivity_{timestamp}.json")
    with open(data_path, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"\n  Data saved: {data_path}")

    # --- Plot ---
    fig_path = os.path.join(output_dir, f"fig_corrected_sensitivity_{timestamp}.pdf")
    plot_improved_sensitivity(all_results, scenario_margins, delta_critical, fig_path)

    print(f"\n{'='*70}")
    print("  EXPERIMENT COMPLETE")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
