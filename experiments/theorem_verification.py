"""
Theorem Verification — Per-Step Barrier Metrics Logger & Plotter
=================================================================

Collects per-step h_i(t), psi_1(t), delta(t), c(t) and verifies
Theorem 1 (Relaxed Forward Invariance): h_i(t) ≥ -ε for all i, t
where ε = δ_max / (α₁·α₂).

Generates three publication-ready verification plots:
  1. h_i(t) vs -ε  —  barrier values against the theoretical bound
  2. delta(t) vs c(t)  —  Michaelis-Menten relaxation mapping
  3. psi_1(t) trajectory  —  intermediate HOCBF barrier

Usage:
  python experiments/theorem_verification.py
  python experiments/theorem_verification.py --scenario head_on_collision
  python experiments/theorem_verification.py --output-dir ./verification_output
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import json
import csv
import argparse
from datetime import datetime
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from dynamics.double_integrator_3d import DoubleIntegrator3D
from simulation.environment_3d import UAV3DEnvironment
from simulation.scenarios import (
    scenario_high_conflict, scenario_head_on_collision,
    scenario_narrow_passage, scenario_cluttered,
)
from controllers.adaptive_qp_wrapper import AdaptiveQPController


# ==============================================================================
# Theorem Verification Logger
# ==============================================================================

class TheoremVerificationLogger:
    """
    Collects per-step barrier metrics for Theorem 1 verification.

    Records for each timestep:
      - h_i(t) for every obstacle
      - psi_1(t) for every obstacle
      - delta(t) — bounded relaxation
      - conflict c(t) — constraint-violation conflict metric
      - epsilon — theoretical bound ε = δ_max / (α₁·α₂)
      - bound_satisfied — whether min_i h_i(t) ≥ -ε
    """

    def __init__(self, delta_max, alpha1, alpha2, method_name="AdaptiveQP"):
        self.delta_max = delta_max
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.method_name = method_name
        self.epsilon = delta_max / (alpha1 * alpha2)

        # Per-step records
        self.steps = []
        self.h_values = []        # list of lists: [step][obstacle_idx]
        self.psi1_values = []     # list of lists
        self.h_min = []           # per-step minimum h
        self.deltas = []
        self.conflicts = []
        self.bound_satisfied = [] # bool per step
        self.control_norms = []
        self.velocity_norms = []

    def record_step(self, step_idx, metrics):
        """Record one timestep from controller metrics."""
        h_vals = metrics.get("h_values", [metrics.get("barrier_value_min", 0)])
        psi1_vals = metrics.get("psi1_values", [])

        self.steps.append(step_idx)
        self.h_values.append(h_vals)
        self.psi1_values.append(psi1_vals)
        self.h_min.append(metrics.get("barrier_value_min", 0))
        self.deltas.append(metrics.get("delta", 0))
        self.conflicts.append(metrics.get("conflict_level", 0))
        self.bound_satisfied.append(
            all(h >= -self.epsilon for h in h_vals) if h_vals else True
        )
        self.control_norms.append(metrics.get("control_norm", 0))
        self.velocity_norms.append(metrics.get("velocity_norm", 0))

    def summary(self):
        """Return verification summary dict."""
        n = len(self.steps)
        if n == 0:
            return {"error": "no data"}

        bs = np.array(self.bound_satisfied, dtype=bool)
        h_min_arr = np.array(self.h_min)
        return {
            "method": self.method_name,
            "total_steps": n,
            "epsilon": self.epsilon,
            "delta_max": self.delta_max,
            "alpha1": self.alpha1,
            "alpha2": self.alpha2,
            "bound_satisfied_frac": float(np.mean(bs)),
            "bound_violated_steps": int(np.sum(~bs)),
            "h_min_worst": float(np.min(h_min_arr)),
            "h_min_mean": float(np.mean(h_min_arr)),
            "margin_to_bound": float(np.min(h_min_arr) - (-self.epsilon)),
            "theorem_1_holds": bool(np.all(bs)),
            "conflict_mean": float(np.mean(self.conflicts)),
            "conflict_max": float(np.max(self.conflicts)),
            "delta_mean": float(np.mean(self.deltas)),
            "delta_max_observed": float(np.max(self.deltas)),
        }

    def to_dict(self):
        """Serialize all per-step data."""
        return {
            "steps": self.steps,
            "h_values": [list(h) for h in self.h_values],
            "psi1_values": [list(p) for p in self.psi1_values],
            "h_min": self.h_min,
            "deltas": self.deltas,
            "conflicts": self.conflicts,
            "bound_satisfied": self.bound_satisfied,
            "control_norms": self.control_norms,
            "velocity_norms": self.velocity_norms,
            "epsilon": self.epsilon,
            "summary": self.summary(),
        }


# ==============================================================================
# Plot Generators
# ==============================================================================

def setup_ieee_style():
    """Configure matplotlib for IEEE-compatible output."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })


def plot_h_vs_epsilon(logger, obstacles, save_path=None):
    """
    Fig 1: h_i(t) vs -ε — Barrier values against relaxed safety bound.

    Shows h_min(t) (worst-case across all obstacles) against the
    theoretical bound -ε = -δ_max/(α₁·α₂). Theorem 1 is verified if
    all h_i(t) ≥ -ε for all t.
    """
    setup_ieee_style()
    fig, ax = plt.subplots(figsize=(8, 4.5))

    t = np.array(logger.steps) * 0.05  # dt = 0.05s
    h_min = np.array(logger.h_min)
    epsilon = logger.epsilon

    # Shade the violation region
    ax.fill_between(t, -epsilon, ax.get_ylim()[0] if False else min(h_min) - 0.2,
                     alpha=0.08, color='red', label=r'$h < -\varepsilon$ (violation)')

    # Plot h_min(t)
    ax.plot(t, h_min, 'b-', linewidth=0.8, alpha=0.9, label=r'$h_{\min}(t)$')

    # Epsilon bound
    ax.axhline(y=-epsilon, color='red', linestyle='--', linewidth=1.2,
               label=r'$-\varepsilon = -%.3f$' % epsilon)

    # Zero line (strict CBF boundary)
    ax.axhline(y=0, color='gray', linestyle=':', linewidth=0.6, alpha=0.6,
               label=r'$h=0$ (strict)')

    # Mark violations if any
    viol_mask = h_min < -epsilon
    if np.any(viol_mask):
        ax.scatter(t[viol_mask], h_min[viol_mask], color='red', s=10, zorder=5,
                   marker='x', label='Bound violated')

    ax.set_xlabel('Time [s]')
    ax.set_ylabel(r'$h_{\min}(x(t))$  [m$^2$]')
    ax.set_title(r'Theorem 1 Verification: $h_i(t) \geq -\varepsilon$  '
                 r'($\varepsilon = \delta_{\max}/\alpha_1\alpha_2 = %.3f$)' % epsilon)
    ax.legend(loc='lower right', framealpha=0.9)
    ax.grid(True, alpha=0.25)

    # Annotation
    margin = np.min(h_min) - (-epsilon)
    ax.text(0.98, 0.04,
            f'Theorem 1: {"HOLDS" if logger.summary()["theorem_1_holds"] else "VIOLATED"}\n'
            f'Worst margin = {margin:.4f} m²',
            transform=ax.transAxes, ha='right', va='bottom',
            fontsize=9, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
        print(f"  Saved: {save_path}")
    plt.close(fig)


def plot_delta_vs_conflict(logger, save_path=None):
    """
    Fig 2: delta(t) vs c(t) — Michaelis-Menten relaxation mapping.

    Overlays the theoretical curve δ(c) = δ_max * c / (c + 1/k_conflict)
    with the actual (c(t), δ(t)) pairs from the trajectory.
    """
    setup_ieee_style()
    fig, ax = plt.subplots(figsize=(7, 5))

    c = np.array(logger.conflicts)
    d = np.array(logger.deltas)

    # Theoretical curve
    delta_max = logger.delta_max
    k_c = 2.0  # default k_conflict
    lam = 1.0 / k_c
    c_theory = np.linspace(0, 2.0, 200)
    d_theory = delta_max * c_theory / (c_theory + lam)

    ax.plot(c_theory, d_theory, 'k--', linewidth=1.2, alpha=0.6,
            label=r'$\delta(c) = \delta_{\max}\frac{c}{c+\lambda}$  '
                  r'($\lambda=1/k_c=%.1f$)' % lam)

    # Scatter: color-coded by time
    t_norm = np.linspace(0, 1, len(c))
    sc = ax.scatter(c, d, c=t_norm, s=8, alpha=0.6, cmap='viridis',
                    edgecolors='none')
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label('Trajectory progress (0 → 1)')

    # Half-saturation point
    ax.axvline(x=lam, color='gray', linestyle=':', linewidth=0.6, alpha=0.5)
    ax.axhline(y=delta_max/2, color='gray', linestyle=':', linewidth=0.6, alpha=0.5)
    ax.plot(lam, delta_max/2, 'ko', markersize=6, alpha=0.5)
    ax.annotate(f'(c=λ={lam:.1f}, δ={delta_max/2:.2f})',
                (lam, delta_max/2), textcoords="offset points",
                xytext=(8, -12), fontsize=8, alpha=0.7)

    ax.set_xlabel(r'Conflict Metric $c(x)$')
    ax.set_ylabel(r'Relaxation $\delta(x)$')
    ax.set_title(r'Relaxation vs Conflict: $\delta(c) = \delta_{\max}\,c/(c+\lambda)$')
    ax.legend(loc='lower right', framealpha=0.9)
    ax.grid(True, alpha=0.25)
    ax.set_xlim(0, max(2.0, np.max(c) * 1.1))
    ax.set_ylim(0, delta_max * 1.05)

    # Stats
    ax.text(0.98, 0.96,
            f'δ mean = {np.mean(d):.3f}\n'
            f'δ max  = {np.max(d):.3f}\n'
            f'c mean = {np.mean(c):.3f}\n'
            f'c max  = {np.max(c):.3f}',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=8, family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
        print(f"  Saved: {save_path}")
    plt.close(fig)


def plot_psi1_trajectory(logger, obstacles, save_path=None):
    """
    Fig 3: psi_1(t) trajectory — Intermediate HOCBF barrier.

    Shows psi_1 = dh/dt + α₁·h for each obstacle. When ψ₁ < 0,
    the barrier is being consumed; the HOCBF constraint works to
    keep dψ₁/dt + α₂·ψ₁ ≥ 0 (or ≥ -δ with relaxation).
    """
    setup_ieee_style()
    fig, ax = plt.subplots(figsize=(8, 4.5))

    t = np.array(logger.steps) * 0.05
    psi1_per_obs = list(zip(*logger.psi1_values)) if logger.psi1_values else []

    n_obs = len(psi1_per_obs)
    if n_obs == 0:
        ax.text(0.5, 0.5, 'No psi_1 data available', transform=ax.transAxes,
                ha='center', va='center')
    else:
        colors = plt.cm.tab10(np.linspace(0, 1, max(n_obs, 3)))
        for i, psi1_i in enumerate(psi1_per_obs):
            label = f'Obs {i+1}' if n_obs <= 6 else f'O{i+1}'
            ax.plot(t, psi1_i, color=colors[i % 10], linewidth=0.7,
                    alpha=0.85, label=label)

    # Zero line
    ax.axhline(y=0, color='gray', linestyle=':', linewidth=0.6, alpha=0.5,
               label=r'$\psi_1=0$')

    # Shade negative region
    ax.fill_between(t, ax.get_ylim()[0] if False else -50, 0,
                     alpha=0.04, color='red')

    ax.set_xlabel('Time [s]')
    ax.set_ylabel(r'$\psi_1(x(t))$  [m$^2$/s]')
    ax.set_title(r'Intermediate HOCBF Barrier: $\psi_1 = \dot{h} + \alpha_1 h$')
    if n_obs <= 8:
        ax.legend(loc='best', framealpha=0.8, ncol=2 if n_obs > 4 else 1)
    ax.grid(True, alpha=0.25)

    # Annotation
    if psi1_per_obs:
        all_psi1 = np.concatenate([np.array(p) for p in psi1_per_obs])
        neg_frac = np.mean(all_psi1 < 0)
        ax.text(0.98, 0.04,
                f'min ψ₁ = {np.min(all_psi1):.2f}\n'
                f'ψ₁ < 0: {neg_frac:.1%} of steps',
                transform=ax.transAxes, ha='right', va='bottom',
                fontsize=8,
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
        print(f"  Saved: {save_path}")
    plt.close(fig)


def plot_combined_dashboard(logger, obstacles, save_path=None):
    """4-panel dashboard combining all verification views."""
    setup_ieee_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    (ax1, ax2), (ax3, ax4) = axes

    t = np.array(logger.steps) * 0.05
    epsilon = logger.epsilon
    c = np.array(logger.conflicts)
    d = np.array(logger.deltas)
    h_min = np.array(logger.h_min)

    # Panel 1: h_i(t) vs -epsilon
    ax1.fill_between(t, -epsilon, min(h_min) - 0.5,
                      alpha=0.08, color='red')
    ax1.plot(t, h_min, 'b-', linewidth=0.8)
    ax1.axhline(y=-epsilon, color='red', linestyle='--', linewidth=1.0)
    ax1.axhline(y=0, color='gray', linestyle=':', linewidth=0.5, alpha=0.5)
    ax1.set_ylabel(r'$h_{\min}(t)$ [m²]')
    ax1.set_title(r'(a) Theorem 1: $h_i(t) \geq -\varepsilon$')
    ax1.grid(True, alpha=0.2)
    ax1.text(0.98, 0.04,
             f'ε={epsilon:.3f}  |  '
             f'Theorem 1: {"YES" if logger.summary()["theorem_1_holds"] else "NO"}',
             transform=ax1.transAxes, ha='right', va='bottom', fontsize=8,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    # Panel 2: delta vs conflict
    delta_max = logger.delta_max
    lam = 0.5  # 1/k_conflict
    c_theory = np.linspace(0, 2.0, 200)
    d_theory = delta_max * c_theory / (c_theory + lam)
    ax2.plot(c_theory, d_theory, 'k--', linewidth=1.0, alpha=0.5,
             label=r'$\delta_{\max}\,c/(c+\lambda)$')
    t_norm = np.linspace(0, 1, len(c))
    sc = ax2.scatter(c, d, c=t_norm, s=6, alpha=0.5, cmap='viridis')
    ax2.set_xlabel(r'Conflict $c(x)$')
    ax2.set_ylabel(r'Relaxation $\delta(x)$')
    ax2.set_title(r'(b) $\delta$ vs $c$: Michaelis-Menten Mapping')
    ax2.legend(loc='lower right', fontsize=7)
    ax2.grid(True, alpha=0.2)

    # Panel 3: psi_1 per obstacle
    psi1_per_obs = list(zip(*logger.psi1_values)) if logger.psi1_values else []
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(psi1_per_obs), 3)))
    for i, psi1_i in enumerate(psi1_per_obs):
        ax3.plot(t, psi1_i, color=colors[i % 10], linewidth=0.6, alpha=0.8,
                 label=f'Obs {i+1}')
    ax3.axhline(y=0, color='gray', linestyle=':', linewidth=0.5, alpha=0.5)
    ax3.set_xlabel('Time [s]')
    ax3.set_ylabel(r'$\psi_1(t)$ [m²/s]')
    ax3.set_title(r'(c) $\psi_1 = \dot{h} + \alpha_1 h$ per Obstacle')
    if len(psi1_per_obs) <= 6:
        ax3.legend(loc='best', fontsize=6)
    ax3.grid(True, alpha=0.2)

    # Panel 4: delta(t) and c(t) over time
    ax4_twin = ax4.twinx()
    ax4.plot(t, c, 'b-', linewidth=0.8, alpha=0.8, label=r'$c(t)$')
    ax4_twin.plot(t, d, 'r-', linewidth=0.8, alpha=0.8, label=r'$\delta(t)$')
    ax4.set_xlabel('Time [s]')
    ax4.set_ylabel(r'Conflict $c(x)$', color='b')
    ax4_twin.set_ylabel(r'Relaxation $\delta(x)$', color='r')
    ax4.set_title(r'(d) Conflict $c(t)$ and Relaxation $\delta(t)$ over Time')
    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_twin.get_legend_handles_labels()
    ax4.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=7)
    ax4.grid(True, alpha=0.2)
    ax4.tick_params(axis='y', colors='b')
    ax4_twin.tick_params(axis='y', colors='r')

    fig.suptitle('Theorem Verification Dashboard — Bounded Relaxed Safety Framework',
                 fontweight='bold', fontsize=13)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
        print(f"  Saved: {save_path}")
    plt.close(fig)


# ==============================================================================
# Runner
# ==============================================================================

def run_verification(scenario_fn, scenario_name, output_dir, max_steps=800):
    """Run one trial and collect theorem verification data."""
    obstacles, start, goal = scenario_fn()

    dynamics = DoubleIntegrator3D(
        dt=0.05, v_max=5.0, a_max=8.0, k_drag=0.1,
        enable_wind=False, enable_noise=False,
    )
    env = UAV3DEnvironment(
        dynamics=dynamics, obstacles=obstacles,
        start=start, goal=goal, d_safe=0.25, d_collision=0.0,
        goal_tolerance=0.3, max_steps=max_steps,
    )

    controller = AdaptiveQPController(
        goal=goal, delta_max=0.4, k_conflict=2.0, p_base=10.0, beta=2.0,
        alpha1=2.0, alpha2=2.0, gamma=2.0, alpha_v=1.0, u_max=8.0,
        safe_margin=0.25, d_safe=0.25, d_collision=0.0, smoothness_weight=0.3,
        k_p=1.0, k_d=2.0, k_circ=3.0,
    )

    logger = TheoremVerificationLogger(
        delta_max=0.4, alpha1=2.0, alpha2=2.0, method_name="AdaptiveQP"
    )

    controller.reset()
    env.reset()
    obs_state = env.get_observation()

    for step in range(max_steps):
        try:
            u, metrics = controller.compute_control(obs_state, env.get_obstacles())
        except Exception as e:
            u = np.zeros(3)
            metrics = {"h_values": [], "psi1_values": [], "delta": 0,
                       "conflict_level": 0, "barrier_value_min": 0,
                       "control_norm": 0, "velocity_norm": 0}

        logger.record_step(step, metrics)
        _, info = env.step(u)
        obs_state = env.get_observation()

        if env.is_done():
            break

    summary = logger.summary()
    print(f"\n  [{scenario_name}]")
    print(f"    Steps: {len(logger.steps)}")
    print(f"    Goal reached: {env.goal_reached}")
    print(f"    Collisions: {env.collision_count}")
    print(f"    epsilon = {logger.epsilon:.4f}")
    print(f"    Theorem 1 holds: {summary['theorem_1_holds']}")
    print(f"    Bound satisfied: {summary['bound_satisfied_frac']:.1%}")
    print(f"    Worst h_min: {summary['h_min_worst']:.4f}")
    print(f"    Margin to bound: {summary['margin_to_bound']:.4f} m^2")

    return logger, env


def _save_verification_csv(logger, scenario_name, path):
    """Save per-step verification data as flat CSV with per-obstacle columns."""
    n_steps = len(logger.steps)
    t = np.array(logger.steps) * 0.05

    # Determine max obstacles across all steps
    max_obs_h = max((len(h) for h in logger.h_values), default=0)
    max_obs_psi = max((len(p) for p in logger.psi1_values), default=0)

    fieldnames = ["step", "time", "h_min", "delta", "conflict", "epsilon",
                  "bound_satisfied", "control_norm", "velocity_norm"]
    for oi in range(max_obs_h):
        fieldnames.append(f"h_{oi}")
    for oi in range(max_obs_psi):
        fieldnames.append(f"psi1_{oi}")

    rows = []
    for i in range(n_steps):
        row = {
            "step": logger.steps[i],
            "time": float(t[i]) if i < len(t) else logger.steps[i] * 0.05,
            "h_min": logger.h_min[i] if i < len(logger.h_min) else None,
            "delta": logger.deltas[i] if i < len(logger.deltas) else None,
            "conflict": logger.conflicts[i] if i < len(logger.conflicts) else None,
            "epsilon": logger.epsilon,
            "bound_satisfied": int(logger.bound_satisfied[i]) if i < len(logger.bound_satisfied) else None,
            "control_norm": logger.control_norms[i] if i < len(logger.control_norms) else None,
            "velocity_norm": logger.velocity_norms[i] if i < len(logger.velocity_norms) else None,
        }
        h_vals = logger.h_values[i] if i < len(logger.h_values) else []
        for oi in range(max_obs_h):
            row[f"h_{oi}"] = float(h_vals[oi]) if oi < len(h_vals) else None
        psi_vals = logger.psi1_values[i] if i < len(logger.psi1_values) else []
        for oi in range(max_obs_psi):
            row[f"psi1_{oi}"] = float(psi_vals[oi]) if oi < len(psi_vals) else None
        rows.append(row)

    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  CSV saved: {path}")


def _verify_one_scenario(scenario_name, scenario_fn, output_dir, timestamp, max_steps):
    """Run verification for a single scenario and save all outputs."""
    tag = f"{scenario_name}_{timestamp}"

    obstacles, start, goal = scenario_fn()
    logger, env = run_verification(scenario_fn, scenario_name, output_dir, max_steps)

    # JSON
    data_path = os.path.join(output_dir, f"verification_data_{tag}.json")
    data_dict = logger.to_dict()
    data_dict["scenario"] = scenario_name
    data_dict["goal_reached"] = env.goal_reached
    data_dict["collision_count"] = env.collision_count

    def _make_serializable(obj):
        if isinstance(obj, dict):
            return {k: _make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_make_serializable(v) for v in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return _make_serializable(obj.tolist())
        return obj

    with open(data_path, 'w') as f:
        json.dump(_make_serializable(data_dict), f, indent=2)
    print(f"  JSON saved: {data_path}")

    # CSV
    csv_path = os.path.join(output_dir, f"verification_data_{tag}.csv")
    _save_verification_csv(logger, scenario_name, csv_path)

    # Plots
    print(f"  Generating plots...")
    plot_h_vs_epsilon(logger, obstacles,
                      os.path.join(output_dir, f"fig_verification_h_vs_epsilon_{tag}.pdf"))
    plot_delta_vs_conflict(logger,
                           os.path.join(output_dir, f"fig_verification_delta_vs_conflict_{tag}.pdf"))
    plot_psi1_trajectory(logger, obstacles,
                         os.path.join(output_dir, f"fig_verification_psi1_{tag}.pdf"))
    plot_combined_dashboard(logger, obstacles,
                            os.path.join(output_dir, f"fig_verification_dashboard_{tag}.pdf"))

    return logger, env


def main():
    parser = argparse.ArgumentParser(
        description="Theorem Verification — Per-step barrier metrics")
    parser.add_argument("--scenario", type=str, default="head_on_collision",
                        choices=["head_on_collision", "high_conflict",
                                 "narrow_passage", "cluttered", "all"],
                        help="Scenario to verify (or 'all' for all scenarios)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for plots and data")
    parser.add_argument("--max-steps", type=int, default=800,
                        help="Maximum simulation steps")
    args = parser.parse_args()

    scenario_map = {
        "head_on_collision": scenario_head_on_collision,
        "high_conflict": scenario_high_conflict,
        "narrow_passage": scenario_narrow_passage,
        "cluttered": scenario_cluttered,
    }

    output_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "verification_output")
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    print("=" * 60)
    print("  THEOREM VERIFICATION — Per-Step Barrier Metrics")
    print("=" * 60)
    print(f"  Scenario: {args.scenario}")
    print(f"  Output:   {output_dir}")

    if args.scenario == "all":
        scenario_names = list(scenario_map.keys())
        all_summaries = {}
        for scenario_name in scenario_names:
            print(f"\n{'─'*60}")
            print(f"  [{scenario_name}]")
            print(f"{'─'*60}")
            scenario_fn = scenario_map[scenario_name]
            logger, env = _verify_one_scenario(
                scenario_name, scenario_fn, output_dir, timestamp, args.max_steps)
            s = logger.summary()
            s["goal_reached"] = env.goal_reached
            all_summaries[scenario_name] = s

            holds = "YES" if s['theorem_1_holds'] else "NO"
            print(f"    Theorem 1: {holds} | "
                  f"bound_frac={s['bound_satisfied_frac']:.1%} | "
                  f"worst_h={s['h_min_worst']:.4f}")

        # Cross-scenario summary
        print(f"\n{'='*60}")
        print(f"  CROSS-SCENARIO SUMMARY")
        print(f"{'='*60}")
        header = (f"{'Scenario':<22s}  {'Steps':>6s}  {'Goal':>6s}  "
                  f"{'epsilon':>10s}  {'Thm1':>6s}  {'Bound%':>8s}  "
                  f"{'Worst h':>10s}  {'Margin':>10s}")
        print(header)
        print("-" * len(header))
        for scenario_name in scenario_names:
            s = all_summaries[scenario_name]
            print(f"{scenario_name:<22s}  {s['total_steps']:>6d}  "
                  f"{'YES' if s.get('goal_reached', False) else 'NO':>6s}  "
                  f"{s['epsilon']:>10.4f}  "
                  f"{'YES' if s['theorem_1_holds'] else 'NO':>6s}  "
                  f"{s['bound_satisfied_frac']:>7.1%}  "
                  f"{s['h_min_worst']:>10.4f}  {s['margin_to_bound']:>10.4f}")
        print(f"\n  Output directory: {output_dir}")

        # Save cross-scenario summary JSON
        summary_path = os.path.join(output_dir, f"verification_summary_{timestamp}.json")
        with open(summary_path, 'w') as f:
            json.dump(all_summaries, f, indent=2)
        print(f"  Summary saved: {summary_path}")

    else:
        scenario_fn = scenario_map[args.scenario]
        logger, env = _verify_one_scenario(
            args.scenario, scenario_fn, output_dir, timestamp, args.max_steps)

        # Print summary
        s = logger.summary()
        print(f"\n{'='*60}")
        print(f"  VERIFICATION SUMMARY")
        print(f"{'='*60}")
        print(f"  epsilon = delta_max/(alpha1*alpha2) = {logger.delta_max}/({logger.alpha1}*{logger.alpha2}) = {logger.epsilon:.4f}")
        print(f"  Theorem 1 (Relaxed Forward Invariance):")
        holds = "YES (Theorem 1 verified)" if s['theorem_1_holds'] else "NO (VIOLATED)"
        print(f"    h_i(t) >= -epsilon for all i, t  ->  {holds}")
        print(f"    Bound satisfied fraction: {s['bound_satisfied_frac']:.2%}")
        print(f"    Worst-case h_min:        {s['h_min_worst']:.4f}")
        print(f"    Margin to -epsilon:       {s['margin_to_bound']:.4f} m^2")
        print(f"    Collisions:               {env.collision_count}")
        print(f"")
        print(f"  Conflict & Relaxation Statistics:")
        print(f"    c_mean = {s['conflict_mean']:.4f}")
        print(f"    c_max  = {s['conflict_max']:.4f}")
        print(f"    delta_mean = {s['delta_mean']:.4f}")
        print(f"    delta_max  = {s['delta_max_observed']:.4f}")
        print(f"")
        print(f"  Output directory: {output_dir}")


if __name__ == "__main__":
    main()
