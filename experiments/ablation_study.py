"""
Component Ablation Study — Full vs. 6 Variants
================================================

Systematically disables each component to measure its contribution.
Uses Monte Carlo evaluation for statistical reliability.

IMPORTANT: This study answers "what DEGRADES when a component is removed?"
NOT "which variant is best?" The purpose is to validate that each component
provides a necessary function in the full system.

Variants
--------
1. Ours (Full)         — All components enabled (reference baseline)
2. NoConflictAware     — delta = delta_max constant, no tanh modulation
3. NoRelaxation        — delta = 0 (hard CBF, standard safety filter)
4. NoCirculation       — No tangential bias around obstacles
5. FixedRelaxation     — delta = delta_max/2 (fixed moderate relaxation)
6. NoSmoothness        — No smoothness penalty on control rate
7. HighRelaxation      — delta = 2 * delta_max (over-relaxed, tests safety bound)

Analysis Framework
------------------
- Signed, direction-aware metric comparison (NOT absolute deviation)
- Category-level degradation analysis (Safety / Efficiency / Smoothness)
- Safety-first: any CBF violation or collision is a hard flag
- Each variant analyzed for WHAT degrades, not an overall score
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import time
import json
from datetime import datetime
from typing import Dict, List

from controllers.adaptive_qp_wrapper import AdaptiveQPController
from evaluation.monte_carlo import MonteCarloRunner, _extract_raw_values, cohens_d
from evaluation.scenarios_extended import scenario_high_conflict
from simulation.scenarios import scenario_forced_relaxation
from evaluation.scoring import (
    METRIC_REGISTRY, MetricCategory, MetricDirection,
    ResearchScoringFramework, MethodProfile, CategoryScore,
    AblationImpact, TradeoffAnalysis,
    analyze_ablation_impact, analyze_tradeoffs,
    format_category_table, format_ablation_impact_report,
    format_tradeoff_report,
)


# ==============================================================================
# Variant Definitions
# ==============================================================================

BASE_KWARGS = dict(
    delta_max=0.4, k_conflict=2.0, alpha1=2.0, alpha2=2.0,
    gamma=2.0, alpha_v=1.0, u_max=8.0,
    safe_margin=0.25, d_safe=0.25, d_collision=0.0,
    smoothness_weight=0.3, k_p=1.0, k_d=2.0, k_circ=3.0,
)

VARIANTS = {
    "Ours (Full)": {
        "enable_conflict_aware": True,
        "enable_relaxation": True,
        "enable_circulation": True,
        "enable_smoothness": True,
        "relaxation_scale": 1.0,
        "description": "Conflict-aware bounded relaxation + circulation + smoothness",
    },
    "NoConflictAware": {
        "enable_conflict_aware": False,
        "enable_relaxation": True,
        "enable_circulation": True,
        "enable_smoothness": True,
        "relaxation_scale": 1.0,
        "description": "delta = delta_max constant (no tanh conflict modulation)",
    },
    "NoRelaxation": {
        "enable_conflict_aware": True,
        "enable_relaxation": False,
        "enable_circulation": True,
        "enable_smoothness": True,
        "relaxation_scale": 1.0,
        "description": "delta = 0 (standard hard CBF, no relaxation)",
    },
    "NoCirculation": {
        "enable_conflict_aware": True,
        "enable_relaxation": True,
        "enable_circulation": False,
        "enable_smoothness": True,
        "relaxation_scale": 1.0,
        "description": "No tangential circulation bias",
    },
    "FixedRelaxation": {
        "enable_conflict_aware": False,
        "enable_relaxation": True,
        "enable_circulation": True,
        "enable_smoothness": True,
        "relaxation_scale": 0.5,
        "description": "delta = delta_max/2 (fixed moderate relaxation)",
    },
    "NoSmoothness": {
        "enable_conflict_aware": True,
        "enable_relaxation": True,
        "enable_circulation": True,
        "enable_smoothness": False,
        "relaxation_scale": 1.0,
        "description": "No smoothness penalty on control rate",
    },
    "HighRelaxation": {
        "enable_conflict_aware": True,
        "enable_relaxation": True,
        "enable_circulation": True,
        "enable_smoothness": True,
        "relaxation_scale": 2.0,
        "description": "delta = 2*delta_max (over-relaxed, tests safety bound)",
    },
}


def make_variant(goal, variant_name):
    """Build an AdaptiveQPController for a specific ablation variant."""
    v = VARIANTS[variant_name]
    kwargs = {**BASE_KWARGS}
    for key in ["enable_conflict_aware", "enable_relaxation",
                "enable_circulation", "enable_smoothness", "relaxation_scale"]:
        kwargs[key] = v[key]
    return AdaptiveQPController(goal=goal, **kwargs)


# ==============================================================================
# Main Ablation Runner
# ==============================================================================

def run_ablation(n_trials=20, scenario_fn=None, seed=42):
    """Run full ablation study with Monte Carlo evaluation."""
    if scenario_fn is None:
        scenario_fn = scenario_forced_relaxation

    obstacles, start, goal = scenario_fn()

    mc = MonteCarloRunner(
        n_trials=n_trials,
        randomize_initial_state=True,
        randomize_obstacles=False,
        noise_std_pos=0.2,
        noise_std_obs=0.0,
        seed=seed,
    )

    all_results = {}

    for variant_name in VARIANTS:
        print(f"\n{'─'*60}")
        print(f"  Ablation: {variant_name}")
        print(f"  {VARIANTS[variant_name]['description']}")
        print(f"{'─'*60}")

        t0 = time.time()

        def factory(g):
            return make_variant(g, variant_name)

        mc_results, trial_data = mc.run(
            controller_factory=factory,
            base_obstacles=obstacles,
            base_start=start,
            base_goal=goal,
            max_steps=800,
        )

        elapsed = time.time() - t0
        all_results[variant_name] = mc_results

        sr = mc_results.get("goal_reached", {}).get("mean", 0)
        co = mc_results.get("collision_count", {}).get("mean", 0)
        bv = mc_results.get("barrier_violation", {}).get("mean", 0)
        pe = mc_results.get("path_efficiency", {}).get("mean", 0)
        print(f"  {elapsed:.1f}s | Success: {sr:.1%} | "
              f"Collisions: {co:.3f} | CBF Violation: {bv:.4f} | "
              f"Path Eff: {pe:.3f}")

    return all_results


# ==============================================================================
# Signed Direction-Aware Impact Scoring
# ==============================================================================

def compute_signed_impact(variant_name: str,
                          variant_results: Dict,
                          full_results: Dict,
                          n_trials: int = 15) -> Dict:
    """
    Compute signed, direction-aware impact of removing a component.

    Returns a dict where:
      - positive values = variant IS BETTER than full (component removal helped)
      - negative values = variant IS WORSE than full (component removal hurt)
      - zero = no significant difference

    This is the CORRECT way to measure ablation impact, as opposed to
    using absolute Cohen's d which conflates improvements with degradations.
    """
    impact = {}

    for metric_key, definition in METRIC_REGISTRY.items():
        f_raw = _extract_raw_values(full_results, metric_key)
        v_raw = _extract_raw_values(variant_results, metric_key)

        if len(f_raw) < 2 or len(v_raw) < 2:
            continue

        f_mean = np.mean(f_raw)
        v_mean = np.mean(v_raw)
        delta = v_mean - f_mean

        # Compute pooled std for normalization
        n1, n2 = len(f_raw), len(v_raw)
        pooled_var = ((n1 - 1) * np.var(f_raw, ddof=1) +
                      (n2 - 1) * np.var(v_raw, ddof=1)) / (n1 + n2 - 2)
        pooled_std = np.sqrt(max(pooled_var, 1e-10))

        if pooled_std < 1e-10:
            continue

        # Cohen's d with SIGN preserved
        d = delta / pooled_std

        # Flip sign so that positive = better than full, negative = worse
        if definition.direction == MetricDirection.LOWER_IS_BETTER:
            d = -d

        # Compute relative change for interpretability
        if abs(f_mean) > 1e-6:
            rel_change = delta / abs(f_mean)
        else:
            rel_change = delta

        if definition.direction == MetricDirection.LOWER_IS_BETTER:
            rel_change = -rel_change  # positive = improvement

        impact[metric_key] = {
            "cohens_d_signed": float(d),
            "rel_change": float(rel_change),
            "full_mean": float(f_mean),
            "variant_mean": float(v_mean),
            "category": definition.category.value,
            "display": definition.display,
            "critical": definition.critical,
            "direction": definition.direction.value,
        }

    return impact


def compute_category_impact_summary(signed_impacts: Dict) -> Dict[str, Dict]:
    """Aggregate signed impacts by category."""
    categories = {}
    for key, imp in signed_impacts.items():
        cat = imp["category"]
        if cat not in categories:
            categories[cat] = {
                "keys": [],
                "d_values": [],
                "rel_changes": [],
                "degraded_metrics": [],
                "improved_metrics": [],
            }

        categories[cat]["keys"].append(key)
        categories[cat]["d_values"].append(imp["cohens_d_signed"])
        categories[cat]["rel_changes"].append(imp["rel_change"])

        if imp["cohens_d_signed"] < -0.1:
            categories[cat]["degraded_metrics"].append(
                f"{imp['display']}: {imp['full_mean']:.3f} → "
                f"{imp['variant_mean']:.3f} ({imp['rel_change']:+.1%})"
            )
        elif imp["cohens_d_signed"] > 0.1:
            categories[cat]["improved_metrics"].append(
                f"{imp['display']}: {imp['full_mean']:.3f} → "
                f"{imp['variant_mean']:.3f} ({imp['rel_change']:+.1%})"
            )

    summary = {}
    for cat, data in categories.items():
        if not data["d_values"]:
            continue
        avg_d = float(np.mean(data["d_values"]))
        avg_rel = float(np.mean(data["rel_changes"]))
        n_degraded = len(data["degraded_metrics"])
        n_improved = len(data["improved_metrics"])

        # Determine overall direction
        if avg_d < -0.2:
            direction = "DEGRADED"
        elif avg_d > 0.2:
            direction = "IMPROVED"
        else:
            direction = "NEUTRAL"

        summary[cat] = {
            "avg_d_signed": avg_d,
            "avg_rel_change": avg_rel,
            "n_degraded": n_degraded,
            "n_improved": n_improved,
            "direction": direction,
            "degraded": data["degraded_metrics"],
            "improved": data["improved_metrics"],
        }
    return summary


# ==============================================================================
# Reporting
# ==============================================================================

def print_ablation_report(all_results, n_trials=15):
    """Print comprehensive, reviewer-oriented ablation report."""
    full_results = all_results.get("Ours (Full)", {})

    # ── Part 1: Research Scoring Framework ──
    print(f"\n{'='*110}")
    print("  COMPONENT ABLATION STUDY — Research-Level Analysis")
    print(f"  Trials per variant: {n_trials}")
    print(f"{'='*110}")

    # Extract mean metrics for each variant
    all_means = {}
    for name, results in all_results.items():
        all_means[name] = {
            key: results[key]["mean"] if key in results else 0.0
            for key in METRIC_REGISTRY
        }

    # Build scoring framework with Full as baseline
    baseline_name = "Ours (Full)"
    framework = ResearchScoringFramework(baseline_name=baseline_name)
    baseline_means = all_means.get(baseline_name, {})

    # Profile all methods
    profiles: List[MethodProfile] = []
    for name in VARIANTS:
        metrics = all_means.get(name, {})
        profile = framework.profile_method(name, metrics, baseline_means)
        profiles.append(profile)

    # Print category comparison table
    print(format_category_table(profiles))

    # ── Part 2: Pareto Analysis ──
    print(f"\n{'─'*110}")
    print("  PARETO FRONTIER ANALYSIS (Safety vs Efficiency)")
    print(f"{'─'*110}")
    pareto_profiles = framework.compute_pareto_front(
        profiles,
        x_category=MetricCategory.SAFETY,
        y_category=MetricCategory.EFFICIENCY,
    )
    for p in pareto_profiles:
        s = p.category_scores.get(MetricCategory.SAFETY)
        e = p.category_scores.get(MetricCategory.EFFICIENCY)
        frontier_marker = "◆ PARETO-OPTIMAL" if p.is_pareto_optimal else "  (dominated)"
        safety_marker = " !! SAFETY VIOLATION" if p.safety_violated else ""
        print(f"  Rank {p.pareto_rank}: {p.name:<25s} "
              f"Safety={s.composite:.4f}  Efficiency={e.composite:.4f}  "
              f"{frontier_marker}{safety_marker}")

    # ── Part 3: Signed Impact Analysis ──
    print(f"\n{'─'*110}")
    print("  SIGNED ABLATION IMPACT (positive = improved over Full, negative = degraded)")
    print(f"{'─'*110}")

    for variant_name in VARIANTS:
        if variant_name == baseline_name:
            continue

        signed = compute_signed_impact(
            variant_name, all_results[variant_name], full_results, n_trials
        )
        cat_summary = compute_category_impact_summary(signed)

        print(f"\n  {variant_name} ({VARIANTS[variant_name]['description']}):")
        for cat, summary in cat_summary.items():
            print(f"    [{cat}] avg d={summary['avg_d_signed']:+.3f}  "
                  f"avg Δ={summary['avg_rel_change']:+.1%}  "
                  f"→ {summary['direction']} ({summary['n_degraded']} degraded, "
                  f"{summary['n_improved']} improved)")
            for degraded in summary["degraded"]:
                print(f"      [DOWN] {degraded}")
            for improved in summary["improved"]:
                print(f"      [UP] {improved}")

    # ── Part 4: Ablation Impact Analysis (Degradation-Focused) ──
    print(f"\n{'─'*110}")
    print("  COMPONENT ROLE ANALYSIS: What Each Module Contributes")
    print(f"{'─'*110}")

    impacts = []
    for variant_name in VARIANTS:
        if variant_name == baseline_name:
            continue

        variant_means = all_means.get(variant_name, {})
        imp = analyze_ablation_impact(
            variant_name, variant_means, baseline_means,
            all_results.get(variant_name), all_results.get(baseline_name),
        )
        impacts.append(imp)

    print(format_ablation_impact_report(impacts))

    # ── Part 5: Tradeoff Analysis ──
    tradeoff_analyses = analyze_tradeoffs(profiles, all_means)
    print(f"\n{format_tradeoff_report(tradeoff_analyses)}")

    # ── Part 6: Radar Data Summary ──
    print(f"\n{'─'*110}")
    print("  RADAR CHART DATA (for visualization)")
    print(f"{'─'*110}")
    categories = [cat.value for cat in MetricCategory]
    print(f"  Categories: {categories}")
    for p in profiles:
        scores = []
        for cat in MetricCategory:
            cs = p.category_scores.get(cat)
            scores.append(f"{cs.composite:.4f}" if cs else "N/A")
        print(f"  {p.name:<25s}: [{', '.join(scores)}]")

    return profiles, impacts, tradeoff_analyses


# ==============================================================================
# Main
# ==============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Ablation Study for AdaptiveQP — Research-Level Analysis")
    parser.add_argument("--quick", action="store_true",
                        help="Reduced trials (5) for development")
    parser.add_argument("--n-trials", type=int, default=None,
                        help="Number of Monte Carlo trials")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON path for results")
    args = parser.parse_args()

    n_trials = args.n_trials or (5 if args.quick else 20)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    print("=" * 110)
    print(f"  COMPONENT ABLATION STUDY — {len(VARIANTS)} Variants × {n_trials} Trials")
    print(f"  Framework: Research-Level Signed Impact Analysis")
    print(f"  Started: {timestamp}")
    print("=" * 110)

    all_results = run_ablation(n_trials=n_trials)
    profiles, impacts, tradeoff_analyses = print_ablation_report(
        all_results, n_trials)

    # ── Save Results ──
    output_path = args.output or f"ablation_results_{timestamp}.json"
    serializable = {
        "results": {},
        "profiles": {},
        "impacts": {},
        "timestamp": timestamp,
    }

    # Raw Monte Carlo results
    for name, results in all_results.items():
        serializable["results"][name] = {}
        for metric, v in results.items():
            if isinstance(v, dict) and "mean" in v:
                serializable["results"][name][metric] = {
                    "mean": float(v["mean"]), "std": float(v.get("std", 0))
                }

    # Category profiles
    for p in profiles:
        serializable["profiles"][p.name] = {
            "safety_violated": p.safety_violated,
            "safety_violation_detail": p.safety_violation_detail,
            "pareto_rank": p.pareto_rank,
            "is_pareto_optimal": p.is_pareto_optimal,
            "categories": {
                cat.value: {
                    "composite": cs.composite,
                    "metrics": {k: v for k, v in cs.metrics.items()},
                }
                for cat, cs in p.category_scores.items()
            },
        }

    # Ablation impacts
    for imp in impacts:
        serializable["impacts"][imp.variant_name] = {
            "component_removed": imp.component_removed,
            "safety_impact": imp.safety_impact,
            "efficiency_impact": imp.efficiency_impact,
            "smoothness_impact": imp.smoothness_impact,
            "key_finding": imp.key_finding,
            "degradation_summary": imp.degradation_summary,
        }

    with open(output_path, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"\n  Results saved to: {output_path}")


if __name__ == "__main__":
    main()
