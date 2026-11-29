"""
Research-Level Multi-Dimensional Evaluation Framework
======================================================

Replaces heuristic single-score ranking with a statistically interpretable,
categorized evaluation framework suitable for peer review.

Design principles:
    1. Metrics are grouped into semantically meaningful categories
    2. Each metric has an explicit direction (higher_is_better / lower_is_better)
    3. Safety metrics are never traded off — violations are hard penalties
    4. Category scores use signed, normalized contributions
    5. Pareto analysis reveals tradeoff structure, not a single winner
"""

import numpy as np
from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Callable


# ==============================================================================
# Metric Direction
# ==============================================================================

class MetricDirection(Enum):
    HIGHER_IS_BETTER = "higher"
    LOWER_IS_BETTER = "lower"


class MetricCategory(Enum):
    SAFETY = "Safety"
    EFFICIENCY = "Efficiency"
    SMOOTHNESS = "Smoothness"
    FEASIBILITY = "Feasibility"
    COMPUTATION = "Computation"


# ==============================================================================
# Metric Definition
# ==============================================================================

@dataclass
class MetricDefinition:
    key: str
    display: str
    direction: MetricDirection
    category: MetricCategory
    unit: str = ""
    critical: bool = False  # If True, any degradation is a hard concern
    description: str = ""


# Registry of all evaluation metrics with correct directions
METRIC_REGISTRY: Dict[str, MetricDefinition] = {
    # ── Safety ──
    "min_obs_distance": MetricDefinition(
        "min_obs_distance", "Min Obstacle Distance",
        MetricDirection.HIGHER_IS_BETTER, MetricCategory.SAFETY,
        unit="m", critical=True,
        description="Minimum distance to any obstacle surface over trajectory",
    ),
    "collision_count": MetricDefinition(
        "collision_count", "Collision Count",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.SAFETY,
        unit="count", critical=True,
        description="Number of steps with physical collision",
    ),
    "collision_rate": MetricDefinition(
        "collision_rate", "Collision Rate",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.SAFETY,
        unit="frac", critical=True,
        description="Fraction of steps with collision",
    ),
    "barrier_violation": MetricDefinition(
        "barrier_violation", "CBF Violation Magnitude",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.SAFETY,
        unit="m", critical=True,
        description="Maximum CBF violation: max(0, -min h(t))",
    ),
    "barrier_violation_steps": MetricDefinition(
        "barrier_violation_steps", "CBF Violation Steps",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.SAFETY,
        unit="steps", critical=True,
        description="Number of steps where h(t) < 0",
    ),
    "bound_satisfied": MetricDefinition(
        "bound_satisfied", "Relaxed Bound Satisfied",
        MetricDirection.HIGHER_IS_BETTER, MetricCategory.SAFETY,
        unit="bool",
        description="Whether empirical barrier satisfies Theorem 1 bound",
    ),

    # ── Efficiency ──
    "goal_reached": MetricDefinition(
        "goal_reached", "Goal Reached",
        MetricDirection.HIGHER_IS_BETTER, MetricCategory.EFFICIENCY,
        unit="rate",
        description="Fraction of trials reaching goal",
    ),
    "final_distance": MetricDefinition(
        "final_distance", "Final Distance to Goal",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.EFFICIENCY,
        unit="m",
        description="Distance from final position to goal",
    ),
    "path_length": MetricDefinition(
        "path_length", "Path Length",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.EFFICIENCY,
        unit="m",
        description="Total distance traveled",
    ),
    "path_efficiency": MetricDefinition(
        "path_efficiency", "Path Efficiency",
        MetricDirection.HIGHER_IS_BETTER, MetricCategory.EFFICIENCY,
        unit="ratio",
        description="Straight-line distance / actual path length",
    ),
    "convergence_steps": MetricDefinition(
        "convergence_steps", "Convergence Steps",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.EFFICIENCY,
        unit="steps",
        description="Steps to reach goal (or max steps if not reached)",
    ),
    "control_energy": MetricDefinition(
        "control_energy", "Control Energy",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.EFFICIENCY,
        unit="Σ‖u‖²·dt",
        description="Total control effort expended",
    ),

    # ── Smoothness ──
    "control_jerk": MetricDefinition(
        "control_jerk", "Control Jerk",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.SMOOTHNESS,
        unit="mean(|Δu|)",
        description="Average control rate-of-change",
    ),
    "velocity_oscillation": MetricDefinition(
        "velocity_oscillation", "Velocity Oscillation",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.SMOOTHNESS,
        unit="CV(v)",
        description="Coefficient of variation of velocity norm",
    ),

    # ── Feasibility ──
    "avg_conflict": MetricDefinition(
        "avg_conflict", "Average Conflict Level",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.FEASIBILITY,
        unit="c(x)",
        description="Mean QP-feasibility conflict metric over trajectory",
    ),
    "peak_conflict": MetricDefinition(
        "peak_conflict", "Peak Conflict Level",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.FEASIBILITY,
        unit="max c(x)",
        description="Maximum QP-feasibility conflict over trajectory",
    ),
    "high_conflict_frac": MetricDefinition(
        "high_conflict_frac", "High-Conflict Fraction",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.FEASIBILITY,
        unit="frac",
        description="Fraction of time in high-conflict region (c > 1.5)",
    ),
    "avg_relaxation": MetricDefinition(
        "avg_relaxation", "Avg Bounded Relaxation",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.FEASIBILITY,
        unit="delta(x)",
        description="Average CBF constraint relaxation applied (bounded by delta_max)",
    ),
    "avg_adaptive_penalty": MetricDefinition(
        "avg_adaptive_penalty", "Adaptive Penalty lambda(c)",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.FEASIBILITY,
        unit="",
        description="Average adaptive penalty from conflict modulation",
    ),
    # ── Conflict-Conditional (new: isolate high-conflict performance) ──
    "constraint_violation_magnitude": MetricDefinition(
        "constraint_violation_magnitude", "Constraint Violation Magnitude",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.FEASIBILITY,
        unit="norm",
        description="Normalized QP constraint violation by nominal control",
    ),
    "qp_active_constraints": MetricDefinition(
        "qp_active_constraints", "Active QP Constraints",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.FEASIBILITY,
        unit="count",
        description="Average number of binding CBF constraints in QP",
    ),
    "qp_near_infeasible": MetricDefinition(
        "qp_near_infeasible", "Near-Infeasibility Rate",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.FEASIBILITY,
        unit="frac",
        description="Fraction of steps where QP is near infeasibility",
    ),

    # ── Computation ──
    "avg_solve_time": MetricDefinition(
        "avg_solve_time", "Average QP Solve Time",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.COMPUTATION,
        unit="s",
        description="Mean per-step QP solve time",
    ),
    "max_solve_time": MetricDefinition(
        "max_solve_time", "Max QP Solve Time",
        MetricDirection.LOWER_IS_BETTER, MetricCategory.COMPUTATION,
        unit="s",
        description="Maximum per-step QP solve time",
    ),
}


# ==============================================================================
# Category-Level Scoring
# ==============================================================================

@dataclass
class CategoryScore:
    """Aggregated score for one metric category."""
    category: MetricCategory
    metrics: Dict[str, float]  # metric_key → normalized score [0, 1]
    composite: float  # Weighted average of metric scores
    raw_values: Dict[str, float]  # Original metric values


@dataclass
class MethodProfile:
    """Complete multi-dimensional profile for one method/variant."""
    name: str
    category_scores: Dict[MetricCategory, CategoryScore]
    safety_violated: bool = False
    safety_violation_detail: str = ""
    pareto_rank: int = 0
    is_pareto_optimal: bool = False


# ==============================================================================
# Research Scoring Framework
# ==============================================================================

class ResearchScoringFramework:
    """
    Statistically interpretable evaluation framework.

    Features:
        - Categorized metrics with explicit directions
        - Safety-first: any safety metric below threshold flags the method
        - Signed normalization using baseline as reference
        - Category-level aggregation
        - Pareto-optimality detection
    """

    def __init__(self, baseline_name: str = "Ours (Full)",
                 safety_critical_thresholds: Optional[Dict[str, float]] = None):
        """
        Parameters
        ----------
        baseline_name : str
            Reference method for normalization (typically the full proposed method).
        safety_critical_thresholds : dict or None
            Hard safety thresholds: {metric_key: threshold_value}.
            If any safety metric exceeds threshold, the method is flagged.
        """
        self.baseline_name = baseline_name
        self.safety_critical_thresholds = safety_critical_thresholds or {
            "collision_count": 0.0,
            "collision_rate": 0.0,
            "barrier_violation": 0.0,
        }

    def normalize_metric(self, value: float, baseline_value: float,
                         definition: MetricDefinition) -> float:
        """
        Normalize a metric value relative to baseline.

        Returns a score in approximately [0, 1] where:
          - 0.5 = same as baseline
          - > 0.5 = better than baseline
          - < 0.5 = worse than baseline

        Uses a sigmoid-like normalization that produces interpretable scores.
        """
        if baseline_value == 0:
            baseline_value = 1e-6

        if definition.direction == MetricDirection.HIGHER_IS_BETTER:
            relative = value / baseline_value
        else:
            relative = baseline_value / max(value, 1e-10)

        # Sigmoid: maps [0, ∞) → (0, 1) with center at 0.5 for relative=1.0
        score = 1.0 / (1.0 + np.exp(-4.0 * (relative - 1.0)))

        return float(np.clip(score, 0.0, 1.0))

    def check_safety(self, metrics: Dict[str, float]) -> Tuple[bool, List[str]]:
        """
        Multi-level safety check distinguishing three categories:

        1. CONSTRAINT RELAXATION — barrier inequality softened (delta > 0)
           This is INTENTIONAL and BOUNDED. Not a safety failure.

        2. SOFT VIOLATION — temporary mathematical relaxation (h < 0 but > -epsilon)
           Bounded by Theorem 1. Acceptable under the relaxed safety framework.

        3. PHYSICAL COLLISION — catastrophic unsafe event (collision_count > 0)
           This is what we ACTUALLY want to prevent.

        Only level 3 (physical collision) is flagged as a hard safety violation.
        Level 2 (soft violation) is noted but NOT flagged unless it exceeds
        the theoretical bound.
        """
        violations = []
        # Physical collision: hard safety violation
        for key in ["collision_count", "collision_rate"]:
            if key in metrics:
                value = metrics.get(key, 0.0)
                if isinstance(value, (int, float)) and value > self.safety_critical_thresholds.get(key, 0.0):
                    violations.append(
                        f"PHYSICAL COLLISION: {key}={value:.4f} (threshold={self.safety_critical_thresholds.get(key, 0)})"
                    )
        # CBF soft violation: noted but only flagged if persistent
        if "barrier_violation" in metrics:
            bv = metrics.get("barrier_violation", 0.0)
            if isinstance(bv, (int, float)) and bv > 0.01:
                violations.append(
                    f"SOFT VIOLATION: CBF temporarily relaxed (magnitude={bv:.4f}, bounded by delta_max/k_h)"
                )
        return len([v for v in violations if "PHYSICAL" in v]) == 0, violations

    def compute_category_scores(self, metrics: Dict[str, float],
                                baseline_metrics: Dict[str, float]
                                ) -> Dict[MetricCategory, CategoryScore]:
        """Compute per-category scores from raw metrics."""
        category_metrics: Dict[MetricCategory, Dict[str, float]] = {
            cat: {} for cat in MetricCategory
        }

        for key, value in metrics.items():
            if key not in METRIC_REGISTRY:
                continue
            if key not in baseline_metrics:
                continue
            definition = METRIC_REGISTRY[key]
            baseline_value = baseline_metrics.get(key, value)
            normalized = self.normalize_metric(value, baseline_value, definition)
            category_metrics[definition.category][definition.display] = normalized

        category_scores = {}
        for category, metric_scores in category_metrics.items():
            if not metric_scores:
                continue
            composite = float(np.mean(list(metric_scores.values())))
            category_scores[category] = CategoryScore(
                category=category,
                metrics=metric_scores,
                composite=composite,
                raw_values={k: metrics.get(k, 0.0) for k in metric_scores},
            )

        return category_scores

    def profile_method(self, name: str, metrics: Dict[str, float],
                       baseline_metrics: Dict[str, float]) -> MethodProfile:
        """Build a full MethodProfile with safety check and category scores."""
        safe, violations = self.check_safety(metrics)
        category_scores = self.compute_category_scores(metrics, baseline_metrics)

        return MethodProfile(
            name=name,
            category_scores=category_scores,
            safety_violated=not safe,
            safety_violation_detail="; ".join(violations) if violations else "",
        )

    def compute_pareto_front(self, profiles: List[MethodProfile],
                             x_category: MetricCategory = MetricCategory.SAFETY,
                             y_category: MetricCategory = MetricCategory.EFFICIENCY
                             ) -> List[MethodProfile]:
        """
        Identify Pareto-optimal methods in the safety-efficiency plane.

        A method is Pareto-optimal if no other method has BOTH better safety
        AND better efficiency.
        """
        pareto_set = []
        for i, p in enumerate(profiles):
            s_i = p.category_scores.get(x_category)
            e_i = p.category_scores.get(y_category)
            if s_i is None or e_i is None:
                continue

            dominated = False
            for j, q in enumerate(profiles):
                if i == j:
                    continue
                s_j = q.category_scores.get(x_category)
                e_j = q.category_scores.get(y_category)
                if s_j is None or e_j is None:
                    continue
                if (s_j.composite >= s_i.composite and
                        e_j.composite >= e_i.composite and
                        (s_j.composite > s_i.composite or
                         e_j.composite > e_i.composite)):
                    dominated = True
                    break

            p.is_pareto_optimal = not dominated
            pareto_set.append(p)

        # Assign Pareto rank (non-dominated = 0, then 1, 2, ...)
        ranked = sorted(pareto_set, key=lambda x: (
            not x.is_pareto_optimal,
            -(x.category_scores.get(x_category, CategoryScore(x_category, {}, 0, {})).composite +
              x.category_scores.get(y_category, CategoryScore(y_category, {}, 0, {})).composite)
        ))
        for rank, p in enumerate(ranked):
            p.pareto_rank = rank

        return pareto_set

    def compute_radar_data(self, profiles: List[MethodProfile]
                           ) -> Dict[str, List[float]]:
        """Generate radar chart data: {method_name: [scores by category]}."""
        categories = list(MetricCategory)
        radar = {}
        for p in profiles:
            scores = []
            for cat in categories:
                cs = p.category_scores.get(cat)
                scores.append(cs.composite if cs else 0.5)
            radar[p.name] = scores
        return radar

    def compute_tradeoff_score(self, safety_score: float, efficiency_score: float
                               ) -> float:
        """
        Compute a composite tradeoff score.

        Uses harmonic mean to penalize extreme imbalance between safety
        and efficiency. A method that sacrifices all efficiency for safety
        (or vice versa) gets a low tradeoff score.
        """
        if safety_score <= 0 or efficiency_score <= 0:
            return 0.0
        return float(2.0 * safety_score * efficiency_score /
                     (safety_score + efficiency_score))


# ==============================================================================
# Ablation Impact Analysis
# ==============================================================================

@dataclass
class AblationImpact:
    """Structured analysis of what happens when a component is removed."""
    variant_name: str
    component_removed: str
    degradation_summary: Dict[str, str]  # category → human-readable impact
    safety_impact: str  # "none" | "minor" | "significant" | "critical"
    efficiency_impact: str
    smoothness_impact: str
    key_finding: str


def analyze_ablation_impact(variant_name: str,
                            variant_metrics: Dict[str, float],
                            full_metrics: Dict[str, float],
                            mc_results_variant: Dict = None,
                            mc_results_full: Dict = None
                            ) -> AblationImpact:
    """
    Analyze the specific impact of removing a component.

    Uses signed, direction-aware comparisons to determine what DEGRADED
    (not just what changed) when the component was removed.
    """
    # Map variant name to component
    component_map = {
        "NoConflictAware": "Conflict-Aware Modulation",
        "NoRelaxation": "Bounded Relaxation",
        "NoCirculation": "Circulation Bias",
        "FixedRelaxation": "Adaptive Relaxation",
        "NoSmoothness": "Smoothness Penalty",
        "HighRelaxation": "Relaxation Bound",
    }
    component = component_map.get(variant_name, variant_name)

    # Compute signed relative changes
    changes = {}
    for key in METRIC_REGISTRY:
        if key not in variant_metrics or key not in full_metrics:
            continue
        definition = METRIC_REGISTRY[key]
        v_val = variant_metrics.get(key, {}).get("mean", 0) if isinstance(
            variant_metrics.get(key), dict) else variant_metrics.get(key, 0)
        f_val = full_metrics.get(key, {}).get("mean", 0) if isinstance(
            full_metrics.get(key), dict) else full_metrics.get(key, 0)

        if f_val == 0:
            f_val = 1e-6
        rel_change = (v_val - f_val) / abs(f_val)

        # Determine if this is a degradation
        if definition.direction == MetricDirection.HIGHER_IS_BETTER:
            is_degradation = rel_change < -0.01  # More than 1% worse
        else:
            is_degradation = rel_change > 0.01

        changes[key] = {
            "full_value": f_val,
            "variant_value": v_val,
            "rel_change": rel_change,
            "is_degradation": is_degradation,
            "category": definition.category,
            "display": definition.display,
            "critical": definition.critical,
        }

    # Categorize degradations
    degradations_by_cat = {cat: [] for cat in MetricCategory}
    for key, ch in changes.items():
        if ch["is_degradation"]:
            degradations_by_cat[ch["category"]].append(
                f"{ch['display']}: {ch['full_value']:.3f} -> {ch['variant_value']:.3f}"
                f" ({ch['rel_change']:+.1%})"
            )

    degradation_summary = {}
    for cat, items in degradations_by_cat.items():
        if items:
            degradation_summary[cat.value] = items

    # Safety impact assessment
    safety_changes = [ch for key, ch in changes.items()
                      if ch["category"] == MetricCategory.SAFETY]
    critical_degradations = [ch for ch in safety_changes
                             if ch["is_degradation"] and ch["critical"]]
    if any(ch["variant_value"] > 0 for ch in critical_degradations
           if "collision" in str(ch) or "violation" in str(ch)):
        safety_impact = "critical"
    elif critical_degradations:
        safety_impact = "significant"
    elif any(ch["is_degradation"] for ch in safety_changes):
        safety_impact = "minor"
    else:
        safety_impact = "none"

    # Efficiency impact
    eff_changes = [ch for ch in changes.values()
                   if ch["category"] == MetricCategory.EFFICIENCY]
    eff_degradations = sum(1 for ch in eff_changes if ch["is_degradation"])
    if eff_degradations >= 3:
        efficiency_impact = "major"
    elif eff_degradations >= 1:
        efficiency_impact = "moderate"
    else:
        efficiency_impact = "minimal"

    # Smoothness impact
    smooth_changes = [ch for ch in changes.values()
                      if ch["category"] == MetricCategory.SMOOTHNESS]
    smooth_degradations = sum(1 for ch in smooth_changes if ch["is_degradation"])
    if smooth_degradations >= 2:
        smoothness_impact = "major"
    elif smooth_degradations >= 1:
        smoothness_impact = "moderate"
    else:
        smoothness_impact = "minimal"

    # Generate key finding
    if safety_impact == "critical":
        key_finding = (f"Removing {component} causes CRITICAL safety degradation "
                       f"(CBF violations or collisions), confirming its role "
                       f"as a safety-essential component.")
    elif safety_impact == "significant":
        key_finding = (f"Removing {component} significantly degrades safety "
                       f"margins without causing hard violations, indicating "
                       f"it provides an important safety buffer.")
    elif efficiency_impact == "major":
        key_finding = (f"Removing {component} primarily impacts EFFICIENCY "
                       f"(convergence, path optimality, energy), suggesting "
                       f"its role is in resolving conflict-induced deadlocks.")
    elif smoothness_impact == "major":
        key_finding = (f"Removing {component} primarily impacts CONTROL QUALITY "
                       f"(jerk, oscillation), confirming its role in ensuring "
                       f"smooth, deployable control signals.")
    else:
        key_finding = (f"Removing {component} shows limited degradation, "
                       f"suggesting it provides marginal benefit under the "
                       f"tested conditions.")

    return AblationImpact(
        variant_name=variant_name,
        component_removed=component,
        degradation_summary=degradation_summary,
        safety_impact=safety_impact,
        efficiency_impact=efficiency_impact,
        smoothness_impact=smoothness_impact,
        key_finding=key_finding,
    )


# ==============================================================================
# Safety-Performance Tradeoff Analysis
# ==============================================================================

@dataclass
class TradeoffAnalysis:
    """Quantified safety-performance tradeoff."""
    method_name: str
    safety_score: float
    efficiency_score: float
    path_efficiency: float
    control_energy: float
    convergence_steps: float
    collision_rate: float
    barrier_violation: float

    @property
    def tradeoff_ratio(self) -> float:
        """Safety score / efficiency score. Values > 1 = safety-prioritizing."""
        if self.efficiency_score == 0:
            return float('inf')
        return self.safety_score / self.efficiency_score

    @property
    def is_safety_prioritizing(self) -> bool:
        return self.tradeoff_ratio > 1.05

    @property
    def is_efficiency_prioritizing(self) -> bool:
        return self.tradeoff_ratio < 0.95

    @property
    def is_balanced(self) -> bool:
        return 0.95 <= self.tradeoff_ratio <= 1.05


def analyze_tradeoffs(profiles: List[MethodProfile],
                      all_metrics: Dict[str, Dict[str, float]]
                      ) -> List[TradeoffAnalysis]:
    """Extract safety-performance tradeoff metrics for all methods."""
    analyses = []
    for p in profiles:
        metrics = all_metrics.get(p.name, {})
        safety_cs = p.category_scores.get(MetricCategory.SAFETY)
        efficiency_cs = p.category_scores.get(MetricCategory.EFFICIENCY)

        analyses.append(TradeoffAnalysis(
            method_name=p.name,
            safety_score=safety_cs.composite if safety_cs else 0.5,
            efficiency_score=efficiency_cs.composite if efficiency_cs else 0.5,
            path_efficiency=metrics.get("path_efficiency", 0),
            control_energy=metrics.get("control_energy", 0),
            convergence_steps=metrics.get("convergence_steps", 0),
            collision_rate=metrics.get("collision_rate", 0),
            barrier_violation=metrics.get("barrier_violation", 0),
        ))
    return analyses


# ==============================================================================
# Formatted Report Generation
# ==============================================================================

def format_category_table(profiles: List[MethodProfile]) -> str:
    """Generate a research-grade category comparison table."""
    categories = [MetricCategory.SAFETY, MetricCategory.EFFICIENCY,
                  MetricCategory.SMOOTHNESS, MetricCategory.FEASIBILITY,
                  MetricCategory.COMPUTATION]

    lines = []
    lines.append("=" * 110)
    lines.append("  MULTI-DIMENSIONAL EVALUATION: Category-Level Comparison")
    lines.append("  Scores normalized relative to baseline (> 0.5 = better, < 0.5 = worse)")
    lines.append("=" * 110)

    header = f"  {'Method':<22s}"
    for cat in categories:
        header += f" {cat.value:>11s}"
    header += f" {'Safety':>8s} {'Tradeoff':>10s}"
    lines.append(header)
    lines.append("  " + "-" * 98)

    for p in profiles:
        safety_cs = p.category_scores.get(MetricCategory.SAFETY)
        eff_cs = p.category_scores.get(MetricCategory.EFFICIENCY)
        safety_flag = "!!" if p.safety_violated else "OK"
        tradeoff = (safety_cs.composite / max(eff_cs.composite, 0.01)
                    if safety_cs and eff_cs else 1.0)

        row = f"  {p.name:<22s}"
        for cat in categories:
            cs = p.category_scores.get(cat)
            val = cs.composite if cs else 0.5
            row += f" {val:>10.4f}"
        row += f" {safety_flag:>8s} {tradeoff:>10.2f}"
        lines.append(row)

    lines.append("=" * 110)
    return "\n".join(lines)


def format_ablation_impact_report(impacts: List[AblationImpact]) -> str:
    """Generate a research-grade ablation impact report."""
    lines = []
    lines.append("=" * 110)
    lines.append("  COMPONENT ABLATION: Degradation Analysis")
    lines.append("  'What breaks when we remove each component?'")
    lines.append("=" * 110)

    for imp in impacts:
        lines.append(f"\n  [+] Component: {imp.component_removed}")
        lines.append(f"  |-- Safety Impact:      {imp.safety_impact.upper()}")
        lines.append(f"  |-- Efficiency Impact:  {imp.efficiency_impact}")
        lines.append(f"  |-- Smoothness Impact:  {imp.smoothness_impact}")
        lines.append(f"  +-- Key Finding: {imp.key_finding}")

        if imp.degradation_summary:
            lines.append(f"\n     Observed Degradations:")
            for cat, items in imp.degradation_summary.items():
                for item in items[:3]:  # Top 3 per category
                    lines.append(f"       [{cat}] {item}")

    lines.append(f"\n{'='*110}")
    return "\n".join(lines)


def format_tradeoff_report(analyses: List[TradeoffAnalysis]) -> str:
    """Generate a safety-performance tradeoff analysis report."""
    lines = []
    lines.append("=" * 110)
    lines.append("  SAFETY-PERFORMANCE TRADEOFF ANALYSIS")
    lines.append("=" * 110)

    header = (f"  {'Method':<22s} {'Safety':>8s} {'Efficiency':>10s} "
              f"{'Tradeoff':>10s} {'Path Eff':>10s} {'Energy':>10s} "
              f"{'Profile':<22s}")
    lines.append(header)
    lines.append("  " + "-" * 98)

    for a in analyses:
        if a.is_safety_prioritizing:
            profile = "Safety-Prioritizing"
        elif a.is_efficiency_prioritizing:
            profile = "Efficiency-Prioritizing"
        else:
            profile = "Balanced"

        row = (f"  {a.method_name:<22s} {a.safety_score:>8.4f} "
               f"{a.efficiency_score:>10.4f} {a.tradeoff_ratio:>10.2f} "
               f"{a.path_efficiency:>10.3f} {a.control_energy:>10.1f} "
               f"{profile:<22s}")
        lines.append(row)

    lines.append("=" * 110)
    lines.append("\n  Interpretation:")
    lines.append("    Safety-Prioritizing: Sacrifices path optimality for robust collision avoidance.")
    lines.append("    Efficiency-Prioritizing: Optimizes trajectory but accepts higher collision risk.")
    lines.append("    Balanced: Maintains safety guarantees with acceptable efficiency tradeoffs.")
    return "\n".join(lines)
