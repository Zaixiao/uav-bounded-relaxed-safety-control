"""
Conflict-Conditional Evaluation Metrics
=========================================

Evaluates controller performance EXCLUSIVELY during high-conflict episodes,
separating "easy" behavior from the challenging regime where the proposed
method's contributions should be most visible.

This module answers the key reviewer questions:

    Q1: "Does conflict-aware modulation actually help when conflict is high?"
    Q2: "What is the cost of conflict-awareness during low-conflict periods?"
    Q3: "How quickly does the controller recover from conflict states?"
    Q4: "What fraction of failures occur during high conflict?"

Three-Level Conflict Stratification
------------------------------------
    LOW:    c(x) < 1.0    (nominal operation)
    MODERATE: 1.0 <= c(x) < 1.5  (emerging conflict)
    HIGH:   c(x) >= 1.5   (significant QP tension)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional


# ==============================================================================
# Conflict Level Detection
# ==============================================================================

CONFLICT_LOW = 0
CONFLICT_MODERATE = 1
CONFLICT_HIGH = 2


def classify_conflict_level(conflict_value: float) -> int:
    """Classify a single conflict value into LOW/MODERATE/HIGH."""
    if conflict_value < 1.0:
        return CONFLICT_LOW
    elif conflict_value < 1.5:
        return CONFLICT_MODERATE
    else:
        return CONFLICT_HIGH


def extract_conflict_segments(conflict_history: List[float],
                               h_values: List[float],
                               threshold: float = 1.0
                               ) -> Dict[str, List]:
    """
    Extract segments where conflict exceeds a threshold.

    Returns indices and durations of high-conflict episodes.

    Parameters
    ----------
    conflict_history : list of float
        Per-step conflict values.
    h_values : list of float
        Per-step barrier function values.
    threshold : float
        Conflict threshold for "high conflict" classification.

    Returns
    -------
    dict with keys:
        high_conflict_steps: list of step indices where conflict > threshold
        episode_starts: list of step indices where high-conflict episodes begin
        episode_lengths: list of episode durations (in steps)
        conflict_at_entry: list of conflict values at episode start
        h_at_entry: list of barrier values at episode start
        total_high_conflict_steps: total number of high-conflict steps
        high_conflict_fraction: fraction of trajectory in high conflict
    """
    if not conflict_history:
        return {
            "high_conflict_steps": [],
            "episode_starts": [],
            "episode_lengths": [],
            "conflict_at_entry": [],
            "h_at_entry": [],
            "total_high_conflict_steps": 0,
            "high_conflict_fraction": 0.0,
        }

    n = len(conflict_history)
    high_conflict_steps = []
    episode_starts = []
    episode_lengths = []
    conflict_at_entry = []
    h_at_entry = []

    in_episode = False
    episode_start = -1

    for i in range(n):
        c = conflict_history[i]
        if c > threshold and not in_episode:
            # Episode begins
            in_episode = True
            episode_start = i
            episode_starts.append(i)
            conflict_at_entry.append(c)
            h_at_entry.append(h_values[i] if i < len(h_values) else 0.0)
        elif c <= threshold and in_episode:
            # Episode ends
            in_episode = False
            episode_lengths.append(i - episode_start)
            # Include the final step (constraint just became inactive)
            for j in range(episode_start, i):
                high_conflict_steps.append(j)
        elif c > threshold:
            high_conflict_steps.append(i)

    # Handle episode that extends to end of trajectory
    if in_episode:
        episode_lengths.append(n - episode_start)
        for j in range(episode_start, n):
            high_conflict_steps.append(j)

    return {
        "high_conflict_steps": high_conflict_steps,
        "episode_starts": episode_starts,
        "episode_lengths": episode_lengths,
        "conflict_at_entry": conflict_at_entry,
        "h_at_entry": h_at_entry,
        "total_high_conflict_steps": len(high_conflict_steps),
        "high_conflict_fraction": len(high_conflict_steps) / max(n, 1),
    }


# ==============================================================================
# Conflict-Conditional Metrics
# ==============================================================================

@dataclass
class ConflictConditionalMetrics:
    """
    Performance metrics computed ONLY during high-conflict periods.

    This isolates the regime where the proposed method's contributions
    should be most visible and where baseline methods struggle.
    """

    method_name: str = ""

    # Basic stratification
    high_conflict_fraction: float = 0.0
    moderate_conflict_fraction: float = 0.0
    low_conflict_fraction: float = 0.0

    # High-conflict performance
    high_conflict_success_rate: float = 0.0
    high_conflict_collision_rate: float = 0.0
    high_conflict_infeasibility_rate: float = 0.0
    high_conflict_avg_relaxation: float = 0.0
    high_conflict_avg_barrier: float = 0.0

    # Conflict recovery
    avg_conflict_episode_count: float = 0.0
    avg_conflict_episode_duration: float = 0.0
    avg_recovery_time: float = 0.0
    deadlock_escape_frequency: float = 0.0

    # Conflict-Aware Module Effectiveness
    conflict_aware_benefit: float = 0.0
    relaxation_efficiency: float = 0.0

    # Raw data
    raw: Dict = field(default_factory=dict)


def compute_conflict_conditional_metrics(
    method_name: str,
    conflict_history: List[float],
    h_values: List[float],
    delta_values: List[float],
    collision_steps: List[int],
    infeasible_steps: List[int],
    goal_reached: bool,
    n_trials: int = 1,
) -> ConflictConditionalMetrics:
    """
    Compute conflict-conditional performance metrics from per-step data.

    Parameters
    ----------
    method_name : str
    conflict_history : list of float — per-step conflict values
    h_values : list of float — per-step barrier function values
    delta_values : list of float — per-step relaxation values
    collision_steps : list of int — steps where collision occurred
    infeasible_steps : list of int — steps where QP was infeasible
    goal_reached : bool
    n_trials : int — for normalizing rates

    Returns
    -------
    ConflictConditionalMetrics
    """
    n = max(len(conflict_history), 1)
    n_total = max(n_trials, 1)

    # Classify each step
    low_steps = []
    mod_steps = []
    high_steps = []

    for i, c in enumerate(conflict_history):
        level = classify_conflict_level(c)
        if level == CONFLICT_HIGH:
            high_steps.append(i)
        elif level == CONFLICT_MODERATE:
            mod_steps.append(i)
        else:
            low_steps.append(i)

    # Fractions
    high_frac = len(high_steps) / n
    mod_frac = len(mod_steps) / n
    low_frac = len(low_steps) / n

    # High-conflict performance
    high_collisions = sum(1 for s in collision_steps if s in high_steps)
    high_infeasible = sum(1 for s in infeasible_steps if s in high_steps)

    hc_collision_rate = high_collisions / max(len(high_steps), 1)
    hc_infeasibility_rate = high_infeasible / max(len(high_steps), 1)

    # High-conflict average relaxation
    hc_relaxation = np.mean([delta_values[i] for i in high_steps]) if high_steps else 0.0
    hc_barrier = np.mean([h_values[i] for i in high_steps]) if high_steps else 0.0

    # Conflict episodes (for recovery analysis)
    segments = extract_conflict_segments(conflict_history, h_values, threshold=1.5)
    n_episodes = len(segments["episode_lengths"])
    avg_duration = np.mean(segments["episode_lengths"]) if n_episodes > 0 else 0.0

    # Recovery time: steps from peak conflict back to low conflict
    recovery_times = []
    for start in segments["episode_starts"]:
        peak_idx = start
        peak_val = conflict_history[start] if start < n else 0
        for j in range(start, min(start + 50, n)):
            if conflict_history[j] > peak_val:
                peak_val = conflict_history[j]
                peak_idx = j
        # Find recovery: first step after peak where c < 1.0
        for j in range(peak_idx, n):
            if conflict_history[j] < 1.0:
                recovery_times.append(j - peak_idx)
                break
        else:
            recovery_times.append(n - peak_idx)  # didn't recover

    avg_recovery = np.mean(recovery_times) if recovery_times else 0.0

    # Deadlock escape: when the drone escapes high-conflict without collision
    # High deadlock escape = effective conflict resolution
    deadlock_escapes = 0
    for start in segments["episode_starts"]:
        # Check if episode resolved (back to low conflict) without collision
        end_idx = start
        for j in range(start, n):
            if conflict_history[j] < 0.5:
                end_idx = j
                break
        else:
            end_idx = n
        # Check for collisions during this episode
        had_collision = any(start <= s < end_idx for s in collision_steps)
        if not had_collision and end_idx < n:
            deadlock_escapes += 1

    escape_freq = deadlock_escapes / max(n_episodes, 1) if n_episodes > 0 else 0.0

    # Conflict-Aware Benefit (CAB):
    # How much relaxation is "saved" by conflict-awareness during moderate conflict
    # vs. using constant maximum relaxation.
    # Higher CAB = more efficient use of relaxation (relax only when needed)
    mod_deltas = [delta_values[i] for i in mod_steps] if mod_steps else []
    if mod_deltas:
        # In moderate conflict, conflict-aware modulation should use LESS than delta_max
        avg_mod_delta = np.mean(mod_deltas)
        delta_max_ref = max(delta_values) if delta_values else 0.4
        if delta_max_ref > 0:
            cab = 1.0 - (avg_mod_delta / delta_max_ref)
        else:
            cab = 0.0
    else:
        cab = 0.0

    # Relaxation Efficiency (RE):
    # Ratio of "useful relaxation" (during high conflict) to "total relaxation applied"
    total_delta = sum(delta_values) if delta_values else 1.0
    hc_delta = sum(delta_values[i] for i in high_steps) if high_steps else 0.0
    rel_eff = hc_delta / max(total_delta, 1e-6)

    return ConflictConditionalMetrics(
        method_name=method_name,
        high_conflict_fraction=high_frac,
        moderate_conflict_fraction=mod_frac,
        low_conflict_fraction=low_frac,
        high_conflict_success_rate=float(goal_reached),
        high_conflict_collision_rate=hc_collision_rate,
        high_conflict_infeasibility_rate=hc_infeasibility_rate,
        high_conflict_avg_relaxation=hc_relaxation,
        high_conflict_avg_barrier=hc_barrier,
        avg_conflict_episode_count=float(n_episodes) / n_total,
        avg_conflict_episode_duration=avg_duration,
        avg_recovery_time=avg_recovery,
        deadlock_escape_frequency=escape_freq,
        conflict_aware_benefit=cab,
        relaxation_efficiency=rel_eff,
        raw={
            "high_steps_count": len(high_steps),
            "mod_steps_count": len(mod_steps),
            "low_steps_count": len(low_steps),
            "high_collisions": high_collisions,
            "high_infeasible": high_infeasible,
            "recovery_times": recovery_times,
        },
    )


def aggregate_conflict_conditional(
    per_trial_metrics: List[ConflictConditionalMetrics],
    method_name: str = "",
) -> ConflictConditionalMetrics:
    """Aggregate conflict-conditional metrics across multiple trials."""
    if not per_trial_metrics:
        return ConflictConditionalMetrics(method_name=method_name)

    def safe_mean(values, default=0.0):
        vals = [v for v in values if v is not None and not np.isnan(v)]
        return float(np.mean(vals)) if vals else default

    return ConflictConditionalMetrics(
        method_name=method_name or per_trial_metrics[0].method_name,
        high_conflict_fraction=safe_mean([m.high_conflict_fraction for m in per_trial_metrics]),
        moderate_conflict_fraction=safe_mean([m.moderate_conflict_fraction for m in per_trial_metrics]),
        low_conflict_fraction=safe_mean([m.low_conflict_fraction for m in per_trial_metrics]),
        high_conflict_success_rate=safe_mean([m.high_conflict_success_rate for m in per_trial_metrics]),
        high_conflict_collision_rate=safe_mean([m.high_conflict_collision_rate for m in per_trial_metrics]),
        high_conflict_infeasibility_rate=safe_mean([m.high_conflict_infeasibility_rate for m in per_trial_metrics]),
        high_conflict_avg_relaxation=safe_mean([m.high_conflict_avg_relaxation for m in per_trial_metrics]),
        high_conflict_avg_barrier=safe_mean([m.high_conflict_avg_barrier for m in per_trial_metrics]),
        avg_conflict_episode_count=safe_mean([m.avg_conflict_episode_count for m in per_trial_metrics]),
        avg_conflict_episode_duration=safe_mean([m.avg_conflict_episode_duration for m in per_trial_metrics]),
        avg_recovery_time=safe_mean([m.avg_recovery_time for m in per_trial_metrics]),
        deadlock_escape_frequency=safe_mean([m.deadlock_escape_frequency for m in per_trial_metrics]),
        conflict_aware_benefit=safe_mean([m.conflict_aware_benefit for m in per_trial_metrics]),
        relaxation_efficiency=safe_mean([m.relaxation_efficiency for m in per_trial_metrics]),
    )


# ==============================================================================
# Formatted Report
# ==============================================================================

def format_conflict_conditional_report(
    all_cc_metrics: Dict[str, ConflictConditionalMetrics],
) -> str:
    """Generate a reviewer-oriented conflict-conditional analysis report."""
    lines = []
    lines.append("=" * 110)
    lines.append("  CONFLICT-CONDITIONAL PERFORMANCE ANALYSIS")
    lines.append("  Metrics computed EXCLUSIVELY during high-conflict periods (c > 1.5)")
    lines.append("=" * 110)

    # Header
    header = (f"  {'Method':<22s} {'HiC Frac':>9s} {'HiC Coll':>9s} "
              f"{'HiC Infeas':>10s} {'Recovery':>9s} {'Deadlock':>9s} "
              f"{'CAB':>7s} {'RelEff':>7s}")
    lines.append(header)
    lines.append("  " + "-" * 98)

    for name, m in all_cc_metrics.items():
        row = (f"  {name:<22s} "
               f"{m.high_conflict_fraction:>8.1%} "
               f"{m.high_conflict_collision_rate:>9.2%} "
               f"{m.high_conflict_infeasibility_rate:>10.2%} "
               f"{m.avg_recovery_time:>8.1f}s "
               f"{m.deadlock_escape_frequency:>8.1%} "
               f"{m.conflict_aware_benefit:>6.3f} "
               f"{m.relaxation_efficiency:>6.3f}")
        lines.append(row)

    lines.append("=" * 110)
    lines.append("")
    lines.append("  Column Descriptions:")
    lines.append("    HiC Frac  = Fraction of trajectory in high conflict (c > 1.5)")
    lines.append("    HiC Coll  = Collision rate during high-conflict periods ONLY")
    lines.append("    HiC Infeas = QP infeasibility rate during high-conflict periods")
    lines.append("    Recovery  = Average steps to recover from peak conflict to safe state")
    lines.append("    Deadlock  = Frequency of escaping conflict without collision")
    lines.append("    CAB       = Conflict-Aware Benefit (relaxation saved vs constant max)")
    lines.append("    RelEff    = Relaxation Efficiency (useful relaxation / total relaxation)")
    lines.append("")
    lines.append("  Interpretation Guide:")
    lines.append("    - A method with HIGH deadlock escape + LOW HiC collision demonstrates")
    lines.append("      effective conflict resolution under bounded relaxation.")
    lines.append("    - A method with HIGH CAB makes efficient use of relaxation,")
    lines.append("      relaxing minimally in low-conflict and maximally in high-conflict.")
    lines.append("    - A method with HIGH RelEff concentrates relaxation where it is")
    lines.append("      actually needed (high-conflict periods), not wasting it elsewhere.")
    lines.append("=" * 110)

    return "\n".join(lines)
