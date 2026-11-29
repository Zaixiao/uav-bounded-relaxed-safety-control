"""
Failure Analysis Framework
============================

Systematic failure tracking and categorization for safety-critical control.

Tracks:
    - QP solver failures (exception, infeasible, timeout)
    - Collision events (physical contact with obstacles)
    - Timeout events (goal not reached within max steps)
    - Fallback activations (how often safe fallback was used)

Categorizes failures by:
    - Root cause (conflict level, obstacle proximity, solver issues)
    - Failure mode (infeasible QP, collision, timeout)
    - Recovery behavior (did fallback prevent collision?)
"""

import numpy as np


class FailureAnalyzer:
    """
    Track and analyze failures across trials.

    Parameters
    ----------
    method_name : str — Name of the controller being analyzed.
    """

    def __init__(self, method_name="unknown"):
        self.method_name = method_name

        # Failure counts per trial
        self.qp_exceptions = []       # solver crashed
        self.qp_infeasible = []       # u.value is None
        self.collision_events = []     # physical collision
        self.timeout_events = []       # goal not reached
        self.fallback_events = []      # safe fallback activated

        # Context at failure time
        self.failure_contexts = []     # (conflict, barrier, velocity) at failure

        # Recovery tracking
        self.fallback_recovery_success = []  # did fallback prevent collision?

    def record_step(self, qp_failed, failure_cause, collision, conflict,
                    barrier_value, velocity_norm, fallback_used):
        """
        Record per-step failure data.

        Parameters
        ----------
        qp_failed : bool
        failure_cause : str or None
        collision : bool
        conflict : float
        barrier_value : float
        velocity_norm : float
        fallback_used : bool
        """
        if qp_failed:
            if failure_cause and "exception" in str(failure_cause).lower():
                self.qp_exceptions.append(1)
            else:
                self.qp_infeasible.append(1)
            self.failure_contexts.append({
                "conflict": conflict,
                "barrier_value": barrier_value,
                "velocity_norm": velocity_norm,
            })

        if collision:
            self.collision_events.append(1)

        if fallback_used:
            self.fallback_events.append(1)
            # Recovery: fallback succeeded if no collision occurred
            self.fallback_recovery_success.append(not collision)

    def end_trial(self, goal_reached, total_steps, max_steps):
        """Record trial-level outcomes."""
        if not goal_reached or total_steps >= max_steps:
            self.timeout_events.append(1)

    @property
    def qp_failure_rate(self):
        total_qp = (len(self.qp_exceptions) + len(self.qp_infeasible))
        # Per-step rate (approximate)
        return total_qp

    @property
    def collision_rate_per_step(self):
        return len(self.collision_events)

    @property
    def fallback_activation_rate(self):
        return len(self.fallback_events)

    @property
    def fallback_recovery_rate(self):
        if not self.fallback_recovery_success:
            return 1.0
        return np.mean(self.fallback_recovery_success)

    @property
    def primary_failure_mode(self):
        """Determine dominant failure mode."""
        counts = {
            "QP exception": len(self.qp_exceptions),
            "QP infeasible": len(self.qp_infeasible),
            "Collision": len(self.collision_events),
            "Timeout": len(self.timeout_events),
        }
        if sum(counts.values()) == 0:
            return "None (all steps nominal)"
        return max(counts, key=counts.get)

    def summary(self):
        """Generate failure analysis summary."""
        return {
            "method": self.method_name,
            "qp_exception_count": len(self.qp_exceptions),
            "qp_infeasible_count": len(self.qp_infeasible),
            "collision_count": len(self.collision_events),
            "timeout_count": len(self.timeout_events),
            "fallback_activation_count": len(self.fallback_events),
            "fallback_recovery_rate": self.fallback_recovery_rate,
            "primary_failure_mode": self.primary_failure_mode,
            "avg_conflict_at_failure": (np.mean([c["conflict"] for c in self.failure_contexts])
                                        if self.failure_contexts else 0.0),
            "avg_barrier_at_failure": (np.mean([c["barrier_value"] for c in self.failure_contexts])
                                       if self.failure_contexts else 0.0),
        }


def compare_failure_modes(analyzers_dict):
    """
    Compare failure modes across methods.

    Parameters
    ----------
    analyzers_dict : dict {method_name: FailureAnalyzer}

    Returns
    -------
    comparison : dict
    """
    comparison = {}
    for name, analyzer in analyzers_dict.items():
        comparison[name] = analyzer.summary()
    return comparison
