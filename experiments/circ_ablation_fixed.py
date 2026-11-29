"""
Targeted circulation comparison: ConflictAwareRelaxation vs FullMethod.
Uses corrected path_efficiency metric. Same MC settings as Part A.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy import stats as scipy_stats
import time

from evaluation.monte_carlo import MonteCarloRunner, cohens_d, _extract_raw_values
from simulation.scenarios import scenario_forced_relaxation
from controllers.adaptive_qp_wrapper import AdaptiveQPController


SHARED_KWARGS = dict(
    delta_max=0.4, k_conflict=2.0, p_base=10.0, beta=2.0,
    alpha1=2.0, alpha2=2.0, gamma=2.0, alpha_v=1.0, u_max=8.0,
    safe_margin=0.25, d_safe=0.25, d_collision=0.0, smoothness_weight=0.3,
    k_p=1.0, k_d=2.0, k_circ=3.0,
)


def make_car(goal):
    return AdaptiveQPController(
        goal=goal, **SHARED_KWARGS,
        enable_relaxation=True, enable_conflict_aware=True,
        enable_circulation=False, enable_smoothness=True,
    )


def make_fm(goal):
    return AdaptiveQPController(
        goal=goal, **SHARED_KWARGS,
        enable_relaxation=True, enable_conflict_aware=True,
        enable_circulation=True, enable_smoothness=True,
    )


def main():
    n_trials = 50
    obstacles, start, goal = scenario_forced_relaxation()

    mc = MonteCarloRunner(
        n_trials=n_trials,
        randomize_initial_state=True,
        randomize_obstacles=False,
        noise_std_pos=0.2,
        noise_std_obs=0.0,
        seed=42,
    )

    results = {}
    raw_values = {}

    for name, factory in [("ConflictAwareRelaxation", make_car),
                           ("FullMethod (Ours)", make_fm)]:
        print(f"\n  [{name}] {n_trials} trials...")
        t0 = time.time()
        mc_results, trial_data = mc.run(
            controller_factory=factory,
            base_obstacles=obstacles,
            base_start=start,
            base_goal=goal,
            max_steps=800,
            failure_analyzer=None,
        )
        elapsed = time.time() - t0
        results[name] = mc_results
        raw_values[name] = {}
        for metric in ["goal_reached", "path_efficiency",
                       "heading_variance", "barrier_violation",
                       "min_obs_distance"]:
            raw = _extract_raw_values(mc_results, metric)
            raw_values[name][metric] = raw
            m = np.mean(raw)
            s = np.std(raw, ddof=1)
            print(f"    {elapsed:.0f}s | {metric}: {m:.4f} +/- {s:.4f}")

    # ── Statistical comparison ──
    print(f"\n{'='*70}")
    print(f"  ConflictAwareRelaxation vs FullMethod (Ours)")
    print(f"  n = {n_trials} trials each")
    print(f"{'='*70}")
    print(f"\n  {'Metric':<24s} {'CAR':>18s} {'FullMethod':>18s} "
          f"{'p-value':>12s} {'Cohen d':>10s} {'Sig':>6s}")
    print(f"  {'-'*24} {'-'*18} {'-'*18} {'-'*12} {'-'*10} {'-'*6}")

    for metric in ["goal_reached", "path_efficiency", "heading_variance",
                   "barrier_violation", "min_obs_distance"]:
        car = raw_values["ConflictAwareRelaxation"][metric]
        fm = raw_values["FullMethod (Ours)"][metric]

        t_stat, p_val = scipy_stats.ttest_ind(fm, car, equal_var=False)
        d = cohens_d(fm, car)

        stars = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"

        print(f"  {metric:<24s} {np.mean(car):8.4f}+/-{np.std(car,ddof=1):.4f}  "
              f"{np.mean(fm):8.4f}+/-{np.std(fm,ddof=1):.4f}  "
              f"{p_val:11.4f}  {d:+9.3f}  {stars:>6s}")

    # ── Raw trial-level data for path_eff distribution ──
    print(f"\n  Path Efficiency — per-trial ranges:")
    print(f"    CAR:  [{raw_values['ConflictAwareRelaxation']['path_efficiency'].min():.4f}, "
          f"{raw_values['ConflictAwareRelaxation']['path_efficiency'].max():.4f}]")
    print(f"    FM:   [{raw_values['FullMethod (Ours)']['path_efficiency'].min():.4f}, "
          f"{raw_values['FullMethod (Ours)']['path_efficiency'].max():.4f}]")

    # Verify all <= 1.0
    car_pe = raw_values["ConflictAwareRelaxation"]["path_efficiency"]
    fm_pe = raw_values["FullMethod (Ours)"]["path_efficiency"]
    over_one = (car_pe > 1.0 + 1e-9).sum() + (fm_pe > 1.0 + 1e-9).sum()
    print(f"\n  Path efficiency > 1.0 count: {over_one} / {2*n_trials} "
          f"({'FIX VERIFIED' if over_one == 0 else 'BUG STILL PRESENT'})")


if __name__ == "__main__":
    main()
