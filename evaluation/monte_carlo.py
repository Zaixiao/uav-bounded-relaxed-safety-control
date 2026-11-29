"""
Monte Carlo Experiment Pipeline
=================================

Statistically rigorous multi-trial evaluation with:
    - Randomized initial conditions, obstacle positions, disturbances
    - Automatic success/failure/collision/infeasibility tracking
    - Statistical aggregation: mean, std, median, CI
    - Significance testing: t-test, Wilcoxon

This replaces single-run "demo" evaluation with statistically meaningful
research-grade comparison.
"""

import numpy as np
import copy
import time
from scipy import stats as scipy_stats

from dynamics.double_integrator_3d import DoubleIntegrator3D
from simulation.environment_3d import UAV3DEnvironment
from evaluation.metrics import EvaluationMetrics


class MonteCarloRunner:
    """
    Monte Carlo experiment runner with statistical analysis.

    Parameters
    ----------
    n_trials : int
        Number of independent Monte Carlo trials.

    randomize_initial_state : bool
        Add Gaussian noise to initial state.

    randomize_obstacles : bool
        Perturb obstacle positions per trial.

    randomize_goal : bool
        Perturb goal position per trial.

    noise_std_pos : float
        Initial position randomization std [m].

    noise_std_obs : float
        Obstacle position perturbation std [m].

    enable_wind : bool
        Enable wind disturbance.

    enable_sensor_noise : bool
        Enable sensor noise.

    seed : int
        Base random seed for reproducibility.
    """

    def __init__(self, n_trials=50, randomize_initial_state=True,
                 randomize_obstacles=True, randomize_goal=False,
                 noise_std_pos=0.2, noise_std_obs=0.15,
                 enable_wind=False, enable_sensor_noise=False, seed=42):
        self.n_trials = n_trials
        self.randomize_initial_state = randomize_initial_state
        self.randomize_obstacles = randomize_obstacles
        self.randomize_goal = randomize_goal
        self.noise_std_pos = noise_std_pos
        self.noise_std_obs = noise_std_obs
        self.enable_wind = enable_wind
        self.enable_sensor_noise = enable_sensor_noise
        self.seed = seed

    def run(self, controller_factory, base_obstacles, base_start, base_goal,
            max_steps=800, failure_analyzer=None):
        """
        Run Monte Carlo trials.

        Parameters
        ----------
        controller_factory : callable (goal) → controller
        base_obstacles : list of dict
        base_start : np.ndarray, shape (6,)
        base_goal : np.ndarray, shape (3,)
        max_steps : int
        failure_analyzer : FailureAnalyzer or None
            If provided, record_step() is called each simulation step and
            end_trial() after each trial, so failure_analysis is derived from
            the SAME trial population as the Monte Carlo metrics.

        Returns
        -------
        mc_results : dict
            Aggregated statistics across all trials.
        all_trial_data : list of dict
            Per-trial detailed data.
        """
        trial_metrics = []
        all_trial_data = []

        for trial in range(self.n_trials):
            trial_seed = self.seed + trial * 100
            np.random.seed(trial_seed)

            # Randomize
            obstacles = copy.deepcopy(base_obstacles)
            if self.randomize_obstacles:
                for obs in obstacles:
                    if not obs.get("dynamic", False):
                        obs["pos"] = (np.asarray(obs["pos"], dtype=float) +
                                      np.random.randn(3) * self.noise_std_obs)

            start = base_start.copy()
            if self.randomize_initial_state:
                start[:3] += np.random.randn(3) * self.noise_std_pos
                start[3:6] += np.random.randn(3) * self.noise_std_pos * 0.5

            goal = base_goal.copy()
            if self.randomize_goal:
                goal += np.random.randn(3) * self.noise_std_pos * 0.5

            # Create environment
            dynamics = DoubleIntegrator3D(
                dt=0.05, v_max=5.0, a_max=8.0, k_drag=0.1,
                enable_wind=self.enable_wind,
                wind_mean=np.array([0.0, 1.5, 0.0]) if self.enable_wind else np.zeros(3),
                wind_gust_std=0.3 if self.enable_wind else 0.0,
                enable_noise=self.enable_sensor_noise,
                pos_noise_std=0.02 if self.enable_sensor_noise else 0.0,
                vel_noise_std=0.05 if self.enable_sensor_noise else 0.0,
            )

            env = UAV3DEnvironment(
                dynamics=dynamics, obstacles=obstacles,
                start=start, goal=goal, d_safe=0.25, d_collision=0.0,
                goal_tolerance=0.3, max_steps=max_steps,
            )

            # Create controller
            controller = controller_factory(goal)
            controller.reset()

            # Run episode
            obs = env.reset()
            traj = [env.get_true_state().copy()]
            info_history = []
            solve_times = []
            metrics_history = {}

            for step in range(max_steps):
                obs_state = env.get_observation()

                # Update dynamic obstacles
                current_obstacles = _update_dynamic(obstacles, dynamics.dt)

                t_start = time.time()
                u, ctrl_metrics = controller.compute_control(obs_state, current_obstacles)
                solve_times.append(time.time() - t_start)

                for k, v in ctrl_metrics.items():
                    if k not in metrics_history:
                        metrics_history[k] = []
                    metrics_history[k].append(v)

                _, info = env.step(u)
                info_history.append(info)
                traj.append(env.get_true_state().copy())

                if failure_analyzer is not None:
                    failure_analyzer.record_step(
                        qp_failed=ctrl_metrics.get("qp_failed", False),
                        failure_cause=ctrl_metrics.get("failure_cause", None),
                        collision=info.get("collision", False),
                        conflict=ctrl_metrics.get("conflict_level", 0),
                        barrier_value=ctrl_metrics.get("barrier_value_min", 0),
                        velocity_norm=ctrl_metrics.get("velocity_norm", 0),
                        fallback_used=ctrl_metrics.get("qp_failed", False),
                    )

                if env.is_done():
                    break

            if failure_analyzer is not None:
                failure_analyzer.end_trial(env.goal_reached, env.step_count, max_steps)

            traj_arr = np.array(traj)
            summary = {
                "total_steps": env.step_count,
                "goal_reached": env.goal_reached,
                "collision_count": env.collision_count,
                "path_length": _path_length(traj_arr),
                "final_distance": (info_history[-1]["distance_to_goal"]
                                   if info_history else 999.0),
                "min_obstacle_distance": (min(h["min_obstacle_distance"]
                                             for h in info_history)
                                         if info_history else 0.0),
            }

            eval_m = EvaluationMetrics(traj_arr, metrics_history, info_history,
                                       summary, solve_times, goal)
            trial_metrics.append(eval_m.compute_all())
            all_trial_data.append({
                "summary": summary,
                "traj": traj_arr,
                "solve_times": solve_times,
            })

        # Aggregate statistics
        mc_results = self._aggregate(trial_metrics)
        return mc_results, all_trial_data

    def _aggregate(self, trial_metrics):
        """Compute statistics across all trials, preserving raw values.

        Metrics that return NaN for non-converged trials (path_efficiency,
        convergence_steps) use nan-aware statistics; n_valid reports the
        number of trials with defined values.
        """
        metric_keys = list(trial_metrics[0].keys())
        aggregated = {}
        aggregated["_raw_values"] = {}

        for key in metric_keys:
            values = [tm[key] for tm in trial_metrics]
            arr = np.array(values, dtype=float)
            aggregated["_raw_values"][key] = arr.copy()

            has_nan = np.any(np.isnan(arr))
            n_total = len(arr)
            n_valid = int(np.sum(~np.isnan(arr)))

            if has_nan and n_valid > 0:
                mean_val = float(np.nanmean(arr))
                std_val = float(np.nanstd(arr, ddof=1)) if n_valid > 1 else 0.0
                se = std_val / np.sqrt(n_valid) if n_valid > 1 else 0.0
                aggregated[key] = {
                    "mean": mean_val,
                    "std": std_val,
                    "median": float(np.nanmedian(arr)),
                    "min": float(np.nanmin(arr)),
                    "max": float(np.nanmax(arr)),
                    "n": n_total,
                    "n_valid": n_valid,
                    "n_missing": n_total - n_valid,
                    "ci_95_lower": mean_val - 1.96 * se,
                    "ci_95_upper": mean_val + 1.96 * se,
                }
            elif has_nan and n_valid == 0:
                aggregated[key] = {
                    "mean": float('nan'),
                    "std": float('nan'),
                    "median": float('nan'),
                    "min": float('nan'),
                    "max": float('nan'),
                    "n": n_total,
                    "n_valid": 0,
                    "n_missing": n_total,
                    "ci_95_lower": float('nan'),
                    "ci_95_upper": float('nan'),
                }
            else:
                n = len(arr)
                mean_val = float(np.mean(arr))
                std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
                se = std_val / np.sqrt(n) if n > 1 else 0.0
                aggregated[key] = {
                    "mean": mean_val,
                    "std": std_val,
                    "median": float(np.median(arr)),
                    "min": float(np.min(arr)),
                    "max": float(np.max(arr)),
                    "n": n,
                    "ci_95_lower": mean_val - 1.96 * se,
                    "ci_95_upper": mean_val + 1.96 * se,
                }

        return aggregated


def _extract_raw_values(mc_results, metric_key):
    """Extract trial-level raw values from MC results."""
    if "_raw_values" in mc_results and metric_key in mc_results["_raw_values"]:
        return np.asarray(mc_results["_raw_values"][metric_key], dtype=float)
    return np.array([])


def cohens_d(x, y):
    """Cohen's d effect size between two independent samples."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return 0.0
    pooled_std = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) /
                         (nx + ny - 2))
    if pooled_std < 1e-10:
        return 0.0
    return float((np.mean(x) - np.mean(y)) / pooled_std)


def compare_mc_results(results_dict, metric_key, proposed_name=None):
    """
    Statistical comparison of multiple methods on one metric.

    Computes: t-test, Mann-Whitney U, Cohen's d, 95% CI for each pair.

    Parameters
    ----------
    results_dict : dict {method_name: mc_results}
    metric_key : str
    proposed_name : str or None — Method to test against all others.

    Returns
    -------
    comparison : dict
    """
    comparison = {"metric": metric_key, "methods": {}}

    for method, mc_results in results_dict.items():
        if metric_key in mc_results:
            comparison["methods"][method] = {
                k: v for k, v in mc_results[metric_key].items()
                if k not in ("_raw_values",)
            }

    # Significance tests: proposed vs each baseline
    if proposed_name and proposed_name in results_dict:
        proposed_vals = _extract_raw_values(results_dict[proposed_name], metric_key)
        comparison["significance"] = {}
        for method in results_dict:
            if method == proposed_name:
                continue
            baseline_vals = _extract_raw_values(results_dict[method], metric_key)
            n1, n2 = len(proposed_vals), len(baseline_vals)
            if n1 >= 5 and n2 >= 5:
                t_stat, t_p = scipy_stats.ttest_ind(proposed_vals, baseline_vals)
                try:
                    w_stat, w_p = scipy_stats.mannwhitneyu(
                        proposed_vals, baseline_vals, alternative='two-sided')
                except ValueError:
                    w_stat, w_p = 0.0, 1.0
                d = cohens_d(proposed_vals, baseline_vals)
                comparison["significance"][f"{proposed_name} vs {method}"] = {
                    "t_statistic": float(t_stat),
                    "t_test_p": float(t_p),
                    "mannwhitney_p": float(w_p),
                    "cohens_d": d,
                    "significant_0.05": float(t_p) < 0.05,
                    "effect_size": ("large" if abs(d) > 0.8 else
                                    "medium" if abs(d) > 0.5 else
                                    "small" if abs(d) > 0.2 else "negligible"),
                }

    return comparison


def compare_all_methods(all_mc_results, proposed_name=None, metrics=None):
    """
    Comprehensive multi-method multi-metric comparison.

    Parameters
    ----------
    all_mc_results : dict {method_name: mc_results}
    proposed_name : str or None
    metrics : list of str or None (defaults to key metrics)

    Returns
    -------
    full_comparison : dict
    """
    if metrics is None:
        metrics = ["goal_reached", "collision_count", "path_efficiency",
                   "min_obs_distance", "convergence_steps"]

    full = {}
    for metric in metrics:
        comparison = compare_mc_results(all_mc_results, metric, proposed_name)
        full[metric] = comparison
    return full


# ==============================================================================
# Helpers
# ==============================================================================

def _update_dynamic(obstacles, dt):
    updated = []
    for obs in obstacles:
        o = dict(obs)
        if o.get("dynamic", False):
            vel = np.asarray(o.get("velocity", np.zeros(3)), dtype=float)
            o["pos"] = np.asarray(o["pos"], dtype=float) + vel * dt
        updated.append(o)
    return updated


def _path_length(traj):
    length = 0.0
    for i in range(1, len(traj)):
        length += np.linalg.norm(traj[i, :3] - traj[i-1, :3])
    return length


# ==============================================================================
# Visualization
# ==============================================================================

def plot_mc_comparison(all_mc_results, metrics=None, methods_dict=None,
                       figsize=None, colors=None, save_path=None):
    """
    Bar chart with error bars comparing methods across metrics.

    Parameters
    ----------
    all_mc_results : dict {method_name: mc_results}
    metrics : list of str — metrics to plot (default: key metrics)
    methods_dict : dict — {method_name: display_name} for labeling
    figsize : tuple
    colors : list — per-method bar colors (last one highlighted for proposed)
    save_path : str or None — if provided, save figure to path
    """
    import matplotlib.pyplot as plt

    if metrics is None:
        metrics = ["goal_reached", "collision_count", "path_efficiency",
                   "min_obs_distance", "convergence_steps"]

    metric_labels = {
        "goal_reached": "Success Rate",
        "collision_count": "Avg Collisions",
        "path_efficiency": "Path Efficiency",
        "min_obs_distance": "Min Obstacle Dist [m]",
        "convergence_steps": "Convergence Steps",
        "control_energy": "Control Energy",
        "avg_conflict": "Avg Conflict",
    }

    method_names = list(all_mc_results.keys())
    n_methods = len(method_names)
    n_metrics = len(metrics)

    if figsize is None:
        figsize = (4 * n_metrics, 4)

    if colors is None:
        colors = ['#999999'] * (n_methods - 1) + ['#2196F3']

    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
    if n_metrics == 1:
        axes = [axes]
    fig.suptitle("Monte Carlo Comparison", fontweight="bold", fontsize=13)

    for ax, metric in zip(axes, metrics):
        means = []
        stds = []
        for m in method_names:
            s = all_mc_results.get(m, {}).get(metric, {})
            means.append(s.get("mean", 0))
            stds.append(s.get("std", 0))

        x = np.arange(n_methods)
        bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors,
                      edgecolor='black', linewidth=0.5)
        # Highlight proposed method (last bar)
        if len(bars) > 0:
            bars[-1].set_edgecolor('#1565C0')
            bars[-1].set_linewidth(2.5)

        ax.set_xticks(x)
        labels = [methods_dict.get(m, m) if methods_dict else m
                  for m in method_names]
        ax.set_xticklabels(labels, rotation=20, ha='right', fontsize=8)
        ax.set_title(metric_labels.get(metric, metric), fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Figure saved to: {save_path}")
    plt.show()


def plot_mc_violin(all_mc_results, metrics=None, methods_dict=None,
                   figsize=None, save_path=None):
    """
    Violin plots showing distribution of trial-level values across methods.

    Requires raw trial values stored in mc_results['_raw_values'].
    """
    import matplotlib.pyplot as plt

    if metrics is None:
        metrics = ["path_efficiency", "min_obs_distance", "convergence_steps"]

    metric_labels = {
        "path_efficiency": "Path Efficiency",
        "min_obs_distance": "Min Obstacle Dist [m]",
        "convergence_steps": "Convergence Steps",
    }

    method_names = list(all_mc_results.keys())
    n_methods = len(method_names)
    n_metrics = len(metrics)

    if figsize is None:
        figsize = (4 * n_metrics, 4)

    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
    if n_metrics == 1:
        axes = [axes]
    fig.suptitle("Monte Carlo Trial Distributions", fontweight="bold", fontsize=13)

    for ax, metric in zip(axes, metrics):
        data = []
        positions = []
        for i, m in enumerate(method_names):
            raw = _extract_raw_values(all_mc_results.get(m, {}), metric)
            if len(raw) > 0:
                data.append(raw)
                positions.append(i + 1)

        if data:
            vp = ax.violinplot(data, positions=positions, showmeans=True,
                               showmedians=True)
            for pc in vp['bodies']:
                pc.set_alpha(0.6)
            vp['cmeans'].set_color('black')
            vp['cmedians'].set_color('red')

        labels = [methods_dict.get(m, m) if methods_dict else m
                  for m in method_names]
        ax.set_xticks(range(1, n_methods + 1))
        ax.set_xticklabels(labels, rotation=20, ha='right', fontsize=8)
        ax.set_title(metric_labels.get(metric, metric), fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
