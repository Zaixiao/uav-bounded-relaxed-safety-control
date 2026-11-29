"""
Statistical Analysis for Comparative Evaluation
=================================================

Multi-trial statistical analysis with mean, std, confidence intervals,
and significance testing for comprehensive controller comparison.
"""

import numpy as np
from scipy import stats as scipy_stats


def compute_statistics(metric_values, confidence=0.95):
    """
    Compute mean, std, and confidence interval from multiple trials.

    Parameters
    ----------
    metric_values : list of float
        Metric values from each trial.

    confidence : float
        Confidence level (default 0.95 for 95% CI).

    Returns
    -------
    dict with keys: mean, std, ci_lower, ci_upper, n_trials, sem
    """
    values = np.array(metric_values)
    n = len(values)
    if n < 2:
        return {
            "mean": float(np.mean(values)) if n > 0 else 0.0,
            "std": 0.0,
            "ci_lower": float(np.mean(values)) if n > 0 else 0.0,
            "ci_upper": float(np.mean(values)) if n > 0 else 0.0,
            "n_trials": n,
            "sem": 0.0,
        }

    mean = np.mean(values)
    std = np.std(values, ddof=1)
    sem = std / np.sqrt(n)

    # t-based confidence interval
    t_crit = scipy_stats.t.ppf((1 + confidence) / 2, df=n - 1)
    ci_lower = mean - t_crit * sem
    ci_upper = mean + t_crit * sem

    return {
        "mean": float(mean),
        "std": float(std),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "n_trials": n,
        "sem": float(sem),
    }


def t_test(method_a_values, method_b_values, alternative="two-sided"):
    """
    Independent two-sample t-test comparing two methods.

    Parameters
    ----------
    method_a_values : list of float — Proposed method.
    method_b_values : list of float — Baseline method.
    alternative : str — 'two-sided', 'less', or 'greater'.

    Returns
    -------
    dict with keys: t_statistic, p_value, significant (bool at α=0.05).
    """
    a = np.array(method_a_values)
    b = np.array(method_b_values)

    if len(a) < 2 or len(b) < 2:
        return {"t_statistic": 0.0, "p_value": 1.0, "significant": False}

    t_stat, p_val = scipy_stats.ttest_ind(a, b, alternative=alternative)

    return {
        "t_statistic": float(t_stat),
        "p_value": float(p_val),
        "significant": p_val < 0.05,
    }


def compare_all_methods(all_results, metric_name, proposed_name="AdaptiveQP (Ours)"):
    """
    Compare all methods on a single metric.

    Parameters
    ----------
    all_results : dict
        {method_name: [list of metric values per trial]}.

    metric_name : str
        Metric to compare.

    proposed_name : str
        Name of the proposed method (for significance testing).

    Returns
    -------
    dict with method_stats and pairwise_tests.
    """
    method_stats = {}
    for method, values in all_results.items():
        method_stats[method] = compute_statistics(values)

    # Pairwise t-tests: proposed vs each baseline
    pairwise_tests = {}
    proposed_values = all_results.get(proposed_name, [])
    for method, values in all_results.items():
        if method == proposed_name:
            continue
        pairwise_tests[f"{proposed_name} vs {method}"] = t_test(
            proposed_values, values
        )

    return {
        "metric": metric_name,
        "method_stats": method_stats,
        "pairwise_tests": pairwise_tests,
    }


def format_results_table(comparison_results, metric_names, method_names):
    """
    Format comparison results as a LaTeX-style table string.

    Parameters
    ----------
    comparison_results : list of dict
        Output from compare_all_methods for each metric.

    metric_names : list of str
        Display names for metrics.

    method_names : list of str
        Display names for methods (in order).

    Returns
    -------
    str — Formatted table.
    """
    lines = []
    header = f"{'Metric':<30}"
    for m in method_names:
        header += f" {m:>18}"
    lines.append(header)
    lines.append("-" * len(header))

    for i, (metric_display, result) in enumerate(zip(metric_names, comparison_results)):
        stats = result["method_stats"]
        best_method = None
        best_mean = float("inf")

        for m_name in method_names:
            if m_name in stats:
                mean_val = stats[m_name]["mean"]
                if mean_val < best_mean:  # For "lower is better" metrics
                    best_mean = mean_val
                    best_method = m_name

        row = f"{metric_display:<30}"
        for m_name in method_names:
            if m_name in stats:
                s = stats[m_name]
                marker = " *" if m_name == best_method else "  "
                row += f" {s['mean']:>7.3f}±{s['std']:>5.3f}{marker}"
            else:
                row += f" {'N/A':>16}"
        lines.append(row)

    return "\n".join(lines)
