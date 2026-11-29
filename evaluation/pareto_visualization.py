"""
Pareto Frontier and Radar Chart Visualization
==============================================

Generates research-grade visualizations for multi-dimensional
controller comparison:

    1. Pareto Frontier: Safety vs Efficiency tradeoff
    2. Radar Chart: Multi-dimensional method profiles
    3. Safety-Performance Tradeoff Scatter
    4. Category Bar Chart: Per-category comparison
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from typing import Dict, List, Optional

from evaluation.scoring import (
    MetricCategory, MethodProfile, ResearchScoringFramework,
    METRIC_REGISTRY,
)


def plot_pareto_frontier(profiles: List[MethodProfile],
                         x_category: MetricCategory = MetricCategory.SAFETY,
                         y_category: MetricCategory = MetricCategory.EFFICIENCY,
                         highlight_name: Optional[str] = None,
                         figsize=(10, 7),
                         save_path: Optional[str] = None):
    """
    Plot the Pareto frontier for two metric categories.

    Parameters
    ----------
    profiles : list of MethodProfile
    x_category, y_category : MetricCategory
    highlight_name : str or None — Method to visually emphasize.
    figsize : tuple
    save_path : str or None
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Compute Pareto optimality if not already done
    framework = ResearchScoringFramework()
    framework.compute_pareto_front(profiles, x_category, y_category)

    # Plot points
    for p in profiles:
        x_cs = p.category_scores.get(x_category)
        y_cs = p.category_scores.get(y_category)
        if x_cs is None or y_cs is None:
            continue

        x, y = x_cs.composite, y_cs.composite

        # Visual encoding
        is_ours = "(Ours)" in p.name
        is_highlight = highlight_name and highlight_name in p.name

        if is_ours or is_highlight:
            color = '#2196F3'
            marker = 'D'
            size = 250
            edge_width = 3
        elif p.is_pareto_optimal:
            color = '#4CAF50'
            marker = 's'
            size = 150
            edge_width = 2
        elif p.safety_violated:
            color = '#F44336'
            marker = 'X'
            size = 120
            edge_width = 1.5
        else:
            color = '#9E9E9E'
            marker = 'o'
            size = 100
            edge_width = 1

        ax.scatter(x, y, c=color, marker=marker, s=size,
                  edgecolors='black', linewidth=edge_width, zorder=5,
                  alpha=0.9)

        # Label
        offset = 12 if is_ours else 8
        ax.annotate(
            p.name.replace(" (Ours)", "\n(Ours)"),
            (x, y), textcoords="offset points",
            xytext=(offset, offset), fontsize=10 if is_ours else 8,
            fontweight='bold' if is_ours else 'normal',
            color='#1565C0' if is_ours else '#333333',
        )

    # Draw Pareto frontier
    pareto_pts = sorted(
        [(p.category_scores[x_category].composite,
          p.category_scores[y_category].composite)
         for p in profiles if p.is_pareto_optimal],
        key=lambda pt: pt[0]
    )
    if len(pareto_pts) >= 2:
        px, py = zip(*pareto_pts)
        ax.plot(px, py, '--', color='#2E7D32', alpha=0.4, linewidth=2,
                label='Pareto Frontier')

    # Annotations
    ax.axhline(y=0.5, color='gray', linestyle=':', alpha=0.2)
    ax.axvline(x=0.5, color='gray', linestyle=':', alpha=0.2)

    # Region labels
    ax.text(0.15, 0.93, f'{y_category.value}-\nPrioritizing',
            ha='center', fontsize=9, color='gray', alpha=0.6,
            transform=ax.transAxes)
    ax.text(0.85, 0.07, f'{x_category.value}-\nPrioritizing',
            ha='center', fontsize=9, color='gray', alpha=0.6,
            transform=ax.transAxes)
    ax.text(0.85, 0.93, 'IDEAL\n(unreachable)',
            ha='center', fontsize=9, color='green', alpha=0.4,
            transform=ax.transAxes)

    # Safety-violated zone
    ax.axvspan(0, 0.3, alpha=0.05, color='red')
    ax.text(0.15, 0.5, 'SAFETY\nVIOLATED', ha='center', fontsize=8,
            color='red', alpha=0.4, transform=ax.transAxes)

    ax.set_xlabel(f"{x_category.value} Score (higher = better)", fontsize=12)
    ax.set_ylabel(f"{y_category.value} Score (higher = better)", fontsize=12)
    ax.set_title(f"Pareto Frontier: {x_category.value} vs {y_category.value}",
                 fontweight='bold', fontsize=13)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_radar_chart(profiles: List[MethodProfile],
                     highlight_name: Optional[str] = None,
                     figsize=(8, 8),
                     save_path: Optional[str] = None):
    """
    Radar/spider chart showing multi-dimensional method profiles.

    Each axis represents a metric category. Higher values = better performance
    in that category (normalized relative to baseline).
    """
    categories = list(MetricCategory)
    n_cats = len(categories)
    angles = np.linspace(0, 2 * np.pi, n_cats, endpoint=False).tolist()
    angles += angles[:1]  # Close the polygon

    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(polar=True))

    colors = ['#2196F3', '#4CAF50', '#FF9800', '#F44336',
              '#9C27B0', '#00BCD4', '#795548', '#607D8B']
    line_styles = ['-', '--', '-.', ':', '-', '--', '-.', ':']

    for i, p in enumerate(profiles):
        scores = []
        for cat in categories:
            cs = p.category_scores.get(cat)
            scores.append(cs.composite if cs else 0.5)
        scores += scores[:1]  # Close

        is_ours = "(Ours)" in p.name
        is_highlight = highlight_name and highlight_name in p.name

        color = colors[i % len(colors)]
        lw = 2.5 if (is_ours or is_highlight) else 1.2
        alpha = 0.9 if (is_ours or is_highlight) else 0.5
        ls = '-' if (is_ours or is_highlight) else line_styles[i % len(line_styles)]

        ax.fill(angles, scores, alpha=0.08, color=color)
        ax.plot(angles, scores, 'o-', linewidth=lw, color=color,
                linestyle=ls, label=p.name, alpha=alpha, markersize=5)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([cat.value for cat in categories], fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=8)
    ax.set_title("Multi-Dimensional Controller Profiles\n"
                 "(higher = better, normalized to baseline)",
                 fontweight='bold', fontsize=12, pad=25)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_category_bars(profiles: List[MethodProfile],
                       figsize=(12, 6),
                       save_path: Optional[str] = None):
    """Grouped bar chart comparing category scores across methods."""
    categories = list(MetricCategory)
    method_names = [p.name for p in profiles]

    fig, ax = plt.subplots(figsize=figsize)

    x = np.arange(len(categories))
    width = 0.8 / len(profiles)

    colors = ['#2196F3', '#9E9E9E', '#9E9E9E', '#9E9E9E',
              '#9E9E9E', '#9E9E9E', '#9E9E9E', '#9E9E9E']

    for i, p in enumerate(profiles):
        scores = []
        for cat in categories:
            cs = p.category_scores.get(cat)
            scores.append(cs.composite if cs else 0.5)

        is_ours = "(Ours)" in p.name
        color = '#2196F3' if is_ours else colors[i % len(colors)]
        edge_color = '#1565C0' if is_ours else '#666666'
        edge_width = 2 if is_ours else 0.5
        alpha = 1.0 if is_ours else 0.7

        bars = ax.bar(x + i * width, scores, width, label=p.name,
                     color=color, edgecolor=edge_color,
                     linewidth=edge_width, alpha=alpha)

    # Baseline reference line
    ax.axhline(y=0.5, color='black', linestyle='--', linewidth=1,
               alpha=0.3, label='Baseline (0.5)')

    ax.set_xticks(x + width * (len(profiles) - 1) / 2)
    ax.set_xticklabels([cat.value for cat in categories], fontsize=11)
    ax.set_ylabel("Normalized Score (relative to baseline)", fontsize=11)
    ax.set_title("Category-Level Comparison Across Methods",
                 fontweight='bold', fontsize=13)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.2, axis='y')
    ax.set_ylim(0, 1)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_tradeoff_scatter(profiles: List[MethodProfile],
                          all_metrics: Dict[str, Dict[str, float]],
                          figsize=(10, 6),
                          save_path: Optional[str] = None):
    """
    Scatter plot: Path Efficiency vs Collision Risk.

    Shows the REAL safety-performance tradeoff in physical units,
    not normalized scores.
    """
    from evaluation.scoring import analyze_tradeoffs

    analyses = analyze_tradeoffs(profiles, all_metrics)

    fig, ax = plt.subplots(figsize=figsize)

    for a in analyses:
        is_ours = "(Ours)" in a.method_name

        # Color by safety profile
        if a.collision_rate > 0:
            color = '#F44336'  # Red: has collisions
        elif a.barrier_violation > 0:
            color = '#FF9800'  # Orange: CBF violation
        elif a.tradeoff_ratio > 1.1:
            color = '#2196F3'  # Blue: safety-prioritizing
        elif a.tradeoff_ratio < 0.9:
            color = '#4CAF50'  # Green: efficiency-prioritizing
        else:
            color = '#9E9E9E'  # Gray: balanced

        marker = 'D' if is_ours else 'o'
        size = 250 if is_ours else 120
        edge_width = 3 if is_ours else 1

        ax.scatter(a.efficiency_score, a.safety_score,
                  c=color, marker=marker, s=size,
                  edgecolors='black', linewidth=edge_width,
                  zorder=5, alpha=0.9)

        ax.annotate(
            a.method_name.replace(" (Ours)", "\n(Ours)"),
            (a.efficiency_score, a.safety_score),
            textcoords="offset points", xytext=(10, 10),
            fontsize=10 if is_ours else 8,
            fontweight='bold' if is_ours else 'normal',
        )

    # Ideal corner
    ax.annotate('IDEAL\n(Safe + Efficient)',
                xy=(0.95, 0.95), fontsize=9, color='green',
                ha='center', va='center', alpha=0.4)

    ax.set_xlabel("Efficiency Score (higher = more efficient)", fontsize=11)
    ax.set_ylabel("Safety Score (higher = safer)", fontsize=11)
    ax.set_title("Safety-Performance Tradeoff Landscape", fontweight='bold', fontsize=13)
    ax.grid(True, alpha=0.2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#F44336', alpha=0.5, label='Has Collisions'),
        Patch(facecolor='#FF9800', alpha=0.5, label='CBF Violations'),
        Patch(facecolor='#2196F3', alpha=0.5, label='Safety-Prioritizing'),
        Patch(facecolor='#4CAF50', alpha=0.5, label='Efficiency-Prioritizing'),
        Patch(facecolor='#9E9E9E', alpha=0.5, label='Balanced'),
    ]
    ax.legend(handles=legend_elements, fontsize=8, loc='lower right')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
