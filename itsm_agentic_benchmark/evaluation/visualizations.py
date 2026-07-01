#!/usr/bin/env python3
"""
visualizations.py — Publication-Ready Benchmark Visualizations
================================================================
Generates comparison charts from multiple model evaluation JSONs.
All plots: proper labels, 2-decimal annotations, clean styling.

Usage:
    python evaluation/visualizations.py eval1.json eval2.json [--output-dir plots/]
"""

import json
import os
import sys
import argparse
import numpy as np
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ============================================================================
# STYLE CONFIG
# ============================================================================

COLORS = ["#2563EB", "#DC2626", "#059669", "#D97706", "#7C3AED", "#DB2777"]
FONT_SIZE = 11
TITLE_SIZE = 14
ANNOTATION_SIZE = 9
FIG_DPI = 200
BAR_WIDTH = 0.22

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FONT_SIZE,
    "axes.titlesize": TITLE_SIZE,
    "axes.labelsize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE - 1,
    "ytick.labelsize": FONT_SIZE - 1,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})


# ============================================================================
# DATA LOADING
# ============================================================================

def load_eval_files(paths: List[str]) -> List[Dict]:
    """Load evaluation JSONs and extract model name + metrics."""
    evals = []
    for path in paths:
        with open(path) as f:
            data = json.load(f)
        model = data.get("model", os.path.basename(path).split("_")[1])
        metrics = data.get("metrics", data)
        evals.append({"model": model, "path": path, "metrics": metrics})
    return evals


def _annotate_bars(ax, bars, fmt=".2f"):
    """Add value labels on top of bars."""
    for bar in bars:
        h = bar.get_height()
        if h > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                    f"{h:{fmt}}", ha="center", va="bottom",
                    fontsize=ANNOTATION_SIZE, fontweight="bold")


# ============================================================================
# PLOT 1: Task Correctness Comparison (Grouped Bar)
# ============================================================================

def plot_task_correctness(evals: List[Dict], output_dir: str):
    """Bar chart comparing accuracy across models for each task."""
    metrics_keys = [
        ("category", "Category"),
        ("subcategory", "Subcategory"),
        ("priority", "Priority"),
        ("assignment_group", "Routing"),
    ]

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(metrics_keys))
    n_models = len(evals)

    for i, ev in enumerate(evals):
        tc = ev["metrics"].get("task_correctness", {})
        vals = []
        for key, _ in metrics_keys:
            v = tc.get(key, {}).get("accuracy", 0)
            vals.append(v)
        offset = (i - n_models / 2 + 0.5) * BAR_WIDTH
        bars = ax.bar(x + offset, vals, BAR_WIDTH, label=ev["model"],
                      color=COLORS[i % len(COLORS)], edgecolor="white", linewidth=0.5)
        _annotate_bars(ax, bars)

    ax.set_xlabel("Task")
    ax.set_ylabel("Accuracy")
    ax.set_title("Task Correctness — Accuracy by Task Type")
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics_keys])
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    path = os.path.join(output_dir, "01_task_correctness_comparison.png")
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {path}")


# ============================================================================
# PLOT 2: Priority Analysis (Accuracy + Off-by-One + Critical Error)
# ============================================================================

def plot_priority_analysis(evals: List[Dict], output_dir: str):
    """Grouped bar chart for priority-specific metrics."""
    metric_keys = [
        ("accuracy", "Exact Match"),
        ("off_by_one_accuracy", "Off-by-One"),
        ("critical_error_rate", "Critical Errors"),
    ]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(metric_keys))
    n_models = len(evals)

    for i, ev in enumerate(evals):
        pri = ev["metrics"].get("task_correctness", {}).get("priority", {})
        vals = [pri.get(k, 0) for k, _ in metric_keys]
        offset = (i - n_models / 2 + 0.5) * BAR_WIDTH
        bars = ax.bar(x + offset, vals, BAR_WIDTH, label=ev["model"],
                      color=COLORS[i % len(COLORS)], edgecolor="white", linewidth=0.5)
        _annotate_bars(ax, bars)

    ax.set_xlabel("Metric")
    ax.set_ylabel("Rate")
    ax.set_title("Priority Classification — Detailed Analysis")
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_keys])
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    path = os.path.join(output_dir, "02_priority_analysis.png")
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {path}")


# ============================================================================
# PLOT 3: Composite Score Radar Chart
# ============================================================================

def plot_radar_chart(evals: List[Dict], output_dir: str):
    """Radar chart comparing 7-dimension scores across models."""
    dimensions = [
        "task_correctness", "agent_efficiency", "workflow_correctness",
        "economic_impact", "information_utilization", "reasoning_quality",
    ]
    dim_labels = [
        "Task\nCorrectness", "Agent\nEfficiency", "Workflow\nCorrectness",
        "Economic\nImpact", "Info\nUtilization", "Reasoning\nQuality",
    ]

    n_dims = len(dimensions)
    angles = np.linspace(0, 2 * np.pi, n_dims, endpoint=False).tolist()
    angles += angles[:1]  # Close the polygon

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for i, ev in enumerate(evals):
        ds = ev["metrics"].get("summary", {}).get("dimension_scores", {})
        values = [ds.get(d, 0) for d in dimensions]
        values += values[:1]
        ax.plot(angles, values, "o-", linewidth=2, label=ev["model"],
                color=COLORS[i % len(COLORS)], markersize=6)
        ax.fill(angles, values, alpha=0.1, color=COLORS[i % len(COLORS)])

        # Annotate each point
        for j, (angle, val) in enumerate(zip(angles[:-1], values[:-1])):
            ax.annotate(f"{val:.2f}", xy=(angle, val),
                        fontsize=ANNOTATION_SIZE, fontweight="bold",
                        ha="center", va="bottom",
                        color=COLORS[i % len(COLORS)])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dim_labels, fontsize=FONT_SIZE - 1)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.20", "0.40", "0.60", "0.80", "1.00"],
                        fontsize=FONT_SIZE - 2)
    ax.set_title("Composite Agentic Score — 7-Dimension Comparison",
                 pad=20, fontsize=TITLE_SIZE)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), framealpha=0.9)

    path = os.path.join(output_dir, "03_radar_composite_score.png")
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {path}")


# ============================================================================
# PLOT 4: Economic Impact Comparison
# ============================================================================

def plot_economic_impact(evals: List[Dict], output_dir: str):
    """Bar chart comparing economic metrics across models."""
    metric_keys = [
        ("net_business_value", "Net Business\nValue ($)"),
        ("sla_penalty_avoided", "SLA Penalty\nAvoided ($)"),
        ("labor_cost_saved", "Labor Cost\nSaved ($)"),
        ("llm_inference_cost", "LLM Cost ($)"),
    ]

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(metric_keys))
    n_models = len(evals)

    for i, ev in enumerate(evals):
        ei = ev["metrics"].get("economic_impact", {})
        vals = [ei.get(k, 0) for k, _ in metric_keys]
        offset = (i - n_models / 2 + 0.5) * BAR_WIDTH
        bars = ax.bar(x + offset, vals, BAR_WIDTH, label=ev["model"],
                      color=COLORS[i % len(COLORS)], edgecolor="white", linewidth=0.5)
        # Annotate with dollar values
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + max(abs(h) * 0.02, 1),
                    f"${h:,.2f}", ha="center", va="bottom",
                    fontsize=ANNOTATION_SIZE, fontweight="bold")

    ax.set_xlabel("Metric")
    ax.set_ylabel("Dollar Value ($)")
    ax.set_title("Economic Impact — Cost Analysis by Model")
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_keys])
    ax.legend(loc="upper right", framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    path = os.path.join(output_dir, "04_economic_impact.png")
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {path}")


# ============================================================================
# PLOT 5: Agent Efficiency Comparison
# ============================================================================

def plot_efficiency(evals: List[Dict], output_dir: str):
    """Side-by-side bars: tool calls, steps, duration, throughput."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    metrics = [
        ("avg_tool_calls", "Avg Tool Calls", ""),
        ("avg_steps", "Avg Steps", ""),
        ("avg_duration_seconds", "Avg Duration", "sec"),
        ("throughput_per_hour", "Throughput", "inc/hr"),
    ]

    for ax_idx, (key, title, unit) in enumerate(metrics):
        ax = axes[ax_idx]
        models = [ev["model"] for ev in evals]
        values = [ev["metrics"].get("agent_efficiency", {}).get(key, 0)
                  for ev in evals]
        bars = ax.bar(range(len(models)), values,
                      color=[COLORS[i % len(COLORS)] for i in range(len(models))],
                      edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, values):
            label = f"{val:.2f}" if unit != "sec" else f"{val:.1f}s"
            if unit == "inc/hr":
                label = f"{val:.1f}"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    label, ha="center", va="bottom",
                    fontsize=ANNOTATION_SIZE, fontweight="bold")
        ax.set_title(title, fontsize=FONT_SIZE)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=30, ha="right", fontsize=FONT_SIZE - 2)
        if unit:
            ax.set_ylabel(unit)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Agent Efficiency — Performance Comparison", fontsize=TITLE_SIZE, y=1.02)
    fig.tight_layout()
    path = os.path.join(output_dir, "05_agent_efficiency.png")
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {path}")


# ============================================================================
# PLOT 6: Workflow Completion Rates (Stacked/Grouped)
# ============================================================================

def plot_workflow_completion(evals: List[Dict], output_dir: str):
    """Bar chart: completion rate per workflow per model."""
    wf_keys = ["wf1", "wf2", "wf3", "wf4"]
    wf_labels = ["WF1: Triage", "WF2: Classify", "WF3: Resolution", "WF4: PIR"]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(wf_keys))
    n_models = len(evals)

    for i, ev in enumerate(evals):
        wc = ev["metrics"].get("workflow_correctness", {})
        rates = wc.get("workflow_completion_rates", {})
        vals = [rates.get(k, 0) for k in wf_keys]
        offset = (i - n_models / 2 + 0.5) * BAR_WIDTH
        bars = ax.bar(x + offset, vals, BAR_WIDTH, label=ev["model"],
                      color=COLORS[i % len(COLORS)], edgecolor="white", linewidth=0.5)
        _annotate_bars(ax, bars)

    ax.set_xlabel("Workflow")
    ax.set_ylabel("Completion Rate")
    ax.set_title("Workflow Completion Rate by Model")
    ax.set_xticks(x)
    ax.set_xticklabels(wf_labels)
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    path = os.path.join(output_dir, "06_workflow_completion.png")
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {path}")


# ============================================================================
# PLOT 7: Service & CI Accuracy + MI/Problem Linkage
# ============================================================================

def plot_service_ci_linkage(evals: List[Dict], output_dir: str):
    """Bar chart for service, CI, MI linkage, problem linkage accuracy."""
    metric_keys = [
        ("service_ci", "service_accuracy", "Service"),
        ("service_ci", "ci_accuracy", "CI"),
        ("mi_problem_linkage", "mi_accuracy", "MI Linkage"),
        ("mi_problem_linkage", "problem_accuracy", "Problem Linkage"),
    ]

    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(metric_keys))
    n_models = len(evals)

    for i, ev in enumerate(evals):
        tc = ev["metrics"].get("task_correctness", {})
        vals = [tc.get(group, {}).get(key, 0) for group, key, _ in metric_keys]
        offset = (i - n_models / 2 + 0.5) * BAR_WIDTH
        bars = ax.bar(x + offset, vals, BAR_WIDTH, label=ev["model"],
                      color=COLORS[i % len(COLORS)], edgecolor="white", linewidth=0.5)
        _annotate_bars(ax, bars)

    ax.set_xlabel("Metric")
    ax.set_ylabel("Accuracy")
    ax.set_title("Service, CI & Linkage Accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, _, label in metric_keys])
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    path = os.path.join(output_dir, "07_service_ci_linkage.png")
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {path}")


# ============================================================================
# PLOT 8: Composite Score Summary (Horizontal Bar)
# ============================================================================

def plot_composite_summary(evals: List[Dict], output_dir: str):
    """Horizontal bar showing composite score per model with breakdown."""
    fig, ax = plt.subplots(figsize=(10, max(3, len(evals) * 1.5)))

    models = [ev["model"] for ev in evals]
    composites = [ev["metrics"].get("summary", {}).get(
        "composite_agentic_score", 0) for ev in evals]

    y = np.arange(len(models))
    bars = ax.barh(y, composites, height=0.5,
                   color=[COLORS[i % len(COLORS)] for i in range(len(models))],
                   edgecolor="white", linewidth=0.5)

    for bar, val in zip(bars, composites):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", ha="left", va="center",
                fontsize=ANNOTATION_SIZE + 1, fontweight="bold")

    ax.set_xlabel("Composite Agentic Score (0–1)")
    ax.set_title("Overall Benchmark Ranking")
    ax.set_yticks(y)
    ax.set_yticklabels(models, fontsize=FONT_SIZE)
    ax.set_xlim(0, 1.1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.invert_yaxis()

    path = os.path.join(output_dir, "08_composite_ranking.png")
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {path}")


# ============================================================================
# PLOT 9: Error Analysis — Redundant & Invalid Calls
# ============================================================================

def plot_error_analysis(evals: List[Dict], output_dir: str):
    """Stacked bar: redundant + invalid call rates per model."""
    fig, ax = plt.subplots(figsize=(9, 6))

    models = [ev["model"] for ev in evals]
    redundant = [ev["metrics"].get("agent_efficiency", {}).get(
        "redundant_call_rate", 0) for ev in evals]
    invalid = [ev["metrics"].get("agent_efficiency", {}).get(
        "invalid_call_rate", 0) for ev in evals]
    max_hit = [ev["metrics"].get("agent_efficiency", {}).get(
        "max_steps_hit_rate", 0) for ev in evals]

    x = np.arange(len(models))
    w = 0.25

    b1 = ax.bar(x - w, redundant, w, label="Redundant Calls", color="#F59E0B", edgecolor="white")
    b2 = ax.bar(x, invalid, w, label="Invalid Calls", color="#EF4444", edgecolor="white")
    b3 = ax.bar(x + w, max_hit, w, label="Max Steps Hit", color="#8B5CF6", edgecolor="white")

    _annotate_bars(ax, b1, ".4f")
    _annotate_bars(ax, b2, ".4f")
    _annotate_bars(ax, b3, ".4f")

    ax.set_xlabel("Model")
    ax.set_ylabel("Rate")
    ax.set_title("Error Analysis — Agent Failure Modes")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    path = os.path.join(output_dir, "09_error_analysis.png")
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {path}")


# ============================================================================
# PLOT 10: Cost-Performance Tradeoff (Scatter)
# ============================================================================

def plot_cost_performance(evals: List[Dict], output_dir: str):
    """Scatter: composite score vs LLM cost. Best = top-left."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for i, ev in enumerate(evals):
        composite = ev["metrics"].get("summary", {}).get(
            "composite_agentic_score", 0)
        cost = ev["metrics"].get("economic_impact", {}).get(
            "llm_inference_cost", 0)
        ax.scatter(cost, composite, s=200, color=COLORS[i % len(COLORS)],
                   edgecolor="black", linewidth=1, zorder=5)
        ax.annotate(f'{ev["model"]}\n({composite:.2f}, ${cost:.2f})',
                    xy=(cost, composite), xytext=(10, 10),
                    textcoords="offset points", fontsize=ANNOTATION_SIZE,
                    fontweight="bold", color=COLORS[i % len(COLORS)])

    ax.set_xlabel("LLM Inference Cost ($)")
    ax.set_ylabel("Composite Agentic Score")
    ax.set_title("Cost–Performance Tradeoff (Best = Top-Left)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    path = os.path.join(output_dir, "10_cost_performance_tradeoff.png")
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {path}")


# ============================================================================
# GENERATE ALL PLOTS
# ============================================================================

def generate_all_plots(eval_paths: List[str], output_dir: str):
    """Generate all 10 visualization plots."""
    os.makedirs(output_dir, exist_ok=True)
    evals = load_eval_files(eval_paths)

    if not evals:
        print("No evaluation files found.")
        return

    print(f"\nGenerating plots for {len(evals)} model(s): "
          f"{', '.join(ev['model'] for ev in evals)}")
    print(f"Output: {output_dir}\n")

    plot_task_correctness(evals, output_dir)
    plot_priority_analysis(evals, output_dir)
    plot_radar_chart(evals, output_dir)
    plot_economic_impact(evals, output_dir)
    plot_efficiency(evals, output_dir)
    plot_workflow_completion(evals, output_dir)
    plot_service_ci_linkage(evals, output_dir)
    plot_composite_summary(evals, output_dir)
    plot_error_analysis(evals, output_dir)
    plot_cost_performance(evals, output_dir)

    print(f"\n✅ Generated 10 plots in {output_dir}")


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate benchmark comparison visualizations")
    parser.add_argument("eval_files", nargs="+",
                        help="Evaluation JSON files (one per model)")
    parser.add_argument("--output-dir", default=None,
                        help="Output directory for plots")
    args = parser.parse_args()

    out_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "outputs", "plots")

    generate_all_plots(args.eval_files, out_dir)