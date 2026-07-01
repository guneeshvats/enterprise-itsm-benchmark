"""
visualizations.py — Generate comparison charts and visualizations for research paper.

Produces:
  - Model comparison bar charts (per task, per metric)
  - Radar/spider chart comparing models across all dimensions
  - Confusion matrix heatmaps
  - Priority error severity distribution
  - SLA breach risk comparison
  - Difficulty breakdown comparison
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from benchmark_utils import logger, ensure_dir


# Style settings
COLORS = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800", "#00BCD4"]
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def plot_model_comparison_bars(
    report_json_path: str,
    output_dir: str,
    primary_metrics: Dict[str, str] = None,
):
    """
    Generate bar chart comparing models across tasks using primary metrics.
    """
    ensure_dir(output_dir)
    with open(report_json_path) as f:
        report = json.load(f)

    scores = report.get("scores", {})
    if not scores:
        logger.warning("No scores found in report")
        return

    if primary_metrics is None:
        primary_metrics = {
            "categorization": "weighted_f1",
            "priority_assignment": "weighted_f1",
            "assignment_group_routing": "weighted_f1",
            "response_generation": "rouge_l_f1",
        }

    models = list(scores.keys())
    tasks = list(primary_metrics.keys())
    task_labels = ["Categorization", "Priority", "Routing", "Response Gen"]

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(tasks))
    width = 0.8 / len(models)

    for i, model in enumerate(models):
        vals = []
        for task in tasks:
            task_scores = scores.get(model, {}).get(task, {})
            metric_name = primary_metrics.get(task, "accuracy")
            vals.append(task_scores.get(metric_name, 0))
        bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width,
                      label=model, color=COLORS[i % len(COLORS)], edgecolor="white", linewidth=0.5)
        # Value labels
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xlabel("Triage Task")
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison Across Triage Tasks", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(task_labels)
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper right")
    plt.tight_layout()
    path = Path(output_dir) / "model_comparison_bars.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved → {path}")


def plot_radar_comparison(report_json_path: str, output_dir: str):
    """Spider/radar chart comparing models across all metric dimensions."""
    ensure_dir(output_dir)
    with open(report_json_path) as f:
        report = json.load(f)

    scores = report.get("scores", {})
    models = list(scores.keys())
    if not models:
        return

    # Collect metrics across tasks
    dimensions = ["Cat Accuracy", "Cat F1", "Priority Accuracy", "Priority Kappa",
                   "Routing Accuracy", "Routing F1", "Parse Rate"]
    dim_paths = [
        ("categorization", "accuracy"),
        ("categorization", "weighted_f1"),
        ("priority_assignment", "accuracy"),
        ("priority_assignment", "cohens_kappa"),
        ("assignment_group_routing", "accuracy"),
        ("assignment_group_routing", "weighted_f1"),
        ("categorization", "parse_rate"),
    ]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    angles = np.linspace(0, 2 * np.pi, len(dimensions), endpoint=False).tolist()
    angles += angles[:1]

    for i, model in enumerate(models):
        values = []
        for task, metric in dim_paths:
            val = scores.get(model, {}).get(task, {}).get(metric, 0)
            values.append(val)
        values += values[:1]
        ax.plot(angles, values, "o-", linewidth=2, label=model, color=COLORS[i % len(COLORS)])
        ax.fill(angles, values, alpha=0.1, color=COLORS[i % len(COLORS)])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dimensions, size=9)
    ax.set_ylim(0, 1.05)
    ax.set_title("Multi-Dimensional Model Comparison", fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    path = Path(output_dir) / "radar_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved → {path}")


def plot_confusion_matrices(report_json_path: str, output_dir: str):
    """Plot confusion matrix heatmaps for each model × task."""
    ensure_dir(output_dir)
    with open(report_json_path) as f:
        report = json.load(f)

    scores = report.get("scores", {})
    for model, tasks in scores.items():
        for task_name, task_scores in tasks.items():
            cm_data = task_scores.get("confusion_matrix")
            if not cm_data or not cm_data.get("matrix"):
                continue
            labels = cm_data["labels"]
            matrix = np.array(cm_data["matrix"])
            if matrix.size == 0:
                continue

            fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.8), max(5, len(labels) * 0.7)))
            sns.heatmap(matrix, annot=True, fmt="d", xticklabels=labels, yticklabels=labels,
                        cmap="Blues", ax=ax, cbar_kws={"shrink": 0.8})
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(f"{model} — {task_name}\nConfusion Matrix", fontsize=12, fontweight="bold")
            plt.xticks(rotation=45, ha="right", fontsize=8)
            plt.yticks(rotation=0, fontsize=8)
            plt.tight_layout()
            path = Path(output_dir) / f"cm_{model}_{task_name}.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            logger.info(f"Saved → {path}")


def plot_sla_breach_risk(report_json_path: str, output_dir: str):
    """Compare SLA breach risk (under/over-prioritization) across models."""
    ensure_dir(output_dir)
    with open(report_json_path) as f:
        report = json.load(f)

    scores = report.get("scores", {})
    models = []
    under = []
    over = []
    correct = []

    for model, tasks in scores.items():
        pri = tasks.get("priority_assignment", {})
        sla = pri.get("sla_breach_risk", {})
        if sla:
            models.append(model)
            under.append(sla.get("under_prioritized_rate", 0))
            over.append(sla.get("over_prioritized_rate", 0))
            correct.append(sla.get("correct_rate", 0))

    if not models:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(models))
    w = 0.25
    ax.bar(x - w, correct, w, label="Correct Priority", color="#4CAF50")
    ax.bar(x, over, w, label="Over-prioritized (waste)", color="#FF9800")
    ax.bar(x + w, under, w, label="Under-prioritized (SLA risk)", color="#F44336")

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Rate")
    ax.set_title("SLA Breach Risk Analysis — Priority Misclassification Impact", fontsize=13, fontweight="bold")
    ax.legend()
    ax.set_ylim(0, 1.1)
    plt.tight_layout()
    path = Path(output_dir) / "sla_breach_risk.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved → {path}")


def plot_error_severity(report_json_path: str, output_dir: str):
    """Plot priority error severity distribution per model."""
    ensure_dir(output_dir)
    with open(report_json_path) as f:
        report = json.load(f)

    scores = report.get("scores", {})
    rows = []
    for model, tasks in scores.items():
        dist = tasks.get("priority_assignment", {}).get("error_severity_distribution", {})
        if dist:
            for severity, count in dist.items():
                rows.append({"model": model, "severity": severity, "count": count})

    if not rows:
        return

    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 5))
    severity_order = ["exact", "off_by_1", "off_by_2", "off_by_3_plus"]
    severity_labels = ["Exact Match", "Off by 1", "Off by 2", "Off by 3+"]
    colors_sev = ["#4CAF50", "#FFC107", "#FF9800", "#F44336"]

    models = df["model"].unique()
    x = np.arange(len(models))
    width = 0.8 / len(severity_order)

    for i, (sev, label, col) in enumerate(zip(severity_order, severity_labels, colors_sev)):
        vals = []
        for model in models:
            subset = df[(df["model"] == model) & (df["severity"] == sev)]
            vals.append(subset["count"].sum() if len(subset) > 0 else 0)
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=label, color=col)

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Number of Incidents")
    ax.set_title("Priority Assignment — Error Severity Distribution", fontsize=13, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    path = Path(output_dir) / "error_severity_distribution.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved → {path}")


def plot_difficulty_breakdown(report_json_path: str, output_dir: str):
    """Compare model accuracy across Easy/Medium/Hard difficulty tiers."""
    ensure_dir(output_dir)
    with open(report_json_path) as f:
        report = json.load(f)

    breakdowns = report.get("difficulty_breakdowns", {})
    if not breakdowns:
        return

    for task_name in ["categorization", "priority_assignment", "assignment_group_routing"]:
        rows = []
        for model, tasks in breakdowns.items():
            task_bd = tasks.get(task_name, {})
            for diff, diff_scores in task_bd.items():
                rows.append({
                    "model": model,
                    "difficulty": diff,
                    "accuracy": diff_scores.get("accuracy", 0),
                })
        if not rows:
            continue

        df = pd.DataFrame(rows)
        fig, ax = plt.subplots(figsize=(10, 5))
        diff_order = ["easy", "medium", "hard"]
        models = df["model"].unique()
        x = np.arange(len(diff_order))
        width = 0.8 / len(models)

        for i, model in enumerate(models):
            vals = []
            for d in diff_order:
                subset = df[(df["model"] == model) & (df["difficulty"] == d)]
                vals.append(subset["accuracy"].values[0] if len(subset) > 0 else 0)
            ax.bar(x + i * width - 0.4 + width / 2, vals, width,
                   label=model, color=COLORS[i % len(COLORS)])

        ax.set_xticks(x)
        ax.set_xticklabels(["Easy", "Medium", "Hard"])
        ax.set_ylabel("Accuracy")
        ax.set_title(f"{task_name.replace('_', ' ').title()} — Performance by Difficulty",
                     fontsize=13, fontweight="bold")
        ax.legend()
        ax.set_ylim(0, 1.1)
        plt.tight_layout()
        path = Path(output_dir) / f"difficulty_{task_name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved → {path}")


def generate_all_visualizations(report_json_path: str, output_dir: str):
    """Generate all comparison visualizations."""
    logger.info("Generating comparison visualizations...")
    plot_model_comparison_bars(report_json_path, output_dir)
    plot_radar_comparison(report_json_path, output_dir)
    plot_confusion_matrices(report_json_path, output_dir)
    plot_sla_breach_risk(report_json_path, output_dir)
    plot_error_severity(report_json_path, output_dir)
    plot_difficulty_breakdown(report_json_path, output_dir)
    logger.info(f"All visualizations saved to {output_dir}")