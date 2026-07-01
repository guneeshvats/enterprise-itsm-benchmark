"""
reporting.py — Generate benchmark reports: CSV, JSON, and HTML.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import numpy as np

from benchmark_utils import logger, save_json, ensure_dir


# ============================================================================
# Report data structure
# ============================================================================

class BenchmarkReport:
    """Collects all scores and generates output reports."""

    def __init__(
        self,
        project_name: str = "ITSM Triage Benchmark",
        config: Optional[Dict] = None,
    ):
        self.project_name = project_name
        self.config = config or {}
        self.timestamp = datetime.now().isoformat()
        self.model_task_scores: Dict[str, Dict[str, Dict]] = {}  # model → task → scores
        self.consistency_results: Dict[str, Dict[str, Dict]] = {}  # model → task → consistency
        self.composite_scores: Dict[str, float] = {}  # model → composite
        self.difficulty_breakdowns: Dict[str, Dict[str, Dict]] = {}  # model → task → difficulty

    def add_task_scores(self, model: str, task: str, scores: Dict):
        self.model_task_scores.setdefault(model, {})[task] = scores

    def add_consistency(self, model: str, task: str, consistency: Dict):
        self.consistency_results.setdefault(model, {})[task] = consistency

    def add_composite_score(self, model: str, score: float):
        self.composite_scores[model] = score

    def add_difficulty_breakdown(self, model: str, task: str, breakdown: Dict):
        self.difficulty_breakdowns.setdefault(model, {})[task] = breakdown

    # -----------------------------------------------------------------------
    # Summary table
    # -----------------------------------------------------------------------

    def build_summary_table(self) -> pd.DataFrame:
        """
        Create a summary table: rows = models, columns = task metrics.
        """
        rows = []
        for model, tasks in self.model_task_scores.items():
            row = {"model": model}
            for task_name, scores in tasks.items():
                prefix = task_name[:4]  # cat, prio, assi, resp
                for key, val in scores.items():
                    if isinstance(val, (int, float)):
                        row[f"{prefix}_{key}"] = round(val, 4)
            # Composite
            row["composite_score"] = round(self.composite_scores.get(model, 0), 4)

            # Consistency (average across tasks)
            if model in self.consistency_results:
                cons_rates = [
                    c.get("consistency_rate", 0)
                    for c in self.consistency_results[model].values()
                ]
                row["avg_consistency"] = round(np.mean(cons_rates), 4) if cons_rates else 0
            rows.append(row)

        return pd.DataFrame(rows)

    # -----------------------------------------------------------------------
    # Output generators
    # -----------------------------------------------------------------------

    def save_csv(self, output_dir: str):
        """Save summary table as CSV."""
        ensure_dir(output_dir)
        df = self.build_summary_table()
        path = Path(output_dir) / "benchmark_summary.csv"
        df.to_csv(path, index=False)
        logger.info(f"Saved CSV report → {path}")

    def save_json_report(self, output_dir: str):
        """Save full report as JSON."""
        ensure_dir(output_dir)
        report = {
            "project": self.project_name,
            "timestamp": self.timestamp,
            "scores": self.model_task_scores,
            "consistency": self.consistency_results,
            "composite_scores": self.composite_scores,
            "difficulty_breakdowns": self.difficulty_breakdowns,
        }
        path = Path(output_dir) / "benchmark_report.json"
        save_json(report, str(path))

    def save_html_report(self, output_dir: str):
        """Generate a standalone HTML report with tables and basic charts."""
        ensure_dir(output_dir)
        summary_df = self.build_summary_table()
        
        html_parts = [
            "<!DOCTYPE html>",
            "<html><head>",
            "<meta charset='utf-8'>",
            f"<title>{self.project_name} Report</title>",
            "<style>",
            "  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;",
            "         max-width: 1200px; margin: 0 auto; padding: 20px; background: #f5f5f5; }",
            "  h1 { color: #1a1a2e; border-bottom: 3px solid #16213e; padding-bottom: 10px; }",
            "  h2 { color: #16213e; margin-top: 30px; }",
            "  h3 { color: #0f3460; }",
            "  table { border-collapse: collapse; width: 100%; margin: 15px 0; background: white;",
            "          box-shadow: 0 1px 3px rgba(0,0,0,0.1); }",
            "  th { background: #16213e; color: white; padding: 10px 12px; text-align: left; }",
            "  td { padding: 8px 12px; border-bottom: 1px solid #eee; }",
            "  tr:hover { background: #f0f4ff; }",
            "  .metric-good { color: #27ae60; font-weight: bold; }",
            "  .metric-warn { color: #f39c12; font-weight: bold; }",
            "  .metric-bad { color: #e74c3c; font-weight: bold; }",
            "  .card { background: white; border-radius: 8px; padding: 20px; margin: 15px 0;",
            "          box-shadow: 0 1px 3px rgba(0,0,0,0.1); }",
            "  .timestamp { color: #888; font-size: 0.9em; }",
            "</style>",
            "</head><body>",
            f"<h1>{self.project_name}</h1>",
            f"<p class='timestamp'>Generated: {self.timestamp}</p>",
        ]

        # --- Summary Table ---
        html_parts.append("<div class='card'><h2>Summary</h2>")
        html_parts.append(summary_df.to_html(index=False, classes="summary", float_format="%.4f"))
        html_parts.append("</div>")

        # --- Per-model detail ---
        for model, tasks in self.model_task_scores.items():
            html_parts.append(f"<div class='card'><h2>Model: {model}</h2>")

            for task_name, scores in tasks.items():
                html_parts.append(f"<h3>Task: {task_name}</h3>")
                # Flat metrics table
                flat = {k: v for k, v in scores.items()
                        if isinstance(v, (int, float, str)) and k != "per_class_report"}
                if flat:
                    flat_df = pd.DataFrame([flat])
                    html_parts.append(flat_df.to_html(index=False, float_format="%.4f"))

                # Difficulty breakdown
                if model in self.difficulty_breakdowns and task_name in self.difficulty_breakdowns[model]:
                    html_parts.append("<h4>By Difficulty</h4>")
                    diff = self.difficulty_breakdowns[model][task_name]
                    diff_rows = []
                    for tier, tier_scores in diff.items():
                        row = {"difficulty": tier}
                        row.update({
                            k: v for k, v in tier_scores.items()
                            if isinstance(v, (int, float))
                        })
                        diff_rows.append(row)
                    if diff_rows:
                        diff_df = pd.DataFrame(diff_rows)
                        html_parts.append(diff_df.to_html(index=False, float_format="%.4f"))

            # Consistency
            if model in self.consistency_results:
                html_parts.append("<h3>Consistency Analysis</h3>")
                cons_rows = []
                for task_name, cons in self.consistency_results[model].items():
                    cons_rows.append({
                        "task": task_name,
                        "consistency_rate": cons.get("consistency_rate", 0),
                        "avg_pairwise_agreement": cons.get("avg_pairwise_agreement", 0),
                        "flip_rate": cons.get("flip_rate", 0),
                    })
                if cons_rows:
                    cons_df = pd.DataFrame(cons_rows)
                    html_parts.append(cons_df.to_html(index=False, float_format="%.4f"))

            html_parts.append("</div>")

        # --- Composite Scores ---
        if self.composite_scores:
            html_parts.append("<div class='card'><h2>Composite Triage Scores</h2>")
            comp_df = pd.DataFrame([
                {"model": m, "composite_score": s}
                for m, s in sorted(self.composite_scores.items(), key=lambda x: -x[1])
            ])
            html_parts.append(comp_df.to_html(index=False, float_format="%.4f"))
            html_parts.append("</div>")

        html_parts.append("</body></html>")

        path = Path(output_dir) / "benchmark_report.html"
        with open(path, "w") as f:
            f.write("\n".join(html_parts))
        logger.info(f"Saved HTML report → {path}")

    def save_all(self, output_dir: str):
        """Generate all report formats."""
        self.save_csv(output_dir)
        self.save_json_report(output_dir)
        self.save_html_report(output_dir)
        logger.info(f"All reports saved to {output_dir}")