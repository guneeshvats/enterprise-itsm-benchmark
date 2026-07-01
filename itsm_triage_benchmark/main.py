"""
main.py — CLI entry point for the ITSM Triage Benchmark.

Usage:
    python main.py --data path/to/incidents.json --config config.yaml --mock
    python main.py --data path/to/incidents.json --config config.yaml
"""

import argparse
import sys
from pathlib import Path

from benchmark_utils import load_config, logger, save_json, ensure_dir
from data_pipeline import run_pipeline
from task_definitions import build_tasks
from model_adapter import create_all_adapters, MockAdapter
from evaluator import run_full_evaluation
from metrics import (
    score_classification_task,
    score_generation_task,
    score_by_difficulty,
    compute_composite_score,
)
from consistency import run_consistency_check
from reporting import BenchmarkReport


# ============================================================================
# Classification vs generation task router
# ============================================================================

GENERATION_TASKS = {"response_generation"}


def score_task(task_name, task, results_df, config):
    """Route to the right scoring function based on task type."""
    task_cfg = config["tasks"].get(task_name, {})
    metric_names = task_cfg.get("metrics", [])

    if task_name in GENERATION_TASKS:
        ref_field = task.reference_field or "resolution_notes"
        return score_generation_task(results_df, ref_field, metric_names)
    else:
        output_field = task.output_fields[0]
        return score_classification_task(results_df, output_field, metric_names)


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="ITSM Triage Benchmark")
    parser.add_argument("--data", required=True, help="Path to raw incident data (CSV/JSON)")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    parser.add_argument("--mock", action="store_true", help="Use mock model (no API keys needed)")
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="Specific tasks to run (default: all enabled)",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Specific models to evaluate (default: all enabled)",
    )
    parser.add_argument("--no-consistency", action="store_true", help="Skip consistency checks")
    parser.add_argument("--consistency-samples", type=int, default=50,
                        help="Number of samples for consistency check")
    parser.add_argument("--output", default="outputs/", help="Output directory")
    args = parser.parse_args()

    # --- Load config ---
    config = load_config(args.config)
    logger.info(f"Loaded config from {args.config}")

    # --- Data pipeline ---
    logger.info("=" * 60)
    logger.info("STAGE 1: Data Pipeline")
    logger.info("=" * 60)
    processed_dir = str(Path(args.output) / "processed")
    df = run_pipeline(args.data, config, output_dir=processed_dir)
    logger.info(f"Pipeline complete: {len(df)} incidents, columns: {list(df.columns)}")

    # --- Build tasks ---
    logger.info("=" * 60)
    logger.info("STAGE 2: Build Tasks")
    logger.info("=" * 60)
    all_tasks = build_tasks(config)
    if args.tasks:
        all_tasks = {k: v for k, v in all_tasks.items() if k in args.tasks}
    logger.info(f"Active tasks: {list(all_tasks.keys())}")

    # --- Build model adapters ---
    logger.info("=" * 60)
    logger.info("STAGE 3: Initialize Models")
    logger.info("=" * 60)
    if args.mock:
        adapters = {"mock-model": MockAdapter(model_name="mock-model")}
        logger.info("Using MOCK model for testing")
    else:
        # Initialize AIDE for real model calls
        from aide import AIDE
        aide_instance = AIDE()
        logger.info("AIDE initialized successfully")
        adapters = create_all_adapters(config, aide_instance=aide_instance)
        if args.models:
            adapters = {k: v for k, v in adapters.items() if k in args.models}

    if not adapters:
        logger.error("No model adapters available. Use --mock for testing.")
        sys.exit(1)
    logger.info(f"Active models: {list(adapters.keys())}")

    # --- Run evaluation ---
    logger.info("=" * 60)
    logger.info("STAGE 4: Run Evaluation")
    logger.info("=" * 60)
    results_dir = str(Path(args.output) / "results")
    all_results = run_full_evaluation(df, all_tasks, adapters, config, output_dir=results_dir)

    # --- Score results ---
    logger.info("=" * 60)
    logger.info("STAGE 5: Compute Metrics")
    logger.info("=" * 60)
    report = BenchmarkReport(
        project_name=config.get("project", {}).get("name", "ITSM Benchmark"),
        config=config,
    )

    task_weights = {}
    for task_name, tcfg in config.get("tasks", {}).items():
        task_weights[task_name] = tcfg.get("weight_in_composite", 0.25)

    for model_name, task_results in all_results.items():
        model_scores = {}
        for task_name, results_df in task_results.items():
            task = all_tasks[task_name]

            # Score
            scores = score_task(task_name, task, results_df, config)
            model_scores[task_name] = scores
            report.add_task_scores(model_name, task_name, scores)

            # Difficulty breakdown (classification tasks only)
            if task_name not in GENERATION_TASKS and "difficulty" in results_df.columns:
                task_cfg = config["tasks"].get(task_name, {})
                breakdown = score_by_difficulty(
                    results_df, task.output_fields[0], task_cfg.get("metrics", [])
                )
                report.add_difficulty_breakdown(model_name, task_name, breakdown)

            logger.info(f"  {model_name} / {task_name}: {_format_scores(scores)}")

        # Composite score
        composite = compute_composite_score(model_scores, task_weights)
        report.add_composite_score(model_name, composite)
        logger.info(f"  {model_name} COMPOSITE: {composite:.4f}")

    # --- Consistency checks ---
    if not args.no_consistency:
        eval_cfg = config.get("evaluation", {})
        cons_cfg = eval_cfg.get("consistency", {})
        if cons_cfg.get("enabled", False):
            logger.info("=" * 60)
            logger.info("STAGE 6: Consistency Analysis")
            logger.info("=" * 60)
            num_runs = cons_cfg.get("num_runs", 3)
            for model_name, adapter in adapters.items():
                for task_name, task in all_tasks.items():
                    if task_name in GENERATION_TASKS:
                        continue
                    cons_result = run_consistency_check(
                        df, task, adapter, config,
                        num_runs=num_runs,
                        sample_size=args.consistency_samples,
                    )
                    report.add_consistency(model_name, task_name, cons_result)

    # --- Generate reports ---
    logger.info("=" * 60)
    logger.info("STAGE 7: Generate Reports")
    logger.info("=" * 60)
    report_dir = str(Path(args.output) / "reports")
    report.save_all(report_dir)

    # --- Generate visualizations ---
    logger.info("=" * 60)
    logger.info("STAGE 8: Generate Visualizations")
    logger.info("=" * 60)
    try:
        from visualizations import generate_all_visualizations
        report_json = str(Path(report_dir) / "benchmark_report.json")
        viz_dir = str(Path(args.output) / "visualizations")
        generate_all_visualizations(report_json, viz_dir)
    except ImportError as e:
        logger.warning(f"Visualization generation skipped (missing dependency): {e}")
    except Exception as e:
        logger.warning(f"Visualization generation failed: {e}")

    logger.info("=" * 60)
    logger.info("BENCHMARK COMPLETE")
    logger.info(f"Reports saved to: {report_dir}")
    logger.info("=" * 60)


def _format_scores(scores: dict) -> str:
    """Format scores dict into a readable one-liner."""
    parts = []
    for k, v in scores.items():
        if isinstance(v, float):
            parts.append(f"{k}={v:.4f}")
        elif isinstance(v, int):
            parts.append(f"{k}={v}")
    return " | ".join(parts[:6])


if __name__ == "__main__":
    main()