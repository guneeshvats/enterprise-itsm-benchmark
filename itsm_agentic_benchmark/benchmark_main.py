#!/usr/bin/env python3
"""
benchmark_main.py — Full Agentic ITSM Benchmark
=================================================
Single entry point: runs all 4 workflows × incidents × models → evaluates → plots.

Usage:
    python benchmark_main.py --model gpt-5.2 --incidents 3        # Quick test
    python benchmark_main.py --model gpt-5.2                      # Full run
    python benchmark_main.py --model GPT-4.1 --incidents 50       # Compare model
    python benchmark_main.py --evaluate-only results1.json results2.json
    python benchmark_main.py --visualize eval1.json eval2.json    # Plots only
"""

import json
import os
import sys
import argparse
from datetime import datetime
from typing import List, Dict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for subdir in ["environment", "workflows", "evaluation"]:
    p = os.path.join(SCRIPT_DIR, subdir)
    if p not in sys.path:
        sys.path.insert(0, p)

from sim_tools import SimToolEnvironment
from workflow_orchestrator import WorkflowRunner, get_model_config
from evaluator import BenchmarkEvaluator, generate_report

try:
    from aide import AIDE
    AIDE_AVAILABLE = True
except ImportError:
    AIDE_AVAILABLE = False


def load_incidents(path: str, limit: int = None) -> List[Dict]:
    with open(path, "r") as f:
        data = json.load(f)
    records = data.get("records", data.get("incidents", []))
    if isinstance(data, list):
        records = data
    if limit:
        records = records[:limit]
    print(f"[INFO] Loaded {len(records)} incidents")
    return records


def run_benchmark(incidents: List[Dict], env: SimToolEnvironment,
                  model: str, max_steps: int, rate_limit: float,
                  aide_client=None) -> List[Dict]:
    runner = WorkflowRunner(
        env=env, model=model, max_steps=max_steps,
        rate_limit=rate_limit, aide_client=aide_client)

    results = []
    for i, incident in enumerate(incidents):
        print(f"\n{'#'*60}")
        print(f"  INCIDENT {i+1}/{len(incidents)}")
        print(f"{'#'*60}")
        result = runner.run_all(incident, incident_index=i)
        results.append(result)
    return results


def save_results(results: List[Dict], path: str, model: str):
    model_config = get_model_config(model)
    summary = {
        "run_date": datetime.now().isoformat(),
        "model": model,
        "model_label": model_config.get("label", model),
        "model_config": model_config,
        "total_incidents": len(results),
        "results": results,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    mb = os.path.getsize(path) / (1024 * 1024)
    print(f"\n[SAVED] {path} ({mb:.1f} MB)")


def try_generate_plots(eval_paths: List[str], output_dir: str = None):
    """Generate plots if matplotlib is available."""
    try:
        from visualizations import generate_all_plots
        out = output_dir or os.path.join(SCRIPT_DIR, "outputs", "plots")
        generate_all_plots(eval_paths, out)
    except ImportError as e:
        print(f"[WARNING] Visualization import failed: {e} — skipping plots")
    except Exception as e:
        print(f"[WARNING] Plot generation failed: {e}")


def main():
    parser = argparse.ArgumentParser(description="Agentic ITSM Benchmark")
    parser.add_argument("--model", default="gpt-5.2",
                        help="LLM model name (default: gpt-5.2)")
    parser.add_argument("--max-steps", type=int, default=10,
                        help="Max agent steps per workflow (default: 10)")
    parser.add_argument("--incidents", type=int, default=None,
                        help="Number of incidents to process (default: all)")
    parser.add_argument("--rate-limit", type=float, default=1.5,
                        help="Delay between LLM calls (default: 1.5s)")
    parser.add_argument("--sim-data", default=None,
                        help="Path to sim_data.json")
    parser.add_argument("--incident-data", default=None,
                        help="Path to synthetic_incidents.json")
    parser.add_argument("--output", default=None,
                        help="Output path for results JSON")
    parser.add_argument("--no-embeddings", action="store_true",
                        help="Use fuzzy matching instead of embeddings")
    parser.add_argument("--evaluate-only", nargs="+", default=None,
                        help="Evaluate existing results file(s) — skip run")
    parser.add_argument("--visualize", nargs="+", default=None,
                        help="Generate plots from evaluation JSON(s)")
    parser.add_argument("--plot-dir", default=None,
                        help="Output directory for plots")
    args = parser.parse_args()

    # === VISUALIZE ONLY MODE ===
    if args.visualize:
        print("=" * 60)
        print("GENERATE VISUALIZATIONS")
        print("=" * 60)
        try_generate_plots(args.visualize, args.plot_dir)
        return

    # === EVALUATE ONLY MODE ===
    if args.evaluate_only:
        print("=" * 60)
        print("EVALUATE EXISTING RESULTS")
        print("=" * 60)
        eval_paths = []
        for result_path in args.evaluate_only:
            with open(result_path) as f:
                data = json.load(f)
            results = data.get("results", data) if isinstance(data, dict) else data
            model_name = data.get("model", "unknown") if isinstance(data, dict) else "unknown"

            evaluator = BenchmarkEvaluator(results)
            metrics = evaluator.evaluate_all()
            eval_out = result_path.replace(".json", "_eval.json")
            generate_report(metrics, eval_out, model_name=model_name)
            eval_paths.append(eval_out)

        # Auto-generate comparison plots
        if eval_paths:
            try_generate_plots(eval_paths, args.plot_dir)
        return

    # === FULL BENCHMARK RUN ===
    data_dir = os.path.join(SCRIPT_DIR, "data")
    out_dir = os.path.join(SCRIPT_DIR, "outputs")
    sim_data_path = args.sim_data or os.path.join(data_dir, "sim_data.json")
    incident_path = args.incident_data or os.path.join(data_dir, "synthetic_incidents.json")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = args.output or os.path.join(
        out_dir, "agent_results", f"run_{args.model}_{ts}.json")
    eval_path = results_path.replace(".json", "_eval.json")

    os.makedirs(os.path.dirname(results_path), exist_ok=True)

    # Get model config
    model_config = get_model_config(args.model)

    print("=" * 60)
    print("AGENTIC ITSM BENCHMARK — FULL RUN")
    print("=" * 60)
    print(f"  Model:        {args.model}")
    print(f"  Model label:  {model_config.get('label', args.model)}")
    print(f"  Prompt style: {model_config.get('style', 'default')}")
    print(f"  Temperature:  {model_config.get('temperature', 0.3)}")
    print(f"  Max steps:    {args.max_steps} per agent")
    print(f"  Rate limit:   {args.rate_limit}s")
    print(f"  Sim data:     {sim_data_path}")
    print(f"  Incidents:    {incident_path}")
    print(f"  Output:       {results_path}")
    print(f"  Embeddings:   {not args.no_embeddings}")
    print("=" * 60)

    # Phase 1: Load environment
    print("\n[PHASE 1] Loading simulated environment...")
    env = SimToolEnvironment(sim_data_path, use_embeddings=not args.no_embeddings)

    # Phase 2: Load incidents
    print("\n[PHASE 2] Loading incidents...")
    incidents = load_incidents(incident_path, args.incidents)

    # AIDE client
    aide_client = None
    if AIDE_AVAILABLE:
        aide_client = AIDE()
        print(f"[INFO] AIDE initialized — model: {args.model}")
    else:
        print("[WARNING] AIDE not available — dry-run mode")

    # Phase 3: Run all workflows
    print("\n[PHASE 3] Running all workflows...")
    results = run_benchmark(incidents, env, args.model,
                            args.max_steps, args.rate_limit, aide_client)

    # Phase 4: Save results
    print("\n[PHASE 4] Saving results...")
    save_results(results, results_path, args.model)

    # Phase 5: Evaluate
    print("\n[PHASE 5] Evaluating...")
    evaluator = BenchmarkEvaluator(results)
    metrics = evaluator.evaluate_all()
    generate_report(metrics, eval_path, model_name=args.model)

    # Phase 6: Generate plots
    print("\n[PHASE 6] Generating visualizations...")
    try_generate_plots([eval_path], args.plot_dir)

    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETE")
    print("=" * 60)
    print(f"  Results:       {results_path}")
    print(f"  Evaluation:    {eval_path}")
    print(f"  Plots:         outputs/plots/")
    print(f"\n  To compare models, run another model and then:")
    print(f"  python benchmark_main.py --visualize {eval_path} <other_eval.json>")


if __name__ == "__main__":
    main()