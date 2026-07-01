"""
consistency.py — Measure model stability by running the same inputs multiple times.

Key metrics:
  - Consistency Rate: fraction of inputs where model gives the same answer every run
  - Agreement Rate: average pairwise agreement across runs
  - Flip Rate: fraction of inputs where the model changes its answer between runs
"""

from typing import Dict, List, Optional, Tuple
from collections import Counter

import pandas as pd
import numpy as np

from task_definitions import TriageTask
from model_adapter import BaseLLMAdapter
from evaluator import BatchEvaluator
from benchmark_utils import logger, extract_json_from_response, save_json


# ============================================================================
# Consistency analysis
# ============================================================================

def run_consistency_check(
    df: pd.DataFrame,
    task: TriageTask,
    adapter: BaseLLMAdapter,
    config: Dict,
    num_runs: int = 3,
    sample_size: Optional[int] = None,
) -> Dict:
    """
    Run inference multiple times on the same data and measure consistency.

    Parameters
    ----------
    df : pd.DataFrame
        Incident data.
    task : TriageTask
    adapter : BaseLLMAdapter
    config : dict
    num_runs : int
        Number of independent runs.
    sample_size : int, optional
        If set, subsample df to this many rows for efficiency.

    Returns
    -------
    Dict with consistency metrics and per-incident breakdown.
    """
    if sample_size and sample_size < len(df):
        df_sample = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    else:
        df_sample = df.copy()

    logger.info(
        f"Consistency check: task={task.name}, model={adapter.model_name}, "
        f"runs={num_runs}, samples={len(df_sample)}"
    )

    # Collect predictions across runs
    all_run_results: List[pd.DataFrame] = []
    for run_idx in range(num_runs):
        logger.info(f"  Consistency run {run_idx + 1}/{num_runs}")
        evaluator = BatchEvaluator(task, adapter, config)
        results_df = evaluator.evaluate(df_sample)
        all_run_results.append(results_df)

    # Analyze consistency per incident
    output_field = task.output_fields[0]  # primary output field
    per_incident = []

    for i in range(len(df_sample)):
        predictions = []
        for run_df in all_run_results:
            row = run_df.iloc[i]
            parsed = row.get("parsed_output")
            if parsed and isinstance(parsed, dict):
                val = str(parsed.get(output_field, "")).strip()
                predictions.append(val)
            else:
                predictions.append("__PARSE_ERROR__")

        # Check if all predictions are the same
        unique_preds = set(predictions)
        is_consistent = len(unique_preds) == 1 and "__PARSE_ERROR__" not in unique_preds

        # Pairwise agreement
        n_pairs = 0
        n_agree = 0
        for a_idx in range(len(predictions)):
            for b_idx in range(a_idx + 1, len(predictions)):
                n_pairs += 1
                if predictions[a_idx] == predictions[b_idx]:
                    n_agree += 1

        pairwise_agreement = n_agree / n_pairs if n_pairs > 0 else 0.0

        # Most common prediction
        counter = Counter(p for p in predictions if p != "__PARSE_ERROR__")
        majority_pred = counter.most_common(1)[0][0] if counter else None
        majority_fraction = counter.most_common(1)[0][1] / len(predictions) if counter else 0

        per_incident.append({
            "incident_number": df_sample.iloc[i].get("number", i),
            "difficulty": df_sample.iloc[i].get("difficulty", "unknown"),
            "predictions": predictions,
            "unique_predictions": list(unique_preds),
            "is_consistent": is_consistent,
            "pairwise_agreement": pairwise_agreement,
            "majority_prediction": majority_pred,
            "majority_fraction": majority_fraction,
        })

    # Aggregate metrics
    consistency_rate = np.mean([p["is_consistent"] for p in per_incident])
    avg_pairwise_agreement = np.mean([p["pairwise_agreement"] for p in per_incident])
    flip_rate = 1.0 - consistency_rate

    # Breakdown by difficulty
    difficulty_consistency = {}
    for diff in ["easy", "medium", "hard"]:
        subset = [p for p in per_incident if p["difficulty"] == diff]
        if subset:
            difficulty_consistency[diff] = {
                "consistency_rate": np.mean([p["is_consistent"] for p in subset]),
                "avg_pairwise_agreement": np.mean([p["pairwise_agreement"] for p in subset]),
                "sample_count": len(subset),
            }

    result = {
        "task": task.name,
        "model": adapter.model_name,
        "num_runs": num_runs,
        "sample_size": len(df_sample),
        "consistency_rate": float(consistency_rate),
        "avg_pairwise_agreement": float(avg_pairwise_agreement),
        "flip_rate": float(flip_rate),
        "by_difficulty": difficulty_consistency,
        "per_incident": per_incident,
    }

    logger.info(
        f"  Consistency: {consistency_rate:.2%} | "
        f"Pairwise agreement: {avg_pairwise_agreement:.2%} | "
        f"Flip rate: {flip_rate:.2%}"
    )

    return result