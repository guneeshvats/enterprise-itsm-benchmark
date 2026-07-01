"""
evaluator.py — Orchestrate inference: run models against tasks, collect predictions.
"""

import time
import traceback
from typing import Dict, List, Optional, Tuple

import pandas as pd

from task_definitions import TriageTask, get_valid_labels
from model_adapter import BaseLLMAdapter
from benchmark_utils import (
    logger,
    RateLimiter,
    extract_json_from_response,
    save_json,
    ensure_dir,
)


# ============================================================================
# Single-inference wrapper
# ============================================================================

def run_single_inference(
    adapter: BaseLLMAdapter,
    system_prompt: str,
    user_prompt: str,
    max_retries: int = 3,
    retry_delay: float = 5.0,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Call the model with retries.

    Returns (raw_response, error_message).
    """
    for attempt in range(1, max_retries + 1):
        try:
            raw = adapter.generate(system_prompt, user_prompt)
            return raw, None
        except Exception as e:
            logger.warning(
                f"Attempt {attempt}/{max_retries} failed for {adapter.model_name}: {e}"
            )
            if attempt < max_retries:
                time.sleep(retry_delay * attempt)  # exponential-ish backoff
            else:
                return None, str(e)
    return None, "max retries exceeded"


# ============================================================================
# Batch evaluator
# ============================================================================

class BatchEvaluator:
    """
    Runs a TriageTask against a dataset using a given model adapter.
    Collects raw responses and parsed predictions.
    """

    def __init__(
        self,
        task: TriageTask,
        adapter: BaseLLMAdapter,
        config: Dict,
    ):
        self.task = task
        self.adapter = adapter
        eval_cfg = config.get("evaluation", {})
        self.max_retries = eval_cfg.get("max_retries", 3)
        self.retry_delay = eval_cfg.get("retry_delay_seconds", 5.0)
        self.rate_limiter = RateLimiter(eval_cfg.get("rate_limit_rpm", 60))
        self.save_raw = eval_cfg.get("save_raw_predictions", True)

    def evaluate(
        self,
        df: pd.DataFrame,
        few_shot_pool: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Run inference on every row and return a results DataFrame.

        Columns returned:
            - incident_number
            - difficulty
            - ground_truth   (dict as JSON string)
            - raw_response
            - parsed_output  (dict as JSON string)
            - error
        """
        valid_labels = get_valid_labels(df, self.task)
        results: List[Dict] = []

        total = len(df)
        success_count = 0
        fail_count = 0
        logger.info(
            f"Starting evaluation: task={self.task.name}, "
            f"model={self.adapter.model_name}, rows={total}"
        )

        for idx, (_, row) in enumerate(df.iterrows()):
            # Build prompt
            user_prompt = self.task.build_user_prompt(
                row, few_shot_pool=few_shot_pool, valid_labels=valid_labels
            )

            # Rate limit
            self.rate_limiter.wait()

            # Inference
            raw_response, error = run_single_inference(
                self.adapter,
                self.task.system_prompt,
                user_prompt,
                max_retries=self.max_retries,
                retry_delay=self.retry_delay,
            )

            # Parse
            parsed = None
            if raw_response:
                parsed = extract_json_from_response(raw_response)
                if parsed is None:
                    error = (error or "") + " | JSON parse failed"

            if parsed:
                success_count += 1
            else:
                fail_count += 1

            # Progress log every incident
            status = "✓" if parsed else "✗"
            print(f"  [{idx+1}/{total}] {status} incident={row.get('number', idx)} | success={success_count} fail={fail_count}", flush=True)

            # Ground truth
            gt = self.task.extract_ground_truth(row)

            results.append({
                "incident_number": row.get("number", idx),
                "difficulty": row.get("difficulty", "unknown"),
                "ground_truth": gt,
                "raw_response": raw_response,
                "parsed_output": parsed,
                "error": error,
            })

        results_df = pd.DataFrame(results)
        logger.info(
            f"Evaluation complete: {len(results_df)} predictions, "
            f"{results_df['error'].notna().sum()} errors"
        )
        return results_df


# ============================================================================
# Full evaluation orchestrator
# ============================================================================

def run_full_evaluation(
    df: pd.DataFrame,
    tasks: Dict[str, TriageTask],
    adapters: Dict[str, BaseLLMAdapter],
    config: Dict,
    output_dir: str = "outputs/results/",
) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    Run all tasks × all models.

    Returns nested dict: results[model_name][task_name] = results_df
    """
    ensure_dir(output_dir)
    all_results: Dict[str, Dict[str, pd.DataFrame]] = {}

    # Optionally prepare few-shot pool (use first 20% of easy examples)
    few_shot_pool = df[df["difficulty"] == "easy"].head(
        max(10, int(len(df) * 0.05))
    ) if "difficulty" in df.columns else None

    for model_name, adapter in adapters.items():
        all_results[model_name] = {}
        for task_name, task in tasks.items():
            logger.info(f"\n{'='*60}")
            logger.info(f"Model: {model_name} | Task: {task_name}")
            logger.info(f"{'='*60}")

            evaluator = BatchEvaluator(task, adapter, config)
            results_df = evaluator.evaluate(df, few_shot_pool=few_shot_pool)
            all_results[model_name][task_name] = results_df

            # Save intermediate results
            out_path = f"{output_dir}/{model_name}_{task_name}_predictions.json"
            save_json(results_df.to_dict(orient="records"), out_path)

    return all_results