"""
metrics.py — Scoring functions for all triage tasks.

Classification metrics: accuracy, F1, Cohen's kappa, confusion matrix, off-by-one, top-k
Generation metrics: ROUGE-L, BERTScore, semantic similarity
Composite: weighted triage score
"""

import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score,
    confusion_matrix,
    classification_report,
)

from benchmark_utils import logger


# ============================================================================
# Helpers
# ============================================================================

def _safe_extract(parsed: Any, field: str) -> Optional[str]:
    """Safely extract a field from parsed JSON output."""
    if isinstance(parsed, dict):
        return str(parsed.get(field, ""))
    if isinstance(parsed, str):
        try:
            d = json.loads(parsed)
            return str(d.get(field, ""))
        except (json.JSONDecodeError, TypeError):
            return None
    return None


def _has_error(row) -> bool:
    """Check if a result row has an error (handles NaN)."""
    error = row.get("error")
    if error is None:
        return False
    if isinstance(error, float) and np.isnan(error):
        return False
    return bool(error)


def _extract_predictions_and_labels(
    results_df: pd.DataFrame,
    output_field: str,
) -> Tuple[List[str], List[str]]:
    """
    Extract parallel lists of (prediction, ground_truth) from results_df.
    Skips rows with errors or parse failures.
    """
    preds, golds = [], []
    for _, row in results_df.iterrows():
        gt = row.get("ground_truth", {})
        parsed = row.get("parsed_output")
        error = row.get("error")
        if parsed is None or _has_error(row):
            continue

        gold_val = gt.get(output_field, "") if isinstance(gt, dict) else ""
        pred_val = _safe_extract(parsed, output_field)

        if gold_val and pred_val:
            golds.append(str(gold_val).strip())
            preds.append(str(pred_val).strip())

    return preds, golds


# ============================================================================
# Classification metrics
# ============================================================================

def compute_accuracy(preds: List[str], golds: List[str]) -> float:
    if not preds:
        return 0.0
    return accuracy_score(golds, preds)


def compute_f1(preds: List[str], golds: List[str], average: str = "macro") -> float:
    if not preds:
        return 0.0
    labels = sorted(set(golds + preds))
    return f1_score(golds, preds, labels=labels, average=average, zero_division=0)


def compute_cohens_kappa(preds: List[str], golds: List[str]) -> float:
    if not preds:
        return 0.0
    return cohen_kappa_score(golds, preds)


def compute_confusion_matrix(preds: List[str], golds: List[str]) -> Dict:
    """Return confusion matrix as a serializable dict."""
    if not preds or not golds:
        return {"labels": [], "matrix": []}
    labels = sorted(set(golds + preds))
    cm = confusion_matrix(golds, preds, labels=labels)
    return {
        "labels": labels,
        "matrix": cm.tolist(),
    }


def compute_off_by_one_accuracy(preds: List[str], golds: List[str]) -> float:
    """For priority: count prediction as correct if within ±1 of gold. Handles P1-P4 and numeric."""
    if not preds:
        return 0.0
    correct = 0
    for p, g in zip(preds, golds):
        pi = _extract_priority_num(p)
        gi = _extract_priority_num(g)
        if pi is not None and gi is not None:
            if abs(pi - gi) <= 1:
                correct += 1
        elif p == g:
            correct += 1
    return correct / len(preds)


def _extract_priority_num(val: str) -> Optional[int]:
    """Extract numeric priority from P1/P2/P3/P4 or '2 - High' or '2'."""
    import re
    s = str(val).strip().upper()
    m = re.match(r"^P(\d)$", s)
    if m:
        return int(m.group(1))
    m = re.match(r"^(\d)", s)
    if m:
        return int(m.group(1))
    try:
        return int(float(s))
    except (ValueError, TypeError):
        return None


def compute_top_k_accuracy(
    results_df: pd.DataFrame,
    output_field: str,
    k: int = 3,
) -> float:
    """
    If the model returns multiple candidates (e.g., in a list),
    check if ground truth is in top-k.
    Falls back to exact match if model returns single value.
    """
    correct = 0
    total = 0
    for _, row in results_df.iterrows():
        gt = row.get("ground_truth", {})
        parsed = row.get("parsed_output")
        if parsed is None or _has_error(row):
            continue

        gold = gt.get(output_field, "") if isinstance(gt, dict) else ""
        if not gold:
            continue

        total += 1
        # Check if parsed has a list of candidates
        candidates = []
        if isinstance(parsed, dict):
            val = parsed.get(output_field, parsed.get("candidates", []))
            if isinstance(val, list):
                candidates = [str(v).strip() for v in val[:k]]
            else:
                candidates = [str(val).strip()]
        else:
            candidates = [str(parsed).strip()]

        if str(gold).strip() in candidates:
            correct += 1

    return correct / total if total > 0 else 0.0


# ============================================================================
# Generation metrics
# ============================================================================

def compute_rouge_l(preds: List[str], refs: List[str]) -> Dict[str, float]:
    """Compute ROUGE-L precision, recall, F1."""
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        logger.warning("rouge-score not installed. Skipping ROUGE-L.")
        return {"rouge_l_precision": 0, "rouge_l_recall": 0, "rouge_l_f1": 0}

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = [scorer.score(ref, pred) for pred, ref in zip(preds, refs)]
    return {
        "rouge_l_precision": np.mean([s["rougeL"].precision for s in scores]),
        "rouge_l_recall": np.mean([s["rougeL"].recall for s in scores]),
        "rouge_l_f1": np.mean([s["rougeL"].fmeasure for s in scores]),
    }


def compute_bertscore(preds: List[str], refs: List[str]) -> Dict[str, float]:
    """Compute BERTScore (requires torch + bert_score)."""
    try:
        from bert_score import score as bert_score_fn
    except ImportError:
        logger.warning("bert-score not installed. Skipping BERTScore.")
        return {"bertscore_precision": 0, "bertscore_recall": 0, "bertscore_f1": 0}

    P, R, F1 = bert_score_fn(preds, refs, lang="en", verbose=False)
    return {
        "bertscore_precision": P.mean().item(),
        "bertscore_recall": R.mean().item(),
        "bertscore_f1": F1.mean().item(),
    }


def compute_semantic_similarity(preds: List[str], refs: List[str]) -> float:
    """Compute average cosine similarity using sentence embeddings."""
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:
        logger.warning("sentence-transformers not installed. Skipping semantic similarity.")
        return 0.0

    model = SentenceTransformer("all-MiniLM-L6-v2")
    pred_emb = model.encode(preds)
    ref_emb = model.encode(refs)
    sims = [
        cosine_similarity([p], [r])[0][0]
        for p, r in zip(pred_emb, ref_emb)
    ]
    return float(np.mean(sims))


# ============================================================================
# Task-level scoring
# ============================================================================

def score_classification_task(
    results_df: pd.DataFrame,
    output_field: str,
    metric_names: List[str],
) -> Dict[str, Any]:
    """
    Compute all requested classification metrics for a single task.
    """
    preds, golds = _extract_predictions_and_labels(results_df, output_field)
    n_total = len(results_df)
    n_valid = len(preds)
    n_errors = n_total - n_valid

    scores: Dict[str, Any] = {
        "total_samples": n_total,
        "valid_predictions": n_valid,
        "error_count": n_errors,
        "parse_rate": n_valid / n_total if n_total > 0 else 0,
    }

    if "accuracy" in metric_names:
        scores["accuracy"] = compute_accuracy(preds, golds)
    if "macro_f1" in metric_names:
        scores["macro_f1"] = compute_f1(preds, golds, average="macro")
    if "weighted_f1" in metric_names:
        scores["weighted_f1"] = compute_f1(preds, golds, average="weighted")
    if "cohens_kappa" in metric_names:
        scores["cohens_kappa"] = compute_cohens_kappa(preds, golds)
    if "off_by_one_accuracy" in metric_names:
        scores["off_by_one_accuracy"] = compute_off_by_one_accuracy(preds, golds)
    if "confusion_matrix" in metric_names:
        scores["confusion_matrix"] = compute_confusion_matrix(preds, golds)
    if "top_3_accuracy" in metric_names:
        scores["top_3_accuracy"] = compute_top_k_accuracy(results_df, output_field, k=3)

    # Per-class report
    if preds:
        labels = sorted(set(golds + preds))
        report = classification_report(golds, preds, labels=labels, output_dict=True, zero_division=0)
        scores["per_class_report"] = report

    # Economic/operational metrics for specific tasks
    if output_field == "priority":
        scores["sla_breach_risk"] = compute_sla_breach_risk(preds, golds)
        scores["critical_error_rate"] = compute_critical_error_rate(preds, golds)
        scores["error_severity_distribution"] = compute_error_severity_distribution(preds, golds)
    if output_field == "assignment_group":
        scores["reassignment_rate"] = compute_reassignment_rate(preds, golds)

    return scores


def score_generation_task(
    results_df: pd.DataFrame,
    reference_field: str,
    metric_names: List[str],
) -> Dict[str, Any]:
    """
    Compute generation metrics.
    """
    preds_list, refs_list = [], []
    for _, row in results_df.iterrows():
        parsed = row.get("parsed_output")
        gt = row.get("ground_truth", {})
        if parsed is None or _has_error(row):
            continue

        ref = gt.get(reference_field, "") if isinstance(gt, dict) else ""
        pred = _safe_extract(parsed, "response") or ""
        if ref and pred:
            refs_list.append(ref)
            preds_list.append(pred)

    scores: Dict[str, Any] = {
        "total_samples": len(results_df),
        "valid_predictions": len(preds_list),
        "error_count": len(results_df) - len(preds_list),
    }

    if "rouge_l" in metric_names:
        scores.update(compute_rouge_l(preds_list, refs_list))
    if "bertscore" in metric_names:
        scores.update(compute_bertscore(preds_list, refs_list))
    if "semantic_similarity" in metric_names:
        scores["semantic_similarity"] = compute_semantic_similarity(preds_list, refs_list)

    return scores


# ============================================================================
# Economic & operational metrics (static estimation)
# ============================================================================

def compute_reassignment_rate(preds: List[str], golds: List[str]) -> float:
    """Estimated reassignment rate: fraction of incorrectly routed tickets."""
    if not preds:
        return 0.0
    wrong = sum(1 for p, g in zip(preds, golds) if p != g)
    return wrong / len(preds)


def compute_sla_breach_risk(preds: List[str], golds: List[str]) -> Dict[str, float]:
    """
    Estimate SLA breach risk from priority misclassification.
    Under-prioritized tickets (predicted lower than actual) are SLA breach risks.
    Over-prioritized tickets waste resources.
    """
    if not preds:
        return {"under_prioritized_rate": 0, "over_prioritized_rate": 0, "correct_rate": 0}
    under = over = correct = 0
    for p, g in zip(preds, golds):
        pi = _extract_priority_num(p)
        gi = _extract_priority_num(g)
        if pi is None or gi is None:
            continue
        if pi > gi:   # predicted P3 when actual P1 = under-prioritized (dangerous)
            under += 1
        elif pi < gi:  # predicted P1 when actual P3 = over-prioritized (wasteful)
            over += 1
        else:
            correct += 1
    total = under + over + correct
    if total == 0:
        return {"under_prioritized_rate": 0, "over_prioritized_rate": 0, "correct_rate": 0}
    return {
        "under_prioritized_rate": under / total,
        "over_prioritized_rate": over / total,
        "correct_rate": correct / total,
    }


def compute_critical_error_rate(preds: List[str], golds: List[str]) -> float:
    """
    Critical error: P1 incident classified as P3+ (missed critical).
    These are the most dangerous misclassifications.
    """
    if not preds:
        return 0.0
    p1_count = 0
    critical_miss = 0
    for p, g in zip(preds, golds):
        gi = _extract_priority_num(g)
        pi = _extract_priority_num(p)
        if gi == 1:  # actual P1
            p1_count += 1
            if pi is not None and pi >= 3:  # classified as P3 or lower
                critical_miss += 1
    return critical_miss / p1_count if p1_count > 0 else 0.0


def compute_error_severity_distribution(preds: List[str], golds: List[str]) -> Dict[str, int]:
    """Breakdown of priority errors by magnitude."""
    dist = {"exact": 0, "off_by_1": 0, "off_by_2": 0, "off_by_3_plus": 0}
    for p, g in zip(preds, golds):
        pi = _extract_priority_num(p)
        gi = _extract_priority_num(g)
        if pi is None or gi is None:
            continue
        diff = abs(pi - gi)
        if diff == 0:
            dist["exact"] += 1
        elif diff == 1:
            dist["off_by_1"] += 1
        elif diff == 2:
            dist["off_by_2"] += 1
        else:
            dist["off_by_3_plus"] += 1
    return dist

def score_by_difficulty(
    results_df: pd.DataFrame,
    output_field: str,
    metric_names: List[str],
) -> Dict[str, Dict]:
    """Compute classification metrics broken down by difficulty tier."""
    breakdown = {}
    for difficulty in ["easy", "medium", "hard"]:
        subset = results_df[results_df["difficulty"] == difficulty]
        if len(subset) == 0:
            continue
        breakdown[difficulty] = score_classification_task(subset, output_field, metric_names)
    return breakdown


# ============================================================================
# Composite triage score
# ============================================================================

def compute_composite_score(
    task_scores: Dict[str, Dict],
    task_weights: Dict[str, float],
    primary_metric: str = "weighted_f1",
) -> float:
    """
    Weighted composite score across tasks.
    Uses `primary_metric` from each task's scores.
    """
    total_weight = 0.0
    weighted_sum = 0.0

    for task_name, scores in task_scores.items():
        weight = task_weights.get(task_name, 0.0)
        metric_val = scores.get(primary_metric, scores.get("rouge_l_f1", 0.0))
        weighted_sum += weight * metric_val
        total_weight += weight

    return weighted_sum / total_weight if total_weight > 0 else 0.0