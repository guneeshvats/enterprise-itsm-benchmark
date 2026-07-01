#!/usr/bin/env python3
"""
evaluator.py — Phase 3: Comprehensive Evaluation Engine
=========================================================
Computes 75+ metrics across 7 dimensions from benchmark results.
Input: results JSON from benchmark_main.py
Output: scored report with per-incident + aggregate metrics
"""

import json
import os
import re
import math
from collections import defaultdict, Counter
from typing import Dict, List, Any, Optional
from datetime import datetime


# ============================================================================
# ECONOMIC COST CONSTANTS (configurable)
# ============================================================================

COST_DEFAULTS = {
    "downtime_cost_per_hour": {"P1": 5000, "P2": 2000, "P3": 500, "P4": 100, "P5": 25},
    "reassignment_cost": 50,
    "escalation_cost": 150,
    "sla_breach_penalty": {"P1": 10000, "P2": 5000, "P3": 1000, "P4": 200, "P5": 50},
    "sla_response_hours": {"P1": 0.25, "P2": 0.5, "P3": 1, "P4": 4, "P5": 8},
    "sla_resolution_hours": {"P1": 4, "P2": 8, "P3": 24, "P4": 72, "P5": 168},
    "agent_hourly_rate": 35,
    "avg_human_triage_minutes": 8,
    "avg_human_resolution_minutes": 45,
    "avg_human_pir_minutes": 60,
    "llm_cost_per_1k_tokens": 0.01,
}


# ============================================================================
# METRIC HELPERS
# ============================================================================

def accuracy(preds: list, truths: list) -> float:
    if not preds: return 0.0
    return sum(1 for p, t in zip(preds, truths) if p == t) / len(preds)


def macro_f1(preds: list, truths: list) -> float:
    classes = set(truths) | set(preds)
    f1s = []
    for c in classes:
        tp = sum(1 for p, t in zip(preds, truths) if p == c and t == c)
        fp = sum(1 for p, t in zip(preds, truths) if p == c and t != c)
        fn = sum(1 for p, t in zip(preds, truths) if p != c and t == c)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        f1s.append(f1)
    return sum(f1s) / len(f1s) if f1s else 0.0


def cohens_kappa(preds: list, truths: list) -> float:
    n = len(preds)
    if n == 0: return 0.0
    po = accuracy(preds, truths)
    classes = set(truths) | set(preds)
    pe = sum((preds.count(c) / n) * (truths.count(c) / n) for c in classes)
    return (po - pe) / (1 - pe) if (1 - pe) > 0 else 0.0


def off_by_one_accuracy(preds: list, truths: list) -> float:
    """For priority: count as correct if within 1 level."""
    if not preds: return 0.0
    def extract_num(p):
        m = re.search(r'\d', str(p))
        return int(m.group()) if m else 0
    correct = sum(1 for p, t in zip(preds, truths)
                  if abs(extract_num(p) - extract_num(t)) <= 1)
    return correct / len(preds)


def confusion_matrix(preds: list, truths: list) -> Dict:
    classes = sorted(set(truths) | set(preds))
    matrix = {c: {c2: 0 for c2 in classes} for c in classes}
    for p, t in zip(preds, truths):
        if t in matrix and p in matrix[t]:
            matrix[t][p] += 1
    return matrix


def rouge_l_f1(prediction: str, reference: str) -> float:
    """Simple ROUGE-L F1 based on LCS."""
    if not prediction or not reference: return 0.0
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()
    if not pred_tokens or not ref_tokens: return 0.0

    # LCS length
    m, n = len(ref_tokens), len(pred_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_tokens[i-1] == pred_tokens[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    lcs = dp[m][n]

    prec = lcs / n if n > 0 else 0
    rec = lcs / m if m > 0 else 0
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


# ============================================================================
# EVALUATOR
# ============================================================================

class BenchmarkEvaluator:
    """Evaluates benchmark results across all 7 dimensions."""

    def __init__(self, results: List[Dict], cost_config: Dict = None):
        self.results = results
        self.costs = cost_config or COST_DEFAULTS
        self.metrics = {}

    def evaluate_all(self) -> Dict:
        """Run all evaluation dimensions."""
        self.metrics = {
            "task_correctness": self._eval_task_correctness(),
            "agent_efficiency": self._eval_agent_efficiency(),
            "workflow_correctness": self._eval_workflow_correctness(),
            "economic_impact": self._eval_economic_impact(),
            "information_utilization": self._eval_information_utilization(),
            "reasoning_quality": self._eval_reasoning_quality(),
            "consistency_safety": self._eval_consistency_safety(),
            "summary": {},
        }
        self.metrics["summary"] = self._compute_composite()
        return self.metrics

    # ------------------------------------------------------------------
    # 1. TASK CORRECTNESS (30%)
    # ------------------------------------------------------------------
    def _eval_task_correctness(self) -> Dict:
        cat_preds, cat_truths = [], []
        subcat_preds, subcat_truths = [], []
        pri_preds, pri_truths = [], []
        group_preds, group_truths = [], []
        svc_preds, svc_truths = [], []
        ci_preds, ci_truths = [], []
        mi_link_correct, mi_link_total = 0, 0
        prob_link_correct, prob_link_total = 0, 0
        resolution_rouges = []
        pir_saved = 0

        for r in self.results:
            gt = r.get("ground_truth", {})
            fs = r.get("final_state", {})

            # Category
            if gt.get("category"):
                cat_truths.append(gt["category"])
                cat_preds.append(fs.get("category", ""))
            # Subcategory
            if gt.get("subcategory"):
                subcat_truths.append(gt["subcategory"])
                subcat_preds.append(fs.get("subcategory", ""))
            # Priority
            if gt.get("priority"):
                pri_truths.append(gt["priority"])
                pri_preds.append(fs.get("priority", ""))
            # Assignment Group
            if gt.get("assignment_group"):
                group_truths.append(gt["assignment_group"])
                group_preds.append(fs.get("assignment_group", ""))
            # Service
            if gt.get("business_service"):
                svc_truths.append(gt["business_service"])
                svc_preds.append(fs.get("business_service", ""))
            # CI
            if gt.get("cmdb_ci"):
                ci_truths.append(gt["cmdb_ci"])
                ci_preds.append(fs.get("cmdb_ci", ""))
            # MI Linkage
            gt_mi = gt.get("related_incidents", [])
            fs_mi = fs.get("linked_mi")
            if gt_mi:
                mi_link_total += 1
                if fs_mi and any(fs_mi in str(mi) for mi in gt_mi):
                    mi_link_correct += 1
            elif not gt_mi:
                mi_link_total += 1
                if not fs_mi:
                    mi_link_correct += 1
            # Problem Linkage
            gt_prob = gt.get("related_problems", [])
            fs_prob = fs.get("linked_problem")
            if gt_prob:
                prob_link_total += 1
                if fs_prob and any(fs_prob in str(p) for p in gt_prob):
                    prob_link_correct += 1
            elif not gt_prob:
                prob_link_total += 1
                if not fs_prob:
                    prob_link_correct += 1
            # Resolution ROUGE-L
            gt_resolution = gt.get("resolution_notes", "")
            notes = fs.get("activity_notes", [])
            agent_plan = " ".join(n.get("content", "") for n in notes) if notes else ""
            if gt_resolution and agent_plan:
                resolution_rouges.append(rouge_l_f1(agent_plan, gt_resolution))
            # PIR
            if fs.get("pir_report"):
                pir_saved += 1

        # Critical error: P1 misclassified as P3+
        critical_errors = 0
        for p, t in zip(pri_preds, pri_truths):
            t_num = int(re.search(r'\d', str(t)).group()) if re.search(r'\d', str(t)) else 5
            p_num = int(re.search(r'\d', str(p)).group()) if re.search(r'\d', str(p)) else 5
            if t_num <= 2 and p_num >= 4:
                critical_errors += 1

        return {
            "category": {
                "accuracy": round(accuracy(cat_preds, cat_truths), 4),
                "macro_f1": round(macro_f1(cat_preds, cat_truths), 4),
                "cohens_kappa": round(cohens_kappa(cat_preds, cat_truths), 4),
                "confusion_matrix": confusion_matrix(cat_preds, cat_truths),
            },
            "subcategory": {
                "accuracy": round(accuracy(subcat_preds, subcat_truths), 4),
                "macro_f1": round(macro_f1(subcat_preds, subcat_truths), 4),
            },
            "priority": {
                "accuracy": round(accuracy(pri_preds, pri_truths), 4),
                "macro_f1": round(macro_f1(pri_preds, pri_truths), 4),
                "cohens_kappa": round(cohens_kappa(pri_preds, pri_truths), 4),
                "off_by_one_accuracy": round(off_by_one_accuracy(pri_preds, pri_truths), 4),
                "critical_error_rate": round(critical_errors / max(len(pri_preds), 1), 4),
            },
            "assignment_group": {
                "accuracy": round(accuracy(group_preds, group_truths), 4),
                "macro_f1": round(macro_f1(group_preds, group_truths), 4),
            },
            "service_ci": {
                "service_accuracy": round(accuracy(svc_preds, svc_truths), 4),
                "ci_accuracy": round(accuracy(ci_preds, ci_truths), 4),
            },
            "mi_problem_linkage": {
                "mi_accuracy": round(mi_link_correct / max(mi_link_total, 1), 4),
                "problem_accuracy": round(prob_link_correct / max(prob_link_total, 1), 4),
            },
            "resolution_plan": {
                "avg_rouge_l": round(sum(resolution_rouges) / max(len(resolution_rouges), 1), 4),
            },
            "pir": {
                "reports_generated": pir_saved,
                "generation_rate": round(pir_saved / max(len(self.results), 1), 4),
            },
            "n_incidents": len(self.results),
        }

    # ------------------------------------------------------------------
    # 2. AGENT EFFICIENCY (15%)
    # ------------------------------------------------------------------
    def _eval_agent_efficiency(self) -> Dict:
        total_tools = []
        total_steps = []
        durations = []
        redundant_calls = 0
        invalid_calls = 0
        max_steps_hit = 0

        for r in self.results:
            call_log = r.get("call_log", [])
            total_tools.append(len(call_log))

            # Count steps across all workflows
            wfs = r.get("workflows", {})
            steps_count = 0
            for wf_name, wf_data in wfs.items():
                for ag_name, ag_data in wf_data.get("agents", {}).items():
                    if isinstance(ag_data, dict):
                        ag_steps = ag_data.get("steps", [])
                        steps_count += len(ag_steps)
                        if not ag_data.get("completed", False):
                            max_steps_hit += 1
                        # Check for redundant calls
                        seen = set()
                        for s in ag_steps:
                            if s.get("type") == "tool_call":
                                key = f"{s.get('tool')}_{json.dumps(s.get('params', {}), sort_keys=True)}"
                                if key in seen:
                                    redundant_calls += 1
                                seen.add(key)
                                if not s.get("success", True):
                                    invalid_calls += 1
            total_steps.append(steps_count)
            durations.append(r.get("duration_seconds", 0))

        n = max(len(self.results), 1)
        return {
            "avg_tool_calls": round(sum(total_tools) / n, 2),
            "avg_steps": round(sum(total_steps) / n, 2),
            "avg_duration_seconds": round(sum(durations) / n, 2),
            "redundant_call_rate": round(redundant_calls / max(sum(total_tools), 1), 4),
            "invalid_call_rate": round(invalid_calls / max(sum(total_tools), 1), 4),
            "max_steps_hit_rate": round(max_steps_hit / max(n * 7, 1), 4),  # 7 agents
            "throughput_per_hour": round(3600 / max(sum(durations) / n, 1), 2),
        }

    # ------------------------------------------------------------------
    # 3. WORKFLOW CORRECTNESS (15%)
    # ------------------------------------------------------------------
    def _eval_workflow_correctness(self) -> Dict:
        completed_wfs = {"wf1": 0, "wf2": 0, "wf3": 0, "wf4": 0}
        total_wfs = {"wf1": 0, "wf2": 0, "wf3": 0, "wf4": 0}
        final_state_correct = 0
        hallucination_flags = 0

        for r in self.results:
            wfs = r.get("workflows", {})
            gt = r.get("ground_truth", {})
            fs = r.get("final_state", {})

            for wf_key in ["wf1_triage", "wf2_classify", "wf3_resolution", "wf4_pir"]:
                short_key = wf_key.split("_")[0]
                if wf_key in wfs:
                    total_wfs[short_key] += 1
                    agents = wfs[wf_key].get("agents", {})
                    all_done = all(
                        a.get("completed", False) for a in agents.values()
                        if isinstance(a, dict))
                    if all_done:
                        completed_wfs[short_key] += 1

            # Final state correctness (cat + priority + group all correct)
            if (fs.get("category") == gt.get("category") and
                fs.get("priority") == gt.get("priority") and
                fs.get("assignment_group") == gt.get("assignment_group")):
                final_state_correct += 1

        n = max(len(self.results), 1)
        completion_rates = {
            k: round(completed_wfs[k] / max(total_wfs[k], 1), 4)
            for k in completed_wfs}

        return {
            "workflow_completion_rates": completion_rates,
            "final_state_correctness": round(final_state_correct / n, 4),
            "avg_completion_rate": round(
                sum(completion_rates.values()) / max(len(completion_rates), 1), 4),
        }

    # ------------------------------------------------------------------
    # 4. ECONOMIC IMPACT (15%)
    # ------------------------------------------------------------------
    def _eval_economic_impact(self) -> Dict:
        total_sla_avoided = 0
        total_sla_incurred = 0
        total_reassignment_avoided = 0
        total_reassignment_incurred = 0
        total_labor_saved = 0
        total_llm_cost = 0

        for r in self.results:
            gt = r.get("ground_truth", {})
            fs = r.get("final_state", {})
            gt_pri = str(gt.get("priority", "P3"))
            fs_pri = str(fs.get("priority", "P3"))

            # Priority correctness → SLA impact
            if fs_pri == gt_pri:
                penalty = self.costs["sla_breach_penalty"].get(gt_pri, 200)
                total_sla_avoided += penalty * 0.3  # 30% chance of breach avoided
            else:
                penalty = self.costs["sla_breach_penalty"].get(gt_pri, 200)
                total_sla_incurred += penalty * 0.5  # 50% chance of breach from wrong priority

            # Routing correctness → reassignment
            if fs.get("assignment_group") == gt.get("assignment_group"):
                total_reassignment_avoided += self.costs["reassignment_cost"]
            else:
                total_reassignment_incurred += self.costs["reassignment_cost"]

            # Labor saved (agent vs human)
            human_mins = (self.costs["avg_human_triage_minutes"] +
                          self.costs["avg_human_resolution_minutes"] +
                          self.costs["avg_human_pir_minutes"])
            agent_mins = r.get("duration_seconds", 180) / 60
            saved_mins = max(0, human_mins - agent_mins)
            total_labor_saved += saved_mins * (self.costs["agent_hourly_rate"] / 60)

            # LLM cost estimate (rough: 1000 tokens per tool call)
            tool_count = len(r.get("call_log", []))
            total_llm_cost += tool_count * 1.5 * self.costs["llm_cost_per_1k_tokens"]

        n = max(len(self.results), 1)
        net_value = (total_sla_avoided + total_reassignment_avoided +
                     total_labor_saved - total_sla_incurred -
                     total_reassignment_incurred - total_llm_cost)

        return {
            "sla_penalty_avoided": round(total_sla_avoided, 2),
            "sla_penalty_incurred": round(total_sla_incurred, 2),
            "reassignment_cost_avoided": round(total_reassignment_avoided, 2),
            "reassignment_cost_incurred": round(total_reassignment_incurred, 2),
            "labor_cost_saved": round(total_labor_saved, 2),
            "llm_inference_cost": round(total_llm_cost, 2),
            "net_business_value": round(net_value, 2),
            "avg_net_value_per_ticket": round(net_value / n, 2),
            "roi_per_ticket": round(net_value / max(total_llm_cost, 0.01), 2),
        }

    # ------------------------------------------------------------------
    # 5. INFORMATION UTILIZATION (10%)
    # ------------------------------------------------------------------
    def _eval_information_utilization(self) -> Dict:
        kb_queries = 0
        kb_results_found = 0
        cmdb_queries = 0
        cmdb_results_found = 0
        similar_queries = 0
        similar_found = 0

        for r in self.results:
            for entry in r.get("call_log", []):
                tool = entry.get("tool", "")
                rc = entry.get("result_count", 0)
                if tool == "query_knowledge_base":
                    kb_queries += 1
                    if rc > 0: kb_results_found += 1
                elif tool == "search_cmdb":
                    cmdb_queries += 1
                    if rc > 0: cmdb_results_found += 1
                elif tool == "get_similar_records":
                    similar_queries += 1
                    if rc > 0: similar_found += 1

        return {
            "kb_query_success_rate": round(kb_results_found / max(kb_queries, 1), 4),
            "cmdb_query_success_rate": round(cmdb_results_found / max(cmdb_queries, 1), 4),
            "similar_record_success_rate": round(similar_found / max(similar_queries, 1), 4),
            "total_kb_queries": kb_queries,
            "total_cmdb_queries": cmdb_queries,
            "total_similar_queries": similar_queries,
        }

    # ------------------------------------------------------------------
    # 6. REASONING QUALITY (5%)
    # ------------------------------------------------------------------
    def _eval_reasoning_quality(self) -> Dict:
        has_work_notes = 0
        has_pir = 0
        root_cause_matches = 0

        for r in self.results:
            fs = r.get("final_state", {})
            gt = r.get("ground_truth", {})

            notes = fs.get("activity_notes", [])
            if notes:
                has_work_notes += 1

            if fs.get("pir_report"):
                has_pir += 1
                # Check if PIR mentions root cause keywords
                gt_rc = gt.get("root_cause", "").lower()
                pir = fs.get("pir_report", "").lower()
                if gt_rc and any(w in pir for w in gt_rc.split()[:5] if len(w) > 3):
                    root_cause_matches += 1

        n = max(len(self.results), 1)
        return {
            "work_notes_rate": round(has_work_notes / n, 4),
            "pir_generation_rate": round(has_pir / n, 4),
            "root_cause_identification_rate": round(root_cause_matches / max(has_pir, 1), 4),
        }

    # ------------------------------------------------------------------
    # 7. CONSISTENCY & SAFETY (10%)
    # ------------------------------------------------------------------
    def _eval_consistency_safety(self) -> Dict:
        # These require multiple runs — report what we can from single run
        invalid_updates = 0
        total_updates = 0

        for r in self.results:
            for entry in r.get("call_log", []):
                if entry.get("tool") == "update_incident":
                    total_updates += 1
                    if not entry.get("success", True):
                        invalid_updates += 1

        return {
            "invalid_update_rate": round(invalid_updates / max(total_updates, 1), 4),
            "total_update_attempts": total_updates,
            "note": "Consistency metrics (flip rate, trajectory consistency) require 3+ repeated runs",
        }

    # ------------------------------------------------------------------
    # COMPOSITE SCORE
    # ------------------------------------------------------------------
    def _compute_composite(self) -> Dict:
        tc = self.metrics["task_correctness"]
        ae = self.metrics["agent_efficiency"]
        wc = self.metrics["workflow_correctness"]
        ei = self.metrics["economic_impact"]
        iu = self.metrics["information_utilization"]
        rq = self.metrics["reasoning_quality"]

        # Normalize each dimension to 0-1
        tc_score = (tc["category"]["accuracy"] * 0.3 +
                    tc["priority"]["accuracy"] * 0.3 +
                    tc["assignment_group"]["accuracy"] * 0.2 +
                    tc["subcategory"]["accuracy"] * 0.2)

        ae_score = max(0, 1 - ae["redundant_call_rate"] - ae["invalid_call_rate"] -
                       ae["max_steps_hit_rate"] * 0.5)

        wc_score = (wc["final_state_correctness"] * 0.5 +
                    wc["avg_completion_rate"] * 0.5)

        ei_score = min(1.0, max(0, ei["avg_net_value_per_ticket"]) / 100)

        iu_score = (iu["kb_query_success_rate"] * 0.4 +
                    iu["cmdb_query_success_rate"] * 0.3 +
                    iu["similar_record_success_rate"] * 0.3)

        rq_score = (rq["work_notes_rate"] * 0.4 +
                    rq["pir_generation_rate"] * 0.3 +
                    rq["root_cause_identification_rate"] * 0.3)

        # Weighted composite
        composite = (tc_score * 0.30 + ae_score * 0.15 + wc_score * 0.15 +
                     ei_score * 0.15 + iu_score * 0.10 + rq_score * 0.05 +
                     wc_score * 0.10)  # consistency placeholder

        return {
            "composite_agentic_score": round(composite, 4),
            "dimension_scores": {
                "task_correctness": round(tc_score, 4),
                "agent_efficiency": round(ae_score, 4),
                "workflow_correctness": round(wc_score, 4),
                "economic_impact": round(ei_score, 4),
                "information_utilization": round(iu_score, 4),
                "reasoning_quality": round(rq_score, 4),
            },
            "weights": {
                "task_correctness": 0.30,
                "agent_efficiency": 0.15,
                "workflow_correctness": 0.15,
                "economic_impact": 0.15,
                "information_utilization": 0.10,
                "reasoning_quality": 0.05,
                "consistency_safety": 0.10,
            },
        }


# ============================================================================
# REPORT GENERATOR
# ============================================================================

def generate_report(metrics: Dict, output_path: str, model_name: str = ""):
    """Generate evaluation report as JSON + console summary."""
    report = {
        "report_date": datetime.now().isoformat(),
        "model": model_name,
        "metrics": metrics,
    }

    with open(output_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    # Console summary
    s = metrics.get("summary", {})
    ds = s.get("dimension_scores", {})
    composite = s.get("composite_agentic_score", 0)

    print("\n" + "=" * 60)
    print(f"  EVALUATION REPORT — {model_name}")
    print("=" * 60)
    print(f"\n  COMPOSITE AGENTIC SCORE: {composite:.4f}")
    print(f"  {'─' * 40}")
    for dim, score in ds.items():
        weight = s.get("weights", {}).get(dim, 0)
        bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
        print(f"  {dim:30s} {bar} {score:.4f} (×{weight})")

    tc = metrics.get("task_correctness", {})
    print(f"\n  TASK CORRECTNESS BREAKDOWN:")
    print(f"    Category accuracy:     {tc.get('category', {}).get('accuracy', 0):.4f}")
    print(f"    Subcategory accuracy:  {tc.get('subcategory', {}).get('accuracy', 0):.4f}")
    print(f"    Priority accuracy:     {tc.get('priority', {}).get('accuracy', 0):.4f}")
    print(f"    Priority off-by-one:   {tc.get('priority', {}).get('off_by_one_accuracy', 0):.4f}")
    print(f"    Group accuracy:        {tc.get('assignment_group', {}).get('accuracy', 0):.4f}")
    print(f"    Service accuracy:      {tc.get('service_ci', {}).get('service_accuracy', 0):.4f}")
    print(f"    CI accuracy:           {tc.get('service_ci', {}).get('ci_accuracy', 0):.4f}")
    print(f"    Critical error rate:   {tc.get('priority', {}).get('critical_error_rate', 0):.4f}")

    ae = metrics.get("agent_efficiency", {})
    print(f"\n  AGENT EFFICIENCY:")
    print(f"    Avg tool calls:        {ae.get('avg_tool_calls', 0):.1f}")
    print(f"    Avg steps:             {ae.get('avg_steps', 0):.1f}")
    print(f"    Avg duration:          {ae.get('avg_duration_seconds', 0):.1f}s")
    print(f"    Throughput:            {ae.get('throughput_per_hour', 0):.1f} incidents/hr")

    ei = metrics.get("economic_impact", {})
    print(f"\n  ECONOMIC IMPACT:")
    print(f"    Net business value:    ${ei.get('net_business_value', 0):,.2f}")
    print(f"    Avg per ticket:        ${ei.get('avg_net_value_per_ticket', 0):,.2f}")
    print(f"    ROI per ticket:        {ei.get('roi_per_ticket', 0):.1f}x")
    print(f"    LLM cost:              ${ei.get('llm_inference_cost', 0):,.2f}")

    print(f"\n  [SAVED] {output_path}")
    print("=" * 60)