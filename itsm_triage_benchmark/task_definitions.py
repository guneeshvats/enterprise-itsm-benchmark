"""
task_definitions.py — Define triage tasks and build prompts for LLM evaluation.

Each task specifies:
  - What fields go into the prompt (input)
  - What the model should produce (output)
  - The system prompt and user prompt templates
  - Few-shot example selection logic
"""

import random
from typing import Dict, List, Optional, Tuple
import pandas as pd

from benchmark_utils import logger


# ============================================================================
# Prompt templates
# ============================================================================

SYSTEM_PROMPTS = {
    "categorization": (
        "You are an expert ServiceNow ITSM agent performing incident categorization. "
        "Given an incident's short description and description, determine the correct "
        "category and subcategory. Respond ONLY with a JSON object:\n"
        '{"category": "<value>", "subcategory": "<value>"}\n'
        "Do not include any other text."
    ),
    "priority_assignment": (
        "You are an expert ServiceNow ITSM agent performing incident priority assignment. "
        "Given an incident's details including impact and urgency, determine the correct "
        "priority level. Priority is determined by the Impact x Urgency matrix. "
        "Valid priorities: P1 (Critical), P2 (High), P3 (Moderate), P4 (Low), P5 (Planning). "
        "Respond ONLY with a JSON object:\n"
        '{"priority": "<P1|P2|P3|P4|P5>"}\n'
        "Do not include any other text."
    ),
    "assignment_group_routing": (
        "You are an expert ServiceNow ITSM agent performing incident routing. "
        "Given an incident's details including category and subcategory, determine the "
        "correct assignment group. Respond ONLY with a JSON object:\n"
        '{"assignment_group": "<value>"}\n'
        "Do not include any other text."
    ),
    "response_generation": (
        "You are an expert ServiceNow ITSM agent writing resolution notes for an incident. "
        "Given the full incident context, write professional, detailed resolution notes "
        "that describe the root cause found and actions taken to resolve the incident. "
        "Respond ONLY with a JSON object:\n"
        '{"response": "<your resolution notes text>"}\n'
        "Do not include any other text."
    ),
}


# ============================================================================
# Task class
# ============================================================================

class TriageTask:
    """
    Represents a single benchmark task (categorization, priority, routing, response).
    """

    def __init__(
        self,
        name: str,
        input_fields: List[str],
        output_fields: List[str],
        system_prompt: str,
        prompt_mode: str = "zero_shot",
        few_shot_examples: int = 3,
        reference_field: Optional[str] = None,
    ):
        self.name = name
        self.input_fields = input_fields
        self.output_fields = output_fields
        self.system_prompt = system_prompt
        self.prompt_mode = prompt_mode
        self.few_shot_examples = few_shot_examples
        self.reference_field = reference_field  # for response generation

    def build_user_prompt(
        self,
        row: pd.Series,
        few_shot_pool: Optional[pd.DataFrame] = None,
        valid_labels: Optional[Dict[str, List[str]]] = None,
    ) -> str:
        """
        Build the user-side prompt for a single incident.

        Parameters
        ----------
        row : pd.Series
            The incident to classify.
        few_shot_pool : pd.DataFrame, optional
            Pool of labeled examples for few-shot. Should NOT contain `row`.
        valid_labels : dict, optional
            Mapping of output_field → list of valid label strings.
            Included in the prompt so the model knows the label space.
        """
        parts: List[str] = []

        # --- Optional: label space ---
        if valid_labels:
            for field, labels in valid_labels.items():
                parts.append(f"Valid {field} values: {', '.join(str(l) for l in labels)}")
            parts.append("")

        # --- Few-shot examples ---
        if self.prompt_mode == "few_shot" and few_shot_pool is not None and len(few_shot_pool) > 0:
            n = min(self.few_shot_examples, len(few_shot_pool))
            samples = few_shot_pool.sample(n=n, random_state=42)
            parts.append("Here are some examples:\n")
            for idx, (_, ex) in enumerate(samples.iterrows(), 1):
                parts.append(f"--- Example {idx} ---")
                for f in self.input_fields:
                    parts.append(f"{f}: {ex.get(f, 'N/A')}")
                answer = {f: str(ex.get(f, "")) for f in self.output_fields}
                parts.append(f"Answer: {answer}")
                parts.append("")

        # --- Target incident ---
        parts.append("Now classify the following incident:\n")
        for f in self.input_fields:
            val = row.get(f, "N/A")
            parts.append(f"{f}: {val}")

        return "\n".join(parts)

    def extract_ground_truth(self, row: pd.Series) -> Dict[str, str]:
        """Extract expected output values from the row."""
        if self.reference_field:
            return {self.reference_field: str(row.get(self.reference_field, ""))}
        return {f: str(row.get(f, "")) for f in self.output_fields}

    def __repr__(self):
        return f"TriageTask(name={self.name}, mode={self.prompt_mode})"


# ============================================================================
# Task factory
# ============================================================================

def build_tasks(config: Dict) -> Dict[str, TriageTask]:
    """
    Build TriageTask objects from config.

    Returns dict mapping task_name → TriageTask.
    """
    tasks_cfg = config.get("tasks", {})
    tasks: Dict[str, TriageTask] = {}

    for task_name, tcfg in tasks_cfg.items():
        if not tcfg.get("enabled", False):
            logger.info(f"Task '{task_name}' is disabled — skipping")
            continue

        system_prompt = SYSTEM_PROMPTS.get(task_name, "You are a helpful ITSM agent.")

        task = TriageTask(
            name=task_name,
            input_fields=tcfg["input_fields"],
            output_fields=tcfg["output_fields"],
            system_prompt=system_prompt,
            prompt_mode=tcfg.get("prompt_mode", "zero_shot"),
            few_shot_examples=tcfg.get("few_shot_examples", 3),
            reference_field=tcfg.get("reference_field"),
        )
        tasks[task_name] = task
        logger.info(f"Built task: {task}")

    return tasks


def get_valid_labels(df: pd.DataFrame, task: TriageTask) -> Dict[str, List[str]]:
    """Extract the set of valid labels for each output field from the dataset."""
    labels = {}
    for field in task.output_fields:
        if field in df.columns:
            unique = sorted(df[field].dropna().unique().tolist())
            labels[field] = [str(v) for v in unique]
    return labels