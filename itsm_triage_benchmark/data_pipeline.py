"""
data_pipeline.py — Load, validate, clean, and stratify synthetic incident data.

Supports two input formats:
  1. Nested JSON (your synthetic dataset): root.incidents[].incident_data + metadata
  2. Flat CSV/JSON with one row per incident

Field mapping from synthetic dataset:
  - detailed_description → description (internal alias)
  - priority "P2" → kept as-is (P1/P2/P3/P4)
  - resolution_notes → used as reference for response generation
"""

import json
import re
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from benchmark_utils import logger, ensure_dir


# ============================================================================
# JSON flattener for nested synthetic dataset
# ============================================================================

def flatten_synthetic_json(raw: dict) -> pd.DataFrame:
    """
    Flatten the nested synthetic dataset JSON into a flat DataFrame.

    Expected structure:
        {
          "generation_id": "gpt-5.2",
          "total_records": 37,
          "incidents": [
            {
              "metadata": { "source_cluster": "...", "generation_model": "...", ... },
              "incident_data": {
                "short_description": "...",
                "detailed_description": "...",
                "category": "...",
                "subcategory": "...",
                "priority": "P2",
                "urgency": "2-Medium",
                "impact": "2-Medium",
                "severity": "2-High",
                "state": "Resolved",
                "assignment_group": "...",
                "resolution_notes": "...",
                "root_cause": "...",
                "work_notes": [...],
                "comments": [...],
                ...
              }
            },
            ...
          ]
        }
    """
    incidents = raw.get("incidents", [])
    if not incidents:
        raise ValueError("No incidents found in JSON. Expected root.incidents[]")

    rows = []
    for idx, inc in enumerate(incidents):
        data = inc.get("incident_data", inc)  # fallback: if flat, use inc directly
        meta = inc.get("metadata", {})

        row = {}
        # Flatten all incident_data fields
        for key, val in data.items():
            if isinstance(val, (str, int, float, bool)) or val is None:
                row[key] = val
            elif isinstance(val, list):
                # For list fields (work_notes, comments, etc.), join text content
                texts = []
                for item in val:
                    if isinstance(item, dict):
                        texts.append(item.get("content", str(item)))
                    else:
                        texts.append(str(item))
                row[key] = " | ".join(texts) if texts else ""
            elif isinstance(val, dict):
                row[key] = json.dumps(val)

        # Add metadata fields with prefix
        row["meta_source_cluster"] = meta.get("source_cluster", "")
        row["meta_generation_model"] = meta.get("generation_model", "")
        row["meta_is_synthetic"] = meta.get("is_synthetic", True)

        # Generate incident number if not present
        if "number" not in row:
            row["number"] = f"SINC{idx+1:07d}"

        rows.append(row)

    df = pd.DataFrame(rows)
    logger.info(f"Flattened {len(df)} incidents from nested JSON")
    return df


# ============================================================================
# Field normalization / aliasing
# ============================================================================

def normalize_fields(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize field names and values to internal benchmark format.

    Key mappings:
      - detailed_description → description (alias, keep original too)
      - priority stays as P1/P2/P3/P4 strings
      - urgency/impact: extract clean values
    """
    df = df.copy()

    # Alias detailed_description → description
    if "detailed_description" in df.columns and "description" not in df.columns:
        df["description"] = df["detailed_description"]
        logger.info("Aliased detailed_description → description")

    # If only 'description' exists (flat CSV), keep it
    # If neither exists, error
    if "description" not in df.columns:
        raise ValueError("Dataset must have 'detailed_description' or 'description' column")

    # Normalize priority: keep P1/P2/P3/P4 format, standardize if needed
    if "priority" in df.columns:
        df["priority_raw"] = df["priority"]
        df["priority"] = df["priority"].apply(_normalize_priority)

    # Clean urgency and impact strings (e.g., "2-Medium" → "2-Medium")
    for col in ["urgency", "impact"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()

    return df


def _normalize_priority(val) -> str:
    """
    Normalize priority to P1/P2/P3/P4 string format.
    Handles: "P2", "P2", "2 - High", "2", 2, etc.
    """
    if pd.isna(val):
        return ""
    s = str(val).strip()

    # Already P-format
    if re.match(r"^P[1-5]$", s, re.IGNORECASE):
        return s.upper()

    # "2 - High" format → P2
    m = re.match(r"^(\d)", s)
    if m:
        num = int(m.group(1))
        if 1 <= num <= 4:
            return f"P{num}"

    # Integer
    try:
        num = int(float(s))
        if 1 <= num <= 4:
            return f"P{num}"
    except (ValueError, TypeError):
        pass

    return s  # return as-is if can't parse


# ============================================================================
# Schema validation
# ============================================================================

class SchemaValidator:
    """Validate incident data schema."""

    def __init__(self, required_fields: List[str]):
        self.required_fields = required_fields

    def validate(self, df: pd.DataFrame) -> Dict:
        report = {
            "total_rows": len(df),
            "missing_required_fields": [],
            "missing_value_counts": {},
            "warnings": [],
            "is_valid": True,
        }

        for field in self.required_fields:
            if field not in df.columns:
                report["missing_required_fields"].append(field)
                report["is_valid"] = False

        if report["missing_required_fields"]:
            logger.error(f"Missing required columns: {report['missing_required_fields']}")
            return report

        for field in self.required_fields:
            n_missing = df[field].isna().sum() + (df[field].astype(str).str.strip() == "").sum()
            if n_missing > 0:
                report["missing_value_counts"][field] = int(n_missing)
                report["warnings"].append(
                    f"'{field}' has {n_missing} missing/empty values ({n_missing/len(df)*100:.1f}%)"
                )

        logger.info(f"Validation: {report['total_rows']} rows, {len(report['warnings'])} warnings")
        return report


# ============================================================================
# Text cleaning
# ============================================================================

def clean_text(text) -> str:
    if pd.isna(text):
        return ""
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def clean_incidents(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["short_description", "description"]:
        if col in df.columns:
            df[col] = df[col].apply(clean_text)

    for col in ["category", "subcategory", "assignment_group", "state"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()

    # Drop rows with empty short_description
    if "short_description" in df.columns:
        before = len(df)
        df = df[df["short_description"].str.len() > 0].reset_index(drop=True)
        dropped = before - len(df)
        if dropped:
            logger.warning(f"Dropped {dropped} rows with empty short_description")

    logger.info(f"Cleaning complete: {len(df)} incidents retained")
    return df


# ============================================================================
# Difficulty stratification
# ============================================================================

class DifficultyStratifier:
    """
    Assign difficulty tiers based on:
      - Category rarity
      - Assignment group rarity
      - Description length/specificity
    """

    def __init__(self, df: pd.DataFrame):
        self.cat_counts = df["category"].value_counts() if "category" in df.columns else pd.Series()
        self.grp_counts = df["assignment_group"].value_counts() if "assignment_group" in df.columns else pd.Series()
        # Compute rarity thresholds
        if len(self.cat_counts) > 0:
            self.rare_cats = set(self.cat_counts[self.cat_counts <= self.cat_counts.quantile(0.25)].index)
        else:
            self.rare_cats = set()
        if len(self.grp_counts) > 0:
            self.rare_grps = set(self.grp_counts[self.grp_counts <= self.grp_counts.quantile(0.25)].index)
        else:
            self.rare_grps = set()

    def score_row(self, row: pd.Series) -> str:
        score = 0
        if row.get("category", "") in self.rare_cats:
            score += 2
        if row.get("assignment_group", "") in self.rare_grps:
            score += 1
        desc = f"{row.get('short_description', '')} {row.get('description', '')}"
        words = len(desc.split())
        if words < 15:
            score += 2
        elif words < 40:
            score += 1
        if score >= 4:
            return "hard"
        elif score >= 2:
            return "medium"
        return "easy"

    def stratify(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["difficulty"] = df.apply(self.score_row, axis=1)
        logger.info(f"Difficulty distribution:\n{df['difficulty'].value_counts().to_string()}")
        return df


# ============================================================================
# Full pipeline
# ============================================================================

def run_pipeline(
    input_path: str,
    config: Dict,
    output_dir: str = "data/processed/",
) -> pd.DataFrame:
    """
    Full data pipeline: load → flatten (if nested JSON) → normalize → validate → clean → stratify → save.
    """
    ensure_dir(output_dir)
    data_cfg = config.get("data", {})
    path = Path(input_path)

    # --- Load ---
    if path.suffix == ".csv":
        df = pd.read_csv(path)
        logger.info(f"Loaded {len(df)} incidents from CSV")
    elif path.suffix in (".json", ".jsonl"):
        with open(path, "r") as f:
            raw = json.load(f)
        # Detect format: nested (has "incidents" key) vs flat (list of dicts)
        if isinstance(raw, dict) and "incidents" in raw:
            df = flatten_synthetic_json(raw)
        elif isinstance(raw, list):
            df = pd.DataFrame(raw)
            logger.info(f"Loaded {len(df)} incidents from flat JSON array")
        else:
            raise ValueError("JSON must be either {incidents: [...]} or a flat array of dicts")
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    # --- Normalize fields ---
    df = normalize_fields(df)

    # --- Validate ---
    required = data_cfg.get("required_fields", [])
    validator = SchemaValidator(required_fields=required)
    report = validator.validate(df)
    if not report["is_valid"]:
        logger.error(f"Validation FAILED: {report}")
        raise ValueError(f"Missing required columns: {report['missing_required_fields']}")

    # --- Clean ---
    df = clean_incidents(df)

    # --- Stratify ---
    stratifier = DifficultyStratifier(df)
    df = stratifier.stratify(df)

    # --- Save ---
    processed_path = Path(output_dir) / "incidents_processed.csv"
    df.to_csv(processed_path, index=False)
    logger.info(f"Saved processed data → {processed_path}")

    from benchmark_utils import save_json
    save_json(report, str(Path(output_dir) / "validation_report.json"))

    return df