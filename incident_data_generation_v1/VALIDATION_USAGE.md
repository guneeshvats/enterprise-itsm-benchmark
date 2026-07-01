# Validation Scripts Usage Guide

## Overview
The validation scripts now support command-line arguments to validate different datasets and save results with custom prefixes.

---

## Scripts

### 1. `validate_synthetic_dataset.py` (Rule-Based Validation)
### 2. `llm_judge_synthetic.py` (LLM Quality Scoring)

---

## Usage

### **Default Usage** (Original Dataset)

Validates `synthetic_data/synthetic_incidents.json` and saves results with default names:

```bash
# Rule-based validation
python3 validate_synthetic_dataset.py

# LLM judging
python3 llm_judge_synthetic.py
```

**Output:**
```
synthetic_data/validation/
├── validation_report.json
├── validation_summary.txt
├── llm_judge_report.json
└── llm_judge_summary.txt
```

---

### **Custom Input File** (e.g., Fixed Dataset)

Validates a specific file:

```bash
# Rule-based validation
python3 validate_synthetic_dataset.py <INPUT_FILE>

# LLM judging
python3 llm_judge_synthetic.py <INPUT_FILE>
```

**Example:**
```bash
python3 validate_synthetic_dataset.py synthetic_data/updated_synthetic_dataset/synthetic_incidents_fixed.json

python3 llm_judge_synthetic.py synthetic_data/updated_synthetic_dataset/synthetic_incidents_fixed.json
```

**Output:**
```
synthetic_data/validation/
├── validation_report.json          (original)
├── validation_summary.txt           (original)
├── llm_judge_report.json            (overwritten with fixed results!)
└── llm_judge_summary.txt            (overwritten with fixed results!)
```

⚠️ **Problem:** Results overwrite the original ones!

---

### **Custom Input + Output Prefix** (Recommended)

Validates a specific file AND saves with a custom prefix:

```bash
python3 validate_synthetic_dataset.py <INPUT_FILE> <OUTPUT_PREFIX>

python3 llm_judge_synthetic.py <INPUT_FILE> <OUTPUT_PREFIX>
```

**Example:**
```bash
# Validate fixed dataset with "fixed_" prefix
python3 validate_synthetic_dataset.py \
    synthetic_data/updated_synthetic_dataset/synthetic_incidents_fixed.json \
    fixed_

python3 llm_judge_synthetic.py \
    synthetic_data/updated_synthetic_dataset/synthetic_incidents_fixed.json \
    fixed_
```

**Output:**
```
synthetic_data/validation/
├── validation_report.json              ← Original
├── validation_summary.txt               ← Original
├── llm_judge_report.json                ← Original
├── llm_judge_summary.txt                ← Original
├── fixed_validation_report.json         ← Fixed dataset
├── fixed_validation_summary.txt         ← Fixed dataset
├── fixed_llm_judge_report.json          ← Fixed dataset
└── fixed_llm_judge_summary.txt          ← Fixed dataset
```

✅ **Perfect! Clean separation of results!**

---

## Complete Workflow Example

### **Step 1: Validate Original Dataset**

```bash
cd /Users/guneesh.vats/Desktop/itsm_benchmark/data_generation

# Rule-based validation
python3 validate_synthetic_dataset.py

# LLM judging
python3 llm_judge_synthetic.py
```

**Results:** `synthetic_data/validation/validation_report.json`, etc.

---

### **Step 2: Auto-Fix Issues**

```bash
python3 auto_fix_synthetic_issues.py
```

**Output:** `synthetic_data/updated_synthetic_dataset/synthetic_incidents_fixed.json`

---

### **Step 3: Validate Fixed Dataset**

```bash
# Rule-based validation with "fixed_" prefix
python3 validate_synthetic_dataset.py \
    synthetic_data/updated_synthetic_dataset/synthetic_incidents_fixed.json \
    fixed_

# LLM judging with "fixed_" prefix
python3 llm_judge_synthetic.py \
    synthetic_data/updated_synthetic_dataset/synthetic_incidents_fixed.json \
    fixed_
```

**Results:**
- `synthetic_data/validation/fixed_validation_report.json`
- `synthetic_data/validation/fixed_validation_summary.txt`
- `synthetic_data/validation/fixed_llm_judge_report.json`
- `synthetic_data/validation/fixed_llm_judge_summary.txt`

---

### **Step 4: Compare Results**

```bash
# View original summary
cat synthetic_data/validation/validation_summary.txt

# View fixed summary
cat synthetic_data/validation/fixed_validation_summary.txt

# Compare JSON reports
diff <(jq '.overall_stats' synthetic_data/validation/validation_report.json) \
     <(jq '.overall_stats' synthetic_data/validation/fixed_validation_report.json)
```

---

## Quick Reference

| Scenario | Command | Output Files |
|----------|---------|--------------|
| **Validate original (default)** | `python3 validate_synthetic_dataset.py` | `validation_report.json` |
| **Validate fixed** | `python3 validate_synthetic_dataset.py synthetic_data/updated_synthetic_dataset/synthetic_incidents_fixed.json fixed_` | `fixed_validation_report.json` |
| **Judge original (default)** | `python3 llm_judge_synthetic.py` | `llm_judge_report.json` |
| **Judge fixed** | `python3 llm_judge_synthetic.py synthetic_data/updated_synthetic_dataset/synthetic_incidents_fixed.json fixed_` | `fixed_llm_judge_report.json` |

---

## Tips

1. **Always use output prefix when validating multiple versions** to avoid overwriting results
2. **Good prefixes:** `fixed_`, `v2_`, `improved_`, `iteration1_`
3. **All results save to same folder** (`synthetic_data/validation/`) for easy comparison
4. **Original results are never touched** when using prefixes

---

## Summary

✅ **Same scripts** for all datasets  
✅ **No code duplication**  
✅ **Clean result separation**  
✅ **Easy comparison**  
✅ **Flexible for future iterations**
