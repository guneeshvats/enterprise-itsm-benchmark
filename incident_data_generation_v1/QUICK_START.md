# Quick Start: Validate Fixed Dataset

## ⚡ Easiest Way (Recommended)

Run the convenience script:

```bash
./validate_fixed_dataset.sh
```

This automatically:
1. Validates the fixed dataset with rule-based checks
2. Judges quality with LLM (GPT-5.2)
3. Saves results with `fixed_` prefix

**Output:**
```
synthetic_data/validation/
├── fixed_validation_report.json
├── fixed_validation_summary.txt
├── fixed_llm_judge_report.json
└── fixed_llm_judge_summary.txt
```

---

## 📝 Manual Way

If you prefer to run commands individually:

```bash
# Rule-based validation
python3 validate_synthetic_dataset.py \
    synthetic_data/updated_synthetic_dataset/synthetic_incidents_fixed.json \
    fixed_

# LLM judging
python3 llm_judge_synthetic.py \
    synthetic_data/updated_synthetic_dataset/synthetic_incidents_fixed.json \
    fixed_
```

---

## 📊 Compare Results

### View Summaries
```bash
# Original
cat synthetic_data/validation/validation_summary.txt

# Fixed
cat synthetic_data/validation/fixed_validation_summary.txt
```

### Compare Stats
```bash
# Show overall stats side by side
echo "=== ORIGINAL ===" && \
jq '.overall_stats' synthetic_data/validation/validation_report.json && \
echo "" && \
echo "=== FIXED ===" && \
jq '.overall_stats' synthetic_data/validation/fixed_validation_report.json
```

### Compare Judge Scores
```bash
# Show average scores
echo "=== ORIGINAL ===" && \
jq '.scoring_summary.average_scores' synthetic_data/validation/llm_judge_report.json && \
echo "" && \
echo "=== FIXED ===" && \
jq '.scoring_summary.average_scores' synthetic_data/validation/fixed_llm_judge_report.json
```

---

## 🎯 Expected Improvements

After running auto-fix, you should see:

✅ **Fill Rate:** Should increase (closer to 100%)  
✅ **Quality Score:** Should increase (90%+ average)  
✅ **Judge Scores:** Should improve across all dimensions  
✅ **Pass Rate:** Should be higher

---

## 📚 Full Documentation

See [`VALIDATION_USAGE.md`](./VALIDATION_USAGE.md) for complete documentation.
