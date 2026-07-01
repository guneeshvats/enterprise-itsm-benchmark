#!/bin/bash

# Validate Fixed Dataset
# Runs validation scripts on the fixed dataset with "fixed_" prefix

echo "================================================================================"
echo "VALIDATING FIXED DATASET"
echo "================================================================================"
echo ""

FIXED_FILE="synthetic_data/updated_synthetic_dataset/synthetic_incidents_fixed.json"
OUTPUT_PREFIX="fixed_"

if [ ! -f "$FIXED_FILE" ]; then
    echo "❌ Fixed dataset not found: $FIXED_FILE"
    echo "   Run auto_fix_synthetic_issues.py first!"
    exit 1
fi

echo "📂 Input: $FIXED_FILE"
echo "📊 Output prefix: ${OUTPUT_PREFIX}"
echo ""

# Rule-based validation
echo "================================================================================"
echo "STEP 1: Rule-Based Validation"
echo "================================================================================"
python3 validate_synthetic_dataset.py "$FIXED_FILE" "$OUTPUT_PREFIX"

if [ $? -ne 0 ]; then
    echo "❌ Rule-based validation failed!"
    exit 1
fi

echo ""
echo ""

# LLM judging
echo "================================================================================"
echo "STEP 2: LLM Quality Judging"
echo "================================================================================"
python3 llm_judge_synthetic.py "$FIXED_FILE" "$OUTPUT_PREFIX"

if [ $? -ne 0 ]; then
    echo "❌ LLM judging failed!"
    exit 1
fi

echo ""
echo ""
echo "================================================================================"
echo "✅ VALIDATION COMPLETE!"
echo "================================================================================"
echo ""
echo "📁 Results saved to: synthetic_data/validation/"
echo ""
echo "Files created:"
echo "  ✅ fixed_validation_report.json"
echo "  ✅ fixed_validation_summary.txt"
echo "  ✅ fixed_llm_judge_report.json"
echo "  ✅ fixed_llm_judge_summary.txt"
echo ""
echo "To compare with original:"
echo "  diff synthetic_data/validation/validation_summary.txt synthetic_data/validation/fixed_validation_summary.txt"
echo ""
