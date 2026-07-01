# LLM Validation System for Synthetic ITSM Data

**Complete system for validating synthetic ServiceNow incident data using GPT-4, Gemini Pro, and Claude Opus**

**Author:** Guneesh  
**Date:** February 2026  
**Purpose:** Validate quality and realism of synthetic data before proceeding to benchmark development

---

## 📋 Overview

This validation system:
- ✓ Selects stratified sample of 50 incidents (10 per priority level)
- ✓ Evaluates with 3 leading LLMs (GPT-4, Gemini, Claude Opus)
- ✓ Assesses 4 dimensions: Realism, Consistency, Completeness, ServiceNow Compliance
- ✓ Generates comprehensive analysis and recommendations
- ✓ Produces professional markdown report

---

## 🚀 Quick Start (5 Steps)

### Step 1: Install Dependencies
```bash
pip install openai anthropic google-generativeai pandas numpy
```

### Step 2: Set API Keys
```bash
export OPENAI_API_KEY="your-openai-key"
export ANTHROPIC_API_KEY="your-anthropic-key"
export GOOGLE_API_KEY="your-google-key"
```

Or set them in your code/environment however you prefer.

### Step 3: Ensure Required Files Present
```bash
ls synthetic_incidents.json          # Your incident data
ls SERVICENOW_ITSM_REFERENCE.md      # ServiceNow reference
```

### Step 4: Run Validation (One Command)
```bash
python run_validation.py
```

**Note:** This makes ~150 API calls (50 incidents × 3 models) and takes 10-15 minutes.

### Step 5: Read Report
```bash
cat LLM_VALIDATION_REPORT.md
```

---

## 📁 Files Included

### Execution Scripts:
1. **`run_validation.py`** ⭐ **START HERE** - Master pipeline script
2. **`sample_selector.py`** - Selects stratified sample
3. **`llm_validator.py`** - Calls LLM APIs for validation
4. **`results_aggregator.py`** - Analyzes validation results
5. **`report_generator.py`** - Creates markdown report

### Reference Files:
6. **`SERVICENOW_ITSM_REFERENCE.md`** - ServiceNow standards (must be present)

---

## 🔑 API Keys Setup

### Option 1: Environment Variables (Recommended)
```bash
# Add to ~/.bashrc or ~/.zshrc
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GOOGLE_API_KEY="AIza..."
```

### Option 2: Pass to Script Directly
```python
validator = LLMIncidentValidator(
    'SERVICENOW_ITSM_REFERENCE.md',
    openai_api_key="sk-...",
    anthropic_api_key="sk-ant-...",
    google_api_key="AIza..."
)
```

### Option 3: Create .env File
```bash
# Create .env file
echo "OPENAI_API_KEY=sk-..." >> .env
echo "ANTHROPIC_API_KEY=sk-ant-..." >> .env
echo "GOOGLE_API_KEY=AIza..." >> .env

# Load with python-dotenv
pip install python-dotenv
```

---

## 📊 What Gets Evaluated

### 1. Realism (1-10 Score)
**Question:** Does this sound like a real user-reported incident?

**Checks:**
- Natural language (not template-like)
- Plausible error messages
- Appropriate urgency/severity
- Realistic contextual details
- Overall authenticity

**Scoring:**
- 9-10: Indistinguishable from real
- 7-8: Realistic with minor issues
- 5-6: Somewhat realistic
- 3-4: Clearly synthetic
- 1-2: Completely unrealistic

### 2. Consistency (Pass/Fail Checks)
**Question:** Are all fields internally consistent?

**Checks:**
- ✓ Priority = f(Urgency, Impact) per ServiceNow matrix
- ✓ Subcategory valid for Category
- ✓ Assignment Group matches Category
- ✓ Resolution Time appropriate for Priority
- ✓ Description matches assigned Category
- ✓ SLA breach flag correct

### 3. Completeness (Pass/Fail)
**Question:** Are all required fields present and properly formatted?

**Checks:**
- All required ServiceNow fields present
- No missing/null values in required fields
- Proper data types (dates, numbers, strings)

### 4. ServiceNow Compliance (Pass/Fail)
**Question:** Does it follow official ServiceNow standards?

**Checks:**
- Priority follows official lookup matrix
- Category is valid (base system or reasonable custom)
- State is valid (New/In Progress/On Hold/Resolved/Closed)
- Priority naming correct

---

## 📈 Output Files

### 1. `validation_sample.json`
- 50 incidents selected for validation
- Stratified by priority (10 each of P1-P5)
- Complete incident records

### 2. `llm_validation_results.json`
- Raw evaluations from each LLM
- All scores, checks, and feedback
- Structured format for analysis

### 3. `aggregated_validation_results.json`
- Summary statistics across all models
- Average scores, pass rates
- Issue categorization
- Recommendations

### 4. `LLM_VALIDATION_REPORT.md` ⭐
- **Human-readable comprehensive report**
- Executive summary
- Detailed metrics tables
- Sample high/low quality incidents
- Actionable recommendations
- Next steps

---

## 🎯 Success Criteria

### ✅ PASS (Proceed to Benchmarking)
- Average realism ≥ 7.5/10
- Consistency pass rate ≥ 90%
- Completeness = 100%
- Model agreement ≥ 75%

**Action:** Scale to 1000-5000 incidents and proceed

### ⚠️ MINOR ISSUES (Quick Fixes)
- Average realism 6.5-7.5/10
- Consistency pass rate 85-90%

**Action:** Fix identified issues, re-validate subset

### ❌ NEEDS REVISION (Major Changes)
- Average realism < 6.5/10
- Consistency pass rate < 85%

**Action:** Revise generator, regenerate data, full re-validation

---

## 💻 Running Individual Components

### Run Sample Selection Only
```bash
python sample_selector.py synthetic_incidents.json
```
**Output:** `validation_sample.json`

### Run LLM Validation Only
```bash
python llm_validator.py validation_sample.json
```
**Output:** `llm_validation_results.json`

**Note:** Requires API keys configured

### Run Results Aggregation Only
```bash
python results_aggregator.py llm_validation_results.json
```
**Output:** `aggregated_validation_results.json`

### Run Report Generation Only
```bash
python report_generator.py
```
**Output:** `LLM_VALIDATION_REPORT.md`

---

## ⚙️ Configuration Options

### Sample Size
Default: 50 incidents (10 per priority)

To change:
```python
# In sample_selector.py or run_validation.py
sample = selector.select_stratified_sample(n_total=100)  # Instead of 50
```

### Models to Use
Default: All 3 models (GPT-4, Gemini, Claude)

To use specific models:
```python
# In llm_validator.py
results = validator.validate_all_incidents(
    sample,
    use_gpt4=True,
    use_claude=True,
    use_gemini=False  # Skip Gemini
)
```

### API Call Delay
Default: 1 second between calls

To change:
```python
results = validator.validate_all_incidents(
    sample,
    delay_between_calls=2.0  # 2 seconds instead of 1
)
```

---

## 📊 Cost Estimation

### API Costs (Approximate):
- **GPT-4o:** ~$0.10 per validation (50 incidents = $5)
- **Claude Opus:** ~$0.15 per validation (50 incidents = $7.50)
- **Gemini Pro:** ~$0.02 per validation (50 incidents = $1)

**Total for 50 incidents:** ~$13.50

**Total for full pipeline (all 3 models):** ~$13.50

---

## 🐛 Troubleshooting

### "API key not found"
**Solution:**
```bash
# Check if environment variables are set
echo $OPENAI_API_KEY
echo $ANTHROPIC_API_KEY
echo $GOOGLE_API_KEY

# If empty, set them:
export OPENAI_API_KEY="your-key"
```

### "ModuleNotFoundError"
**Solution:**
```bash
pip install openai anthropic google-generativeai
```

### "Rate limit exceeded"
**Solution:**
- Increase `delay_between_calls` to 2-3 seconds
- Run with fewer incidents
- Or use only 1-2 models instead of all 3

### "JSON parsing error"
**Solution:**
- LLM responses sometimes include markdown fences
- Code handles this, but if errors persist, check raw API response
- May need to adjust prompt or parsing logic

### Validation takes too long
**Solution:**
- Reduce sample size to 30 incidents
- Use only 1-2 models instead of 3
- Increase delay (paradoxically faster if avoiding rate limits)

---

## 📖 Example Workflow

### Complete Validation (Start to Finish):
```bash
# 1. Install dependencies
pip install openai anthropic google-generativeai

# 2. Set API keys
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GOOGLE_API_KEY="AIza..."

# 3. Run validation
python run_validation.py

# 4. Read report
cat LLM_VALIDATION_REPORT.md

# 5. Review specific results
cat aggregated_validation_results.json
```

### Manual Step-by-Step:
```bash
# Step 1: Select sample
python sample_selector.py synthetic_incidents.json

# Step 2: Validate (this is the slow part - 10-15 min)
python llm_validator.py validation_sample.json

# Step 3: Aggregate
python results_aggregator.py llm_validation_results.json

# Step 4: Generate report
python report_generator.py

# Done! Read the report
cat LLM_VALIDATION_REPORT.md
```

---

## 🎓 Understanding the Results

### Realism Score Interpretation:

**8.0-10.0:** Excellent - Data is production-ready
- Incidents sound authentic
- Natural language throughout
- Realistic technical details

**7.0-7.9:** Good - Minor improvements beneficial
- Generally realistic
- Some template-like patterns
- A few implausible details

**6.0-6.9:** Acceptable - Needs targeted fixes
- Somewhat realistic
- Noticeable synthetic patterns
- Some field inconsistencies

**<6.0:** Poor - Major revision needed
- Obviously synthetic
- Unrealistic descriptions
- Significant consistency issues

### Consistency Thresholds:

**≥95%:** Excellent - Logic is sound
**90-95%:** Good - Minor edge cases
**85-90%:** Acceptable - Some issues to fix
**<85%:** Poor - Review generator logic

### Model Agreement:

**≥80%:** High - Models see same quality
**70-80%:** Moderate - Some disagreement
**<70%:** Low - Models have different views (investigate why)

---

## 📝 What to Present to Mentor

### Show:
1. **LLM_VALIDATION_REPORT.md** - Main findings
2. **Overall realism score** - Single number assessment
3. **Model agreement rate** - Validation consistency
4. **Top 3 issues** (if any) - What needs fixing
5. **Recommendations** - Next steps

### Key Talking Points:

**If PASS (≥7.5/10):**
- "We validated synthetic data with 3 leading LLMs"
- "Average realism score of X/10 confirms data quality"
- "Models agree Y% of the time, showing consistency"
- "Ready to proceed with full benchmark development"

**If MINOR ISSUES (6.5-7.5/10):**
- "Initial validation shows data is generally realistic"
- "Identified X specific areas for improvement"
- "Will make targeted fixes and re-validate"
- "Expect to achieve >8/10 with adjustments"

**If NEEDS WORK (<6.5/10):**
- "Validation identified systematic issues with data generation"
- "Will revise templates based on LLM feedback"
- "Plan to regenerate and re-validate"
- "This process ensures benchmark uses high-quality data"

---

## 🔄 Iteration Workflow

### If Results Require Changes:

1. **Identify Issues** - Read `LLM_VALIDATION_REPORT.md`
2. **Fix Generator** - Update templates in `data_generation_v2.py`
3. **Regenerate Data** - Run generator with fixes
4. **Re-validate** - Run validation on new data
5. **Compare** - Check if scores improved
6. **Iterate** - Repeat until passing criteria met

### Quick Re-validation (After Fixes):
```bash
# Validate just 20 incidents to test fixes
python sample_selector.py  # Edit to n_total=20
python llm_validator.py
python results_aggregator.py
python report_generator.py
```

---

## 🎯 Timeline

### First Run (Complete Pipeline):
- Setup: 5 minutes
- Sample selection: 1 minute
- LLM validation: **10-15 minutes** (longest step)
- Aggregation: 1 minute
- Report generation: 1 minute
- **Total: ~20 minutes**

### Subsequent Runs (If Fixes Needed):
- With smaller sample (20 incidents): ~8 minutes
- Just re-aggregation (no new API calls): <1 minute

---

## 💡 Pro Tips

### 1. Start Small
- Test with 10 incidents first
- Verify API keys work
- Check output format
- Then scale to 50

### 2. Use All 3 Models
- Each model catches different issues
- Agreement rate validates findings
- More robust than single model

### 3. Save API Costs
- Run full validation once
- Save results JSON
- Re-run aggregation/reporting freely (no API calls)

### 4. Monitor Progress
- Script prints progress for each incident
- If it stalls, check API rate limits
- Increase delay_between_calls if needed

---

## 📚 File Dependency Chain

```
synthetic_incidents.json
         ↓
sample_selector.py
         ↓
validation_sample.json
         ↓
llm_validator.py (+ SERVICENOW_ITSM_REFERENCE.md)
         ↓
llm_validation_results.json
         ↓
results_aggregator.py
         ↓
aggregated_validation_results.json
         ↓
report_generator.py
         ↓
LLM_VALIDATION_REPORT.md
```

---

## 🎓 Learning Objectives

This validation achieves:
1. **Multi-model evaluation** - Reduces single-model bias
2. **ServiceNow compliance verification** - Ensures standards met
3. **Actionable feedback** - Specific improvement recommendations
4. **Rigorous methodology** - Demonstrates research quality
5. **Data quality assurance** - Before investing in full benchmark

---

## ❓ FAQ

### Q: Do I need all 3 API keys?
**A:** No, you can use any combination. Even 1 model is useful, but 3 is better for validation.

### Q: Can I use different models?
**A:** Yes, modify `llm_validator.py` to add other models (GPT-3.5, Claude Sonnet, etc.)

### Q: How accurate is this validation?
**A:** LLMs are good at assessing realism and consistency. Not perfect, but much better than manual review at scale.

### Q: What if models disagree?
**A:** Check `model_agreement_rate`. <70% suggests incident quality is ambiguous. Investigate those cases manually.

### Q: Can I validate more than 50 incidents?
**A:** Yes, but costs scale linearly. 100 incidents = $27, 200 incidents = $54, etc.

### Q: How do I re-run just the report?
**A:** `python report_generator.py` - Uses existing results, no API calls needed.

---

## 🚀 After Validation

### If Data PASSES:
1. ✓ Validation complete
2. → Generate 1000-5000 incidents (scale up)
3. → Quick distribution analysis (verify scaling worked)
4. → Generate KB articles
5. → Build ITSM simulation
6. → Start benchmarking

### If Data NEEDS FIXES:
1. → Review LLM feedback in detail
2. → Update incident templates
3. → Regenerate 100-200 incidents
4. → Quick re-validation (20 incidents)
5. → If improved, generate full dataset
6. → Final validation
7. → Proceed to benchmarking

---

## 📞 Support

**Issues?**
- Check API keys are set correctly
- Verify all files are present
- Review error messages in console
- Check that JSON files are valid

**Questions?**
- Read this README thoroughly
- Check code comments in scripts
- Review example outputs

---

## 📜 License

Internal research project - ServiceNow Applied Science Internship

---

**Generated:** February 2026  
**Version:** 1.0  
**Status:** Production Ready ✅

---

## 🎯 CHECKLIST

Before running validation:

- [ ] Dependencies installed (`pip install ...`)
- [ ] API keys configured (environment variables)
- [ ] `synthetic_incidents.json` present
- [ ] `SERVICENOW_ITSM_REFERENCE.md` present
- [ ] Understand this will take ~15 minutes
- [ ] Ready to wait for API calls to complete

Ready? Run:
```bash
python run_validation.py
```

Good luck! 🚀
