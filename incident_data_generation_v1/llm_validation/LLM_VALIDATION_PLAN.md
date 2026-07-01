# LLM Data Validation Plan
## Using GPT-4, Gemini, and Claude Opus to Validate Synthetic ITSM Data

**Author:** Guneesh  
**Date:** February 9, 2026  
**Purpose:** Validate quality and realism of synthetic ServiceNow incident data before proceeding to benchmark development

---

## 📋 OVERVIEW

We will use 3 leading LLMs to evaluate our synthetic incident data:
- **GPT-4o** (OpenAI)
- **Gemini Pro** (Google)
- **Claude Opus** (Anthropic)

Each model will evaluate:
1. **Realism** - Do incidents sound like real user-reported issues?
2. **Consistency** - Are fields internally consistent?
3. **Completeness** - Are all required fields present and properly filled?
4. **ServiceNow Compliance** - Do they match official ServiceNow standards?

---

## 🎯 VALIDATION OBJECTIVES

### Primary Goals:
1. Identify quality issues in synthetic data
2. Find patterns of unrealistic incidents
3. Detect field inconsistencies
4. Validate against ServiceNow official standards
5. Get actionable recommendations for improvement

### Success Criteria:
- **Average Realism Score:** ≥ 7/10 across all models
- **Critical Issues:** < 5% of incidents
- **Field Consistency:** ≥ 95% correct
- **Model Agreement:** ≥ 80% agreement on major issues

---

## 📊 VALIDATION METHODOLOGY

### Phase 1: Sample Selection
- **Sample Size:** 50 incidents (5% of dataset)
- **Stratified Sampling:**
  - 10 incidents per priority level (P1-P5) = 50 total
  - Ensures all priority levels tested
  - Covers all categories proportionally

### Phase 2: Evaluation Criteria

#### A. Realism (1-10 Scale)
**Definition:** Does the incident description sound like a real user-reported issue?

**Rating Guide:**
- **9-10:** Indistinguishable from real incident
- **7-8:** Realistic with minor issues
- **5-6:** Somewhat realistic but has noticeable problems
- **3-4:** Clearly synthetic/unrealistic
- **1-2:** Completely unrealistic

**What to Check:**
- Natural language (not overly formal or template-like)
- Appropriate level of technical detail
- Realistic user perspective
- Plausible error messages
- Contextually appropriate urgency

#### B. Consistency Check (Pass/Fail per Field)
**Check These Relationships:**

1. **Priority = f(Urgency, Impact)**
   - Does priority match the official ServiceNow matrix?
   - Example: High Impact + High Urgency = Critical Priority

2. **Category ↔ Subcategory**
   - Is subcategory valid for the category?
   - Example: "Email" subcategory under "Software" category ✓

3. **Category ↔ Assignment Group**
   - Does assignment group logically match category?
   - Example: "Database" category → "DBA Team" ✓

4. **Priority ↔ Resolution Time**
   - Do P1 incidents resolve faster than P5?
   - Is resolution time realistic for priority?

5. **Description ↔ Category/Priority**
   - Does the problem description match the assigned category?
   - Does severity in description match priority level?

6. **SLA Breach Logic**
   - If resolution_time > sla_deadline, is sla_breach = True?

#### C. Completeness Check (Pass/Fail)
**Required Fields (from ServiceNow docs):**
- ✓ incident_id
- ✓ short_description
- ✓ detailed_description
- ✓ priority
- ✓ urgency
- ✓ impact
- ✓ category
- ✓ subcategory
- ✓ state
- ✓ assignment_group
- ✓ created_at
- ✓ resolved_at
- ✓ contact_type
- ✓ caller/opened_by

**Check:**
- Are all required fields present?
- Are fields properly formatted?
- Are any fields empty/null that shouldn't be?

#### D. ServiceNow Compliance (Pass/Fail per Rule)
**Rules from Official Documentation:**

1. **Priority Naming:** Should use "1-Critical, 2-High, 3-Moderate, 4-Low, 5-Planning" OR "P1-P5" (both valid)

2. **Base Categories:** Must be one of: Inquiry/Help, Software, Hardware, Network, Database (or custom additions)

3. **Priority Matrix:** Must follow official ServiceNow lookup table

4. **States:** Must be: New, In Progress, On Hold, Resolved, or Closed

5. **Subcategories:** Must be valid for the category

---

## 🤖 LLM VALIDATION PROMPTS

### Prompt 1: Realism Evaluation
```
You are a ServiceNow ITSM expert evaluating synthetic incident data quality.

CONTEXT:
- ServiceNow is an enterprise IT Service Management platform
- Incidents are IT issues reported by users (employees)
- Real incidents range from simple (password resets) to critical (production outages)

TASK:
Evaluate the following incident for REALISM on a 1-10 scale.

INCIDENT DATA:
{incident_json}

SERVICENOW REFERENCE:
{servicenow_reference_excerpt}

EVALUATION CRITERIA:
1. Description naturalness (does it sound like a real user wrote it?)
2. Technical accuracy (are error messages plausible?)
3. Urgency/impact appropriateness (does severity match the problem?)
4. Contextual details (location, time, business impact mentioned naturally?)
5. Overall realism (could this be a real incident?)

Provide your evaluation in this JSON format:
{
  "realism_score": <1-10>,
  "strengths": ["list", "of", "strengths"],
  "weaknesses": ["list", "of", "issues"],
  "sounds_synthetic_because": "explanation if score < 7",
  "recommendation": "how to improve"
}

Be critical but fair. Real incidents vary in quality - some users write detailed descriptions, others are brief.
```

### Prompt 2: Consistency Validation
```
You are a data quality analyst validating ITSM incident field consistency.

TASK:
Check if all fields in this incident are internally consistent and follow ServiceNow logic.

INCIDENT DATA:
{incident_json}

SERVICENOW REFERENCE:
{servicenow_reference_excerpt}

CHECK THESE RELATIONSHIPS:

1. Priority Calculation
   - Given Impact: {impact}, Urgency: {urgency}
   - Expected Priority (from ServiceNow matrix): {expected_priority}
   - Actual Priority: {actual_priority}
   - ✓ PASS or ✗ FAIL?

2. Category-Subcategory Mapping
   - Category: {category}
   - Subcategory: {subcategory}
   - Is this a valid combination per ServiceNow standards? ✓ or ✗

3. Category-Assignment Group Logic
   - Category: {category}
   - Assignment Group: {assignment_group}
   - Does this make sense? (e.g., Database → DBA Team) ✓ or ✗

4. Priority-Resolution Time
   - Priority: {priority}
   - Resolution Time: {resolution_time} hours
   - Is this realistic? (P1 should be faster than P5) ✓ or ✗

5. Description-Category Alignment
   - Description mentions: {description_summary}
   - Assigned Category: {category}
   - Do they match? ✓ or ✗

6. SLA Breach Logic
   - Resolution Time: {resolution_time}h
   - SLA Deadline: {sla_due}h
   - SLA Breach Flag: {sla_breach}
   - Is breach flag correct? ✓ or ✗

Provide your evaluation in JSON format:
{
  "consistency_checks": {
    "priority_calculation": {"pass": true/false, "issue": "explanation if fail"},
    "category_subcategory": {"pass": true/false, "issue": ""},
    "category_assignment": {"pass": true/false, "issue": ""},
    "priority_resolution_time": {"pass": true/false, "issue": ""},
    "description_category": {"pass": true/false, "issue": ""},
    "sla_breach_logic": {"pass": true/false, "issue": ""}
  },
  "overall_consistent": true/false,
  "critical_issues": ["list of serious problems"],
  "minor_issues": ["list of small issues"]
}
```

### Prompt 3: Completeness & Compliance Check
```
You are a ServiceNow configuration auditor checking incident data completeness and compliance.

TASK:
Verify this incident has all required fields and follows ServiceNow standards.

INCIDENT DATA:
{incident_json}

SERVICENOW REQUIRED FIELDS:
- incident_id, short_description, detailed_description
- priority, urgency, impact
- category, subcategory
- state, assignment_group
- created_at, resolved_at
- contact_type, caller/opened_by

SERVICENOW COMPLIANCE RULES:
1. Priority must be one of: 1-Critical, 2-High, 3-Moderate, 4-Low, 5-Planning (or P1-P5)
2. Category must be valid (base system or custom)
3. State must be: New, In Progress, On Hold, Resolved, or Closed
4. Subcategory must match category
5. Priority must follow Impact × Urgency matrix

CHECK:
1. Are all required fields present? (Y/N for each)
2. Are fields properly formatted? (dates, enums, etc.)
3. Are any fields empty that shouldn't be?
4. Does it follow ServiceNow compliance rules?

Provide evaluation in JSON format:
{
  "completeness": {
    "all_required_fields_present": true/false,
    "missing_fields": ["list if any"],
    "improperly_formatted_fields": ["list if any"]
  },
  "compliance": {
    "priority_format_valid": true/false,
    "category_valid": true/false,
    "state_valid": true/false,
    "subcategory_valid": true/false,
    "priority_matrix_followed": true/false
  },
  "overall_pass": true/false,
  "issues_found": ["list of all issues"]
}
```

---

## 📈 VALIDATION WORKFLOW

### Step 1: Prepare Data (5 minutes)
```python
# Select 50 incidents stratified by priority
sample_incidents = select_stratified_sample(all_incidents, n=50)

# Load ServiceNow reference
with open('SERVICENOW_ITSM_REFERENCE.md') as f:
    servicenow_reference = f.read()
```

### Step 2: Run Validation (30 minutes)
```python
results = {
    'gpt4': [],
    'gemini': [],
    'claude': []
}

for incident in sample_incidents:
    # Call each LLM with all 3 prompts
    results['gpt4'].append(validate_with_gpt4(incident, servicenow_reference))
    results['gemini'].append(validate_with_gemini(incident, servicenow_reference))
    results['claude'].append(validate_with_claude(incident, servicenow_reference))
```

### Step 3: Aggregate Results (10 minutes)
```python
# Calculate metrics
avg_realism_score = mean([r['realism_score'] for r in all_results])
consistency_pass_rate = sum([r['overall_consistent'] for r in all_results]) / len(all_results)
completeness_pass_rate = sum([r['overall_pass'] for r in all_results]) / len(all_results)

# Find common issues
issue_categories = categorize_issues(all_results)
```

### Step 4: Generate Report (5 minutes)
```python
# Create validation report
report = {
    'summary_statistics': {...},
    'issues_by_category': {...},
    'model_agreement_analysis': {...},
    'recommendations': [...]
}

save_report('LLM_VALIDATION_REPORT.json')
```

---

## 📊 OUTPUT DELIVERABLES

### 1. Validation Results JSON
```json
{
  "validation_date": "2026-02-09",
  "sample_size": 50,
  "models_used": ["GPT-4o", "Gemini Pro", "Claude Opus"],
  
  "summary_metrics": {
    "average_realism_score": 7.8,
    "consistency_pass_rate": 0.94,
    "completeness_pass_rate": 1.00,
    "critical_issues_rate": 0.04
  },
  
  "model_comparison": {
    "gpt4_avg_realism": 7.9,
    "gemini_avg_realism": 7.6,
    "claude_avg_realism": 8.0,
    "inter_model_agreement": 0.82
  },
  
  "issues_found": {
    "high_priority": [...],
    "medium_priority": [...],
    "low_priority": [...]
  },
  
  "recommendations": [...]
}
```

### 2. Validation Report (Markdown)
- Executive summary
- Detailed findings
- Issue categories with examples
- Model-by-model comparison
- Actionable recommendations

### 3. Visualizations
- Realism score distribution (histogram)
- Consistency pass rates (bar chart)
- Issues by category (pie chart)
- Model agreement heatmap

---

## 🎯 DECISION CRITERIA

After validation, decide next steps:

### ✅ PASS (Proceed to Benchmark)
**Criteria:**
- Average realism ≥ 7.5/10
- Consistency pass rate ≥ 90%
- Completeness pass rate = 100%
- Critical issues < 5%
- Model agreement ≥ 75%

**Action:** Proceed with current dataset to benchmarking phase

### ⚠️ MINOR ISSUES (Quick Fixes)
**Criteria:**
- Average realism 6.5-7.5
- Consistency pass rate 85-90%
- Critical issues 5-10%

**Action:** Fix identified issues, re-validate subset

### ❌ FAIL (Major Revisions Needed)
**Criteria:**
- Average realism < 6.5/10
- Consistency pass rate < 85%
- Critical issues > 10%

**Action:** Revise incident generator, regenerate data, full re-validation

---

## 💻 IMPLEMENTATION TIMELINE

### Week 1, Days 1-2: Validation Execution
- **Day 1 Morning:** Prepare sample (50 incidents)
- **Day 1 Afternoon:** Run GPT-4 validation
- **Day 2 Morning:** Run Gemini & Claude validation
- **Day 2 Afternoon:** Aggregate results

### Week 1, Days 3-4: Analysis & Reporting
- **Day 3:** Analyze results, categorize issues
- **Day 4:** Generate report, create visualizations

### Week 1, Day 5: Presentation & Decision
- Present findings to mentor
- Decide: Proceed vs. Fix vs. Major revision
- Plan next steps

---

## 🔧 TOOLS & CODE NEEDED

### Python Scripts:
1. `sample_selector.py` - Stratified sampling
2. `llm_validator.py` - API calls to GPT-4, Gemini, Claude
3. `results_aggregator.py` - Combine and analyze results
4. `report_generator.py` - Create markdown report
5. `visualization_generator.py` - Create charts

### API Keys Required:
- OpenAI API key (GPT-4)
- Google AI API key (Gemini)
- Anthropic API key (Claude)

### Dependencies:
```
openai
google-generativeai
anthropic
pandas
matplotlib
seaborn
```

---

## 📝 NEXT STEPS AFTER VALIDATION

### If PASS:
1. ✓ Data validated
2. → Generate larger dataset (1000-5000 incidents)
3. → Create KB articles
4. → Build ITSM simulation pipeline
5. → Start benchmarking LLM triage performance

### If MINOR ISSUES:
1. Fix identified problems in generator
2. Regenerate affected incidents
3. Quick re-validation (10-20 incidents)
4. Proceed to scale-up

### If FAIL:
1. Analyze root causes
2. Redesign generator templates
3. Regenerate full dataset
4. Full re-validation
5. Iterate until pass

---

## 🎓 LEARNING OBJECTIVES

This validation achieves:
- ✓ Data quality assurance before benchmark development
- ✓ Multi-model evaluation (reduces single-model bias)
- ✓ ServiceNow compliance verification
- ✓ Actionable feedback for improvement
- ✓ Foundation for future data generation
- ✓ Demonstrates rigorous research methodology

---

**Ready to Execute:** This plan is comprehensive and ready to implement immediately once API keys are available.
