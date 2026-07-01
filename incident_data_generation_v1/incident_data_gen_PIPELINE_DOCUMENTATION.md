# Synthetic ITSM Incident Dataset Generation Pipeline
## Comprehensive Documentation for Research Paper

---

## 1. Overview

This document describes the end-to-end pipeline for generating a high-quality synthetic IT Service Management (ITSM) incident dataset from real-world ServiceNow incident summarization records. The pipeline transforms raw operational data into a validated, PII-free synthetic dataset suitable for open-source research benchmarking.

**Pipeline Goal:** Generate ~300 realistic, PII-free synthetic ITSM incident records with 43 structured fields each, derived from real incident patterns across multiple enterprise customers.

**LLM Model Used:** GPT-5.2 (for all LLM-based processing stages)

---

## 2. Pipeline Architecture

```
Phase 1: Data Extraction        → save_raw_incidents.py
Phase 2: LLM Field Extraction   → llm_extractor_final.py
Phase 3: Field Standardization   → standardize_incidents_fixed.py
Phase 4: Clustering & Sampling   → cluster_incidents_v2.py
Phase 5: Synthetic Generation    → generate_synthetic.py
Phase 6: Rule-Based Validation   → validate_synthetic_dataset.py
Phase 7: LLM Quality Judging    → llm_judge_synthetic.py
Phase 8: Auto-Remediation        → auto_fix_synthetic_issues.py
Phase 9: Post-Fix Validation     → validate_fixed_dataset.py
Phase 10: Research Visualizations → visualize_final_dataset.py
```

---

## 3. Detailed Phase Descriptions

### Phase 1: Raw Data Extraction
**Script:** `save_raw_incidents.py`

| Attribute | Detail |
|-----------|--------|
| **Input** | AIDE platform API (live ServiceNow `sys_generative_ai_log_ext_staging` table) |
| **Output** | `raw_data/<customer>/raw_incidents_<customer>.json` (one JSON file per customer) |
| **Processing** | API-based extraction with date-range chunking |

**What it does:**
- Connects to the AIDE (AI Data Engine) platform to read real incident summarization records from multiple enterprise customer tenants.
- Fetches data in 1-month date-range chunks with a 2.5-minute timeout per chunk to prevent API overload.
- Filters records by `skill_config_id == 'Incident summarization'` to isolate incident-related AI interactions.
- Each record contains a `prompt` field (the original incident text sent to the AI) and a `response` field (the AI-generated summary), along with metadata columns.

**Data at this stage:**
- Raw, unstructured text containing incident descriptions, resolutions, and AI summaries.
- Contains real PII (names, emails, phone numbers, locations, company identifiers).
- Fields are embedded within free-text `prompt` and `response` strings — not yet structured.

**Key parameters:**
- `limit=200` records per API chunk (to avoid timeouts)
- `months_per_chunk=1` (1-month windows)
- `delay=2s` between chunks, `5s` between customers
- Auto-discovers available date ranges per customer

**Why this approach:**
- Chunked extraction with timeouts prevents AIDE platform crashes on large data pulls.
- Auto-discovery of date ranges avoids querying empty time periods, reducing unnecessary API calls.
- Per-customer isolation enables selective reprocessing if individual customer extractions fail.

---

### Phase 2: LLM-Based Field Extraction
**Script:** `llm_extractor_final.py`

| Attribute | Detail |
|-----------|--------|
| **Input** | `raw_data/<customer>/raw_incidents_<customer>.json` |
| **Output** | `extracted_data/<customer>/extracted_incidents.json` (structured JSON per customer) |
| **LLM Model** | GPT-5.2 |

**What it does:**
- Reads the raw JSON files (containing unstructured `prompt` and `response` text).
- Applies a **smart filter** to skip records that lack ITSM-relevant content (e.g., test records, non-incident data).
- Sends each qualifying record to GPT-5.2 with a detailed extraction prompt instructing it to identify and extract **43 structured ITSM fields** from the free text.
- The LLM extracts only explicitly stated information — it does not infer or fabricate field values.
- Fields not found in the source text are set to `null`.

**43 Extracted Fields:**
1. **Core Description:** `short_description`, `detailed_description`
2. **Categorization:** `category`, `subcategory`, `priority`, `urgency`, `impact`, `severity`
3. **Status/Lifecycle:** `state`, `closure_code`
4. **Assignment:** `assignment_group`, `assigned_to`, `resolved_by`, `opened_by`
5. **Affected Parties:** `affected_user`, `contact_type`
6. **Location/Org:** `location`, `department`
7. **Technical:** `affected_ci`, `affected_ci_id`, `business_service`
8. **Resolution:** `resolution_notes`, `root_cause`, `workaround`, `reasoning`, `evidence`, `error_messages`
9. **Arrays:** `work_notes`, `comments`, `activities`, `steps_to_reproduce`
10. **Related Records:** `related_incidents`, `related_kb_articles`, `related_changes`, `related_problems`
11. **SLA/Tracking:** `sla_breach`, `sla_due`, `reassignment_count`, `escalated`, `escalation_count`
12. **Timestamps:** `opened_at`, `resolved_at`, `closed_at`

**Smart Filter (pre-LLM screening):**
- Checks for minimum text length (≥50 characters).
- Scans for ITSM-relevant keywords (30+ terms including "incident", "priority", "resolution", "ticket", etc.).
- Requires keyword count ≥1 and quality score ≥2 to pass.
- Purpose: Avoid wasting LLM calls on irrelevant records (e.g., test data, non-incident logs).

**Data transformation:**
```
Before: {"prompt": "The user John Smith from NYC office reported that...", "response": "Incident resolved by..."}
After:  {"short_description": "Email access failure", "category": "Software", "priority": "P2", ...43 fields}
```

**Why LLM extraction (vs. regex/rule-based):**
- Incident text is highly unstructured, with inconsistent formatting across customers and time periods.
- Rule-based parsers fail on varied phrasings (e.g., "Priority: High" vs. "This is a P2 issue" vs. "high-priority matter").
- GPT-5.2 achieves high extraction accuracy across diverse text formats without requiring per-customer parser customization.
- The model handles implicit field values (e.g., inferring `contact_type: "Email"` from "the user emailed to report...").

---

### Phase 3: Field Standardization
**Script:** `standardize_incidents_fixed.py`

| Attribute | Detail |
|-----------|--------|
| **Input** | `extracted_data/<customer>/extracted_incidents.json` |
| **Output** | `standardized_data/<customer>/standardized_incidents.json` + `standardized_data/all_standardized_incidents.json` (master file) |
| **LLM Model** | GPT-5.2 |

**What it does:**
- Reads all extracted incident records across all customers.
- For each record, sends the **complete record** (all non-null fields) to GPT-5.2.
- The LLM standardizes exactly **6 classification fields** against predefined taxonomies:
  - `category` → Mapped to one of 14 standard categories (e.g., Software, Hardware, Network, Cloud, Security, etc.)
  - `subcategory` → Mapped to matching subcategories within the chosen category
  - `impact` → Standardized to "1-High", "2-Medium", or "3-Low"
  - `urgency` → Standardized to "1-High", "2-Medium", or "3-Low"
  - `priority` → Standardized to P1-Critical through P5-Planning using Impact × Urgency matrix
  - `assignment_group` → Mapped to one of 35 standard support groups
- All original fields are preserved; only the 6 classification fields are updated.
- Saves per-customer files and a master file combining all customers.

**Standard Taxonomy (14 Categories):**
| Category | Example Subcategories |
|----------|----------------------|
| Software | Application Crash, Update/Patch, Licensing, Performance |
| Hardware | Laptop, Desktop, Monitor, Storage, Mobile Device |
| Network | VPN, WiFi, DNS, Firewall, Load Balancer |
| Database | Connectivity, Performance, Backup/Recovery |
| Cloud | AWS, Azure, GCP, SaaS, Container/Kubernetes |
| Identity/Access Management | Active Directory, SSO, MFA, Password Reset |
| Telephony/VoIP | Desk Phone, Softphone, Conference Bridge |
| Backup/Recovery | Backup Failure, Disaster Recovery, Snapshot |
| Printing | Network Printer, Print Queue, Print Driver |
| Mobile Device Management | MDM Enrollment, App Deployment, BYOD |
| Inquiry/Help | General, How-To, Training, Onboarding |
| Request | Access Request, Hardware Request, License Request |
| Security | Malware, Phishing, Data Breach, Vulnerability |
| Other | Miscellaneous, Uncategorized |

**Priority Matrix Used:**
```
              Urgency: 1-High    2-Medium   3-Low
Impact:
1-High                P1 (1)     P2 (2)     P3 (3)
2-Medium              P2 (2)     P3 (3)     P4 (4)
3-Low                 P3 (3)     P4 (4)     P5 (5)
```

**Why LLM standardization (vs. rule-based mapping):**
- Extracted values are highly inconsistent across customers (e.g., "Ntwk" vs. "Network" vs. "Network Infrastructure" vs. "LAN/WAN").
- Simple string matching or lookup tables miss synonyms, abbreviations, and context-dependent categorizations.
- GPT-5.2 uses the full incident context (description, resolution, CI details) to make informed categorization decisions — not just the raw field value.
- The Impact × Urgency priority matrix ensures logically consistent priority assignments.

**LLM-added metadata fields (not real ITSM fields):**
- `standardization_status`: "standardized" or "already_complete"
- `standardization_date`: ISO timestamp
- `standardization_reasoning`: Brief explanation of classification decisions

---

### Phase 4: Clustering & Stratified Sampling
**Script:** `cluster_incidents_v2.py`

| Attribute | Detail |
|-----------|--------|
| **Input** | `standardized_data/all_standardized_incidents.json` (master file with all standardized records) |
| **Output** | `standardized_data/clusters/` directory containing cluster files, seed incidents, analysis JSON, CSV, summary, and 4 visualizations |
| **LLM Model** | None (algorithmic only) |

**What it does:**
- Loads all standardized incidents from the master file.
- Clusters incidents by the composite key: **(Category + Subcategory + Priority)**.
- For each cluster, performs **stratified sampling** to select 3-5 representative seed incidents.
- Seed selection prioritizes records with higher field completeness and longer descriptions.
- Classifies clusters by quality: "excellent" (10+), "good" (5-9), "sufficient" (3-4), "insufficient" (1-2).
- Only clusters with ≥3 incidents are marked "ready for synthesis".
- Saves individual cluster JSON files with seed incidents for the generation phase.

**Clustering rationale:**
- The three-attribute key (Category × Subcategory × Priority) captures the essential characteristics of an ITSM incident type.
- Incidents within the same cluster share similar technical domain, problem scope, and business urgency.
- This ensures synthetic records are generated with realistic proportional distribution across incident types.

**Output structure:**
```
clusters/
├── cluster_analysis.json          # Full analysis with statistics
├── cluster_distribution.csv       # Tabular distribution data
├── cluster_summary.json           # Summary for generation script
├── seed_incidents/
│   ├── Software_Application_P2.json
│   ├── Network_VPN_P3.json
│   └── ... (one file per cluster)
└── visualizations/
    ├── 1_top_clusters_bar_chart.png
    ├── 2_quality_pie_chart.png
    ├── 3_size_histogram.png
    └── 4_category_distribution.png
```

**Visualizations generated (4):**
1. **Top 20 Clusters Bar Chart** — Cluster sizes with quality color-coding
2. **Quality Pie Chart** — Distribution of good/small/tiny clusters
3. **Cluster Size Histogram** — Distribution with statistics overlay
4. **Category Distribution** — Incident count by top-level category

**Why clustering before generation (vs. random sampling or direct generation):**
- Random sampling would produce synthetic records biased toward the most common incident types.
- Clustering ensures coverage of diverse incident scenarios, including less frequent but important types (e.g., Security incidents, Database issues).
- Stratified seed selection provides the LLM with high-quality examples representative of each cluster's characteristics.
- Proportional scaling (Phase 5) ensures the synthetic dataset reflects the real-world distribution of incident types.

---

### Phase 5: Synthetic Incident Generation
**Script:** `generate_synthetic.py`

| Attribute | Detail |
|-----------|--------|
| **Input** | `standardized_data/clusters/cluster_summary.json` + individual seed incident files |
| **Output** | `standardized_data/synthetic_data/synthetic_incidents.json` + `generation_log.json` |
| **LLM Model** | GPT-5.2 |

**What it does:**
- Loads the cluster summary to identify clusters ready for synthesis (≥3 seed incidents).
- Calculates **proportional record allocation** per cluster to reach the target of ~300 total synthetic records.
  - Larger clusters (more seed incidents) receive proportionally more synthetic records.
  - Every qualifying cluster gets at least 1 synthetic record.
- For each cluster × variation, sends 3-5 seed incidents to GPT-5.2 with a comprehensive generation prompt.
- The LLM generates **one complete synthetic incident** per call with all 43 fields filled.
- Each variation uses a `variation_index` to enforce distinct scenarios within the same cluster.

**Generation prompt enforces:**
1. **Zero PII:** All names, emails, phones, IPs, company names replaced with specified dummy values.
2. **Complete fields:** All 43 fields must have realistic values (null only if logically impossible).
3. **Narrative coherence:** Resolution must match the problem; work notes show logical investigation progression; timestamps are sequential.
4. **Diversity:** Each variation must present a distinctly different technical scenario, symptoms, root cause, and resolution.
5. **Realism:** Production-quality ITSM terminology, realistic error messages, plausible troubleshooting steps.

**PII replacement rules (enforced in prompt):**
| PII Type | Dummy Format |
|----------|-------------|
| Names | "John Smith", "Jane Doe", "Robert Johnson", etc. |
| Emails | "user1@company.com", "john.smith@company.com" |
| Phone numbers | "+1-555-0100", "555-1234" (555 prefix = fiction) |
| Locations | "Building A - Floor 3", "Remote Office", "Main Campus" |
| Companies | "ACME Corporation", "TechCorp Inc.", "Global Systems" |
| IPs | Private ranges: 192.168.x.x, 10.0.x.x, 172.16.x.x |
| Server names | "PROD-SRV-01", "DB-SERVER-02", "APP-HOST-03" |
| Asset IDs | "AST-12345", "HW-00678", "SW-LIC-456" |

**Scaling mechanism:**
```
Target: 300 records
Allocation: proportional to cluster seed count
Example:
  Cluster A (10 seeds) → generates 15 records
  Cluster B (3 seeds)  → generates 5 records
  Cluster C (5 seeds)  → generates 8 records
  ... balanced to sum to 300
```

**Why LLM-based generation (vs. statistical/template methods):**
- **Template-based methods** produce formulaic records that lack natural language variation and are easily distinguishable from real data.
- **Statistical methods** (e.g., SDV, CTGAN) work well for tabular data but cannot generate coherent multi-paragraph text fields (descriptions, resolution notes, work notes) that maintain logical narrative consistency.
- **LLM generation with seed examples** combines the structural fidelity of template approaches with the linguistic naturalness of neural text generation.
- GPT-5.2 can maintain cross-field consistency (e.g., ensuring resolution notes reference the same error messages mentioned in the description) — something statistical methods cannot achieve.

---

### Phase 6: Rule-Based Validation
**Script:** `validate_synthetic_dataset.py`

| Attribute | Detail |
|-----------|--------|
| **Input** | `standardized_data/synthetic_data/synthetic_incidents.json` |
| **Output** | `validation/validation_report.json` + `validation/validation_summary.txt` + 6 visualizations |
| **LLM Model** | None (regex and rule-based) |

**What it does:**
- Loads all synthetic records and runs three categories of automated checks:

**A. PII Detection (regex-based):**
- Scans all text fields for patterns indicating real PII leakage:
  - Real email addresses (excluding dummy @company.com patterns)
  - Real phone numbers (excluding 555-prefix dummy numbers)
  - Social Security Numbers (XXX-XX-XXXX pattern)
  - Public IP addresses (excluding private ranges 10.x, 172.16-31.x, 192.168.x)
- Flags records with detected PII for remediation.

**B. Field Completeness:**
- Checks each record for presence and non-null values of all required fields.
- Calculates fill rate per record and overall dataset completeness.
- Threshold: 85% field completeness per record.

**C. Data Quality:**
- Validates priority format (P1-P5)
- Validates state values ("Resolved", "Closed", etc.)
- Checks timestamp format and logical ordering (opened < resolved < closed)
- Validates minimum content length for description fields
- Checks array fields (work_notes, comments, activities) are non-empty

**Visualizations generated (6):**
1. Field completeness histogram with threshold line
2. Quality score distribution
3. Category distribution
4. Priority distribution
5. Cluster coverage chart
6. PII detection results

**Why rule-based validation first (before LLM judging):**
- Fast and deterministic — processes hundreds of records in seconds.
- PII regex detection catches patterns that LLMs might miss or inconsistently flag.
- Establishes quantitative baselines (completeness %, quality scores) before the more expensive LLM evaluation.
- Provides structured, actionable findings for automated remediation.

---

### Phase 7: LLM Quality Judging
**Script:** `llm_judge_synthetic.py`

| Attribute | Detail |
|-----------|--------|
| **Input** | `standardized_data/synthetic_data/synthetic_incidents.json` |
| **Output** | `validation/llm_judge_report.json` + `validation/llm_judge_summary.txt` |
| **LLM Model** | GPT-5.2 |

**What it does:**
- Sends each synthetic record to GPT-5.2 for qualitative evaluation across **8 dimensions**:

| Dimension | Weight | What It Measures |
|-----------|--------|-----------------|
| Realism | 1.0 | Does this look like a real ITSM incident? |
| Technical Accuracy | 1.0 | Are error messages, symptoms, and resolutions technically plausible? |
| Narrative Coherence | 1.2 | Do description, work notes, and resolution tell a consistent story? |
| Diversity | 0.8 | Is this sufficiently different from other records? |
| Field Quality | 1.0 | Are all fields filled with appropriate, realistic values? |
| Professional Writing | 0.8 | Does the language match IT professional writing style? |
| Training Usability | 1.2 | Would this be useful for training ML models? |
| PII Safety | 1.5 | Is the record free of real PII? (Highest weight) |

- Each dimension scored 1-10 with detailed reasoning.
- Weighted aggregate score computed per record.
- Records ranked by quality; low-scoring records flagged for remediation.

**Why LLM-as-judge (vs. human evaluation only):**
- Scales to hundreds of records without reviewer fatigue.
- Provides consistent, multi-dimensional scoring with documented reasoning.
- PII safety dimension (weight 1.5) gives highest priority to privacy compliance.
- Human review is recommended as a supplementary check but is impractical as the sole validation method at scale.
- Prior research (Zheng et al., 2023 — "Judging LLM-as-a-Judge") demonstrates strong correlation between LLM judgments and human preferences.

---

### Phase 8: Automated Remediation
**Script:** `auto_fix_synthetic_issues.py`

| Attribute | Detail |
|-----------|--------|
| **Input** | `standardized_data/synthetic_data/synthetic_incidents.json` + `validation/validation_report.json` + `validation/llm_judge_report.json` |
| **Output** | `updated_synthetic_dataset/synthetic_incidents_fixed.json` + fix logs |
| **LLM Model** | GPT-5.2 |

**What it does:**
- Reads both validation reports (rule-based + LLM judge).
- Identifies records meeting remediation criteria:
  - Quality score < 60%
  - LLM judge score < 6.0
  - Field completeness < 75%
  - Detected PII
- Creates targeted fix prompts specifying only the problematic fields/issues.
- Sends each flagged record to GPT-5.2 with instructions to fix specific issues while preserving narrative coherence and logical consistency.
- Uses deep comparison (via `json.dumps`) to verify fixes were actually applied.
- Saves all records (fixed + unchanged) to the updated dataset.
- Includes retry logic with exponential backoff for reliability.

**Fix approach:**
- Only touches problematic records — unchanged records pass through untouched.
- Fixes are targeted (e.g., "fill empty resolution_notes" or "replace detected real email") rather than regenerating entire records.
- Preserves the original narrative and technical context.

**Why automated remediation (vs. regeneration):**
- Regenerating flagged records from scratch wastes the good content already present.
- Targeted fixes maintain narrative continuity with surrounding fields.
- Deep comparison ensures fixes are genuine (not no-ops).
- Exponential backoff handles transient API failures gracefully.

---

### Phase 9: Post-Fix Validation
**Script:** `validate_fixed_dataset.py`

| Attribute | Detail |
|-----------|--------|
| **Input** | Original synthetic dataset + Fixed synthetic dataset |
| **Output** | Before/after comparison report + 4 comparison visualizations |
| **LLM Model** | None |

**What it does:**
- Runs the same validation checks on the fixed dataset.
- Compares metrics before and after remediation.
- Generates delta analysis showing improvement per metric.

**Visualizations generated (4):**
1. **Metrics Comparison** — Grouped bars: PII rate, completeness, quality (before vs. after)
2. **Fill Rate Comparison** — Side-by-side histograms
3. **Quality Score Comparison** — Side-by-side histograms
4. **Improvement Delta** — Horizontal bar showing +/- change per metric

---

### Phase 10: Research Visualizations
**Script:** `visualize_final_dataset.py`

| Attribute | Detail |
|-----------|--------|
| **Input** | Final validated synthetic dataset |
| **Output** | `research_visualizations/` directory with 8 publication-quality figures |
| **LLM Model** | None |

**Visualizations generated (8):**
1. **Category Distribution** — Bar chart of incident categories
2. **Priority Distribution** — Donut chart with percentage labels
3. **Top 20 Subcategories** — Horizontal bar chart
4. **Category × Priority Heatmap** — Cross-dimensional pattern analysis
5. **Assignment Group Distribution** — Top groups by frequency
6. **Contact Type Distribution** — How incidents were reported
7. **Impact × Urgency Matrix** — Validates priority consistency
8. **Dataset Summary Card** — Single overview figure with all key statistics

All figures: 300 DPI, properly labeled axes, legends, value annotations, publication-ready formatting.

---

## 4. Data Flow Summary

```
┌─────────────────────────────────────────────────────────────────────┐
│ AIDE Platform (Real ServiceNow Data)                                │
│ └─ sys_generative_ai_log_ext_staging table                         │
│    └─ skill_config_id = 'Incident summarization'                   │
└───────────────────────────────┬─────────────────────────────────────┘
                                │ Phase 1: save_raw_incidents.py
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│ raw_data/<customer>/raw_incidents_<customer>.json                   │
│ └─ Unstructured text (prompt + response) with real PII             │
│    Records: ~1,500+ across 19 enterprise customers                 │
└───────────────────────────────┬─────────────────────────────────────┘
                                │ Phase 2: llm_extractor_final.py (GPT-5.2)
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│ extracted_data/<customer>/extracted_incidents.json                  │
│ └─ 43 structured fields per record (nulls for missing fields)      │
│    Still contains original PII from source text                    │
└───────────────────────────────┬─────────────────────────────────────┘
                                │ Phase 3: standardize_incidents_fixed.py (GPT-5.2)
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│ standardized_data/all_standardized_incidents.json                   │
│ └─ 6 classification fields standardized against taxonomies         │
│    1,499 records, all fields preserved + standardized values       │
└───────────────────────────────┬─────────────────────────────────────┘
                                │ Phase 4: cluster_incidents_v2.py (algorithmic)
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│ standardized_data/clusters/                                         │
│ └─ Clusters by (Category × Subcategory × Priority)                 │
│    3-5 seed incidents per qualifying cluster                       │
│    + 4 cluster analysis visualizations                             │
└───────────────────────────────┬─────────────────────────────────────┘
                                │ Phase 5: generate_synthetic.py (GPT-5.2)
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│ synthetic_data/synthetic_incidents.json                              │
│ └─ ~300 synthetic records, all PII replaced with dummy values      │
│    43 fields per record, narrative-coherent, diverse scenarios      │
└───────────────────────────────┬─────────────────────────────────────┘
                                │ Phases 6-8: Validate → Judge → Fix
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│ updated_synthetic_dataset/synthetic_incidents_fixed.json             │
│ └─ Final validated, PII-free synthetic ITSM incident dataset       │
│    Publication-ready with quality scores and 18+ visualizations    │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 5. Methodological Justifications

### 5.1 Why GPT-5.2 for All LLM Stages?

Using a single high-capability model across all stages ensures:
- **Consistency:** The same model's understanding of ITSM terminology and incident structure is applied uniformly.
- **Quality ceiling:** GPT-5.2 represents the state-of-the-art in instruction following and structured output generation.
- **Reproducibility:** A single model version simplifies reproducibility documentation.

### 5.2 Why LLM Extraction Over Regex/NLP Parsers?

| Approach | Strengths | Weaknesses |
|----------|-----------|------------|
| Regex parsing | Fast, deterministic | Brittle; fails on format variations |
| NER + rule-based | Handles some variation | Cannot extract 43+ fields from unstructured text |
| LLM extraction | Handles arbitrary formats; extracts all fields; understands context | Slower, more expensive |

Real-world incident data from 19 different enterprise tenants exhibits extreme format heterogeneity. LLM extraction achieves robust cross-customer generalization without per-customer parser development.

### 5.3 Why Three-Attribute Clustering (Category × Subcategory × Priority)?

This composite key captures the three essential dimensions of an ITSM incident type:
- **Category + Subcategory:** The technical domain and specific problem type
- **Priority:** The business criticality and response urgency

Alternative clustering approaches considered:
| Approach | Why Rejected |
|----------|-------------|
| Text embedding clustering (k-means, DBSCAN) | Clusters may not align with ITSM-meaningful categories; harder to interpret and label |
| Category-only clustering | Too coarse — conflates P1-Critical and P5-Planning incidents within the same category |
| Full-field clustering | Too granular — creates thousands of micro-clusters with insufficient seeds |

The three-attribute approach produces interpretable, ITSM-meaningful clusters with sufficient incidents per cluster for quality seed sampling.

### 5.4 Why LLM Generation Over Statistical/GAN Methods?

| Method | Tabular Fields | Text Fields | Cross-Field Coherence |
|--------|---------------|-------------|----------------------|
| CTGAN/SDV | ✅ Good | ❌ Cannot generate | ❌ Limited |
| GPT-2/3 fine-tuned | ⚠️ Possible | ✅ Good | ⚠️ Inconsistent |
| Template filling | ✅ Exact | ❌ Formulaic | ✅ By design |
| LLM with seed examples | ✅ Good | ✅ Natural | ✅ Strong |

ITSM incidents require **both** structured fields (category, priority, timestamps) **and** coherent natural language narratives (descriptions, resolution notes, work notes). Only LLM-based generation with seed examples can produce records that are simultaneously structurally valid and narratively coherent.

### 5.5 Why Multi-Layer Validation?

Single-method validation is insufficient for synthetic data quality assurance:

| Validation Layer | What It Catches | What It Misses |
|-----------------|-----------------|----------------|
| Rule-based (regex) | PII patterns, missing fields, format errors | Semantic issues, unrealistic scenarios |
| LLM judging | Realism, coherence, technical accuracy | Subtle PII, exact format compliance |
| Automated fixes | Addresses both layers' findings | May introduce new issues |
| Post-fix validation | Confirms improvements | — |

The layered approach provides defense-in-depth: deterministic checks catch structural issues, LLM evaluation catches semantic issues, and automated remediation addresses both.

### 5.6 Why Seed-Based Generation (vs. Zero-Shot)?

Providing 3-5 real incident examples (seeds) per cluster to the LLM:
- **Grounds** generation in real-world patterns, terminology, and incident workflows.
- **Reduces hallucination** — the model follows observed patterns rather than inventing implausible scenarios.
- **Preserves domain authenticity** — generated records reflect actual enterprise IT operations.
- **Enables diversity control** — the `variation_index` parameter forces the model to produce distinct scenarios while staying within the cluster's domain.

---

## 6. Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Per-customer extraction → single master file | Enables incremental processing; failure in one customer doesn't affect others |
| Standardize before clustering | Ensures consistent category/priority values for meaningful clustering |
| Min 3 seeds per cluster | Below 3, the LLM lacks sufficient patterns to generate realistic variants |
| Proportional scaling to 300 | Maintains natural distribution while providing sufficient data volume |
| PII rules in generation prompt | Prevention is more reliable than post-hoc detection and removal |
| Multiple validation passes | Defense-in-depth ensures no single failure mode compromises dataset quality |
| Targeted fixes (not regeneration) | Preserves good content; only repairs specific deficiencies |

---

## 7. Output Dataset Specification

**Final dataset:** `updated_synthetic_dataset/synthetic_incidents_fixed.json`

| Property | Value |
|----------|-------|
| Target record count | ~300 |
| Fields per record | 43 ITSM fields + metadata |
| PII status | All replaced with dummy values |
| Validation | Rule-based + LLM-judged + auto-fixed |
| Format | JSON (nested structure with `metadata` and `incident_data`) |
| Categories covered | 14 standard ITSM categories |
| Priority distribution | P1 through P5 |
| Customers represented | 19 enterprise tenants (anonymized) |

**Record structure:**
```json
{
  "metadata": {
    "source_cluster": "Software_Application_P2",
    "generation_date": "2026-03-04T...",
    "generation_model": "gpt-5.2",
    "is_synthetic": true,
    "variation_index": 0,
    "total_variations": 9,
    "seed_count": 5
  },
  "incident_data": {
    "short_description": "...",
    "detailed_description": "...",
    "category": "Software",
    "subcategory": "Application",
    "priority": "P2-High (2)",
    ... (43 fields total)
  }
}
```

---

## 8. Visualization Summary

| Phase | Script | Count | Description |
|-------|--------|-------|-------------|
| 4 | cluster_incidents_v2.py | 4 | Cluster analysis (bars, pie, histogram, categories) |
| 6 | validate_synthetic_dataset.py | 6 | Validation metrics (completeness, quality, PII, distributions) |
| 9 | validate_fixed_dataset.py | 4 | Before/after comparison (metrics, fill rate, quality, delta) |
| 10 | visualize_final_dataset.py | 8 | Research-grade (heatmap, matrix, distributions, summary card) |
| **Total** | | **22** | **Publication-ready at 300 DPI** |

---

## 9. Reproducibility Notes

- **LLM Model:** GPT-5.2 via AIDE platform API
- **Temperature:** 0.1 for extraction/standardization (deterministic), 0.5 for judging/fixing (balanced), 0.7 for generation (creative)
- **Retry logic:** Exponential backoff (3 attempts) on all LLM calls
- **Rate limiting:** 0.5-1.5s delays between API calls
- **Random seed:** Used in stratified sampling (cluster_incidents_v2.py) for reproducible seed selection
- **All scripts:** Self-contained with clear input/output paths; can be re-run independently

---

## 10. Comparison with Alternative Approaches

| Criterion | This Pipeline | Pure Statistical (CTGAN) | Template-Based | Manual Creation |
|-----------|--------------|-------------------------|----------------|-----------------|
| Text field quality | ✅ Natural, coherent | ❌ Cannot generate text | ⚠️ Formulaic | ✅ High quality |
| Scalability | ✅ ~300 records/run | ✅ Unlimited | ✅ Unlimited | ❌ ~10-20 records |
| Cross-field consistency | ✅ Narrative coherence | ❌ Independent fields | ⚠️ Template-dependent | ✅ Human-verified |
| PII safety | ✅ Multi-layer | ✅ No source PII | ✅ No source PII | ⚠️ Human error risk |
| Domain authenticity | ✅ Grounded in real data | ⚠️ Statistical patterns | ❌ Generic | ✅ Expert knowledge |
| Diversity | ✅ Variation-controlled | ✅ Statistical sampling | ❌ Limited | ❌ Limited |
| Cost | ⚠️ LLM API costs | ✅ Free after training | ✅ Free | ❌ Expert labor costs |
| Reproducibility | ✅ Documented pipeline | ✅ Seed-based | ✅ Deterministic | ❌ Subjective |

---

*This documentation covers the complete synthetic ITSM incident dataset generation pipeline. All scripts, configurations, and methodological decisions are designed for reproducibility and research-grade quality.*
