# ITSM Synthetic Incident Data Generation Pipeline — V2

## Comprehensive Documentation

> **Purpose**: Generate a high-quality, privacy-safe synthetic dataset of 1,000 ITSM (IT Service Management) incident records suitable for benchmarking AI systems. The pipeline starts from real ServiceNow incident summarization data across 100 enterprise customers and produces fully synthetic records that are realistic, diverse, internally consistent, and free of traceable PII.

---

## Table of Contents

1. [Pipeline Overview](#1-pipeline-overview)
2. [Architecture Diagram](#2-architecture-diagram)
3. [Directory Structure](#3-directory-structure)
4. [Stage 0 — Data Exploration](#stage-0--data-exploration)
5. [Stage 1 — Raw Data Collection](#stage-1--raw-data-collection)
6. [Stage 2 — Field Extraction](#stage-2--field-extraction)
7. [Stage 3 — Extraction Validation](#stage-3--extraction-validation)
8. [Stage 4 — Field Exploration](#stage-4--field-exploration)
9. [Stage 5 — Standardization](#stage-5--standardization)
10. [Stage 6 — Standardized Data Visualization](#stage-6--standardized-data-visualization)
11. [Stage 7 — Embedding & Clustering](#stage-7--embedding--clustering)
12. [Stage 8 — Stratified Sampling](#stage-8--stratified-sampling)
13. [Stage 9 — Synthetic Generation](#stage-9--synthetic-generation)
14. [Stage 10 — Synthetic Visualization](#stage-10--synthetic-visualization)
15. [Stage 11 — Synthetic Validation](#stage-11--synthetic-validation)
16. [Stage 12 — Auto-Fix](#stage-12--auto-fix)
17. [Stage 13 — Re-Validation & Comparison](#stage-13--re-validation--comparison)
18. [Execution Order Summary](#execution-order-summary)
19. [Key Design Decisions](#key-design-decisions)
20. [Models & Infrastructure](#models--infrastructure)

---

## 1. Pipeline Overview

The pipeline transforms raw ITSM incident summarization data from 100 real enterprise customers into 1,000 high-quality synthetic incidents through a 13-stage process:

```
Real Customer Data → Extract → Validate → Standardize → Cluster → Sample → Generate → Validate → Fix → Final Dataset
```

**Key principles:**
- **Privacy-first**: All real PII is replaced; traceability is checked and remediated
- **Quality-gated**: Every stage has validation; bad records are filtered or flagged
- **Resume-safe**: Long-running scripts checkpoint progress and can resume from interruption
- **Research-grade**: All outputs include detailed reports, statistics, and visualizations

---

## 2. Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        ITSM SYNTHETIC DATA PIPELINE V2                      │
└─────────────────────────────────────────────────────────────────────────────┘

  ┌──────────────────┐
  │  AIDE Platform    │  100 customers × ~500-5000 records each
  │  (Real ITSM Data) │
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐     ┌──────────────────┐
  │ Stage 0: Explore  │────▶│ explore_templates │  Understand prompt/response formats
  │ (check_raw_fields)│     │                  │  Discover template families A & B
  └────────┬─────────┘     └──────────────────┘
           │
           ▼
  ┌──────────────────┐
  │ Stage 1: Collect  │     save_raw_incidents_v2.py
  │ Raw Data          │     100 customers, batched, resume-safe
  │                   │     Output: raw_data/<customer>/raw_incidents.json
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │ Stage 2: Extract  │     rule_based_extractor.py
  │ Fields            │     Regex + template-aware parsing (NO LLM)
  │                   │     Output: extracted_data/_master_extracted.json
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │ Stage 3: Validate │     validate_extracted.py
  │ Extraction        │     Quality gates: dedup, content checks, field presence
  │                   │     Output: extracted_data/_validated_extracted.json
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │ Stage 4: Explore  │     explore_raw_fields.py
  │ Fields            │     Before/after standardization comparison
  │                   │     Output: exploration_data/visualizations/*.png
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │ Stage 5:          │     standardize_v2.py
  │ Standardize       │     GPT-5.2 assigns category/subcategory/assignment_group
  │ (LLM)             │     Batches of 5, resume-safe
  │                   │     Output: standardized_data/_standardized_master.json
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │ Stage 6:          │     visualize_standardized.py
  │ Visualize Std.    │     15 research-quality plots
  │                   │     Output: standardized_data/visualizations/*.png
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │ Stage 7: Embed &  │     embedding_cluster.py
  │ Cluster            │     Gemma3-12B embeddings → HDBSCAN/KMeans clustering
  │ (GPU)              │     Deduplication via cosine similarity
  │                   │     Output: clustered_data/_clustered_master.json
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │ Stage 8: Sample   │     stratified_sampler.py
  │ Seeds             │     Quality-filtered stratified sampling
  │                   │     1000 seeds balanced by category × priority × cluster
  │                   │     Output: sampled_data/_sampled_seeds.json
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │ Stage 9: Generate │     generate_synthetic.py
  │ Synthetic (LLM)   │     GPT-5.2 generates 1000 synthetic incidents
  │                   │     Each seed → 1 new record + 2 companion seeds
  │                   │     Output: synthetic_data/_synthetic_dataset.json
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │ Stage 10:         │     visualize_synthetic.py
  │ Visualize Synth.  │     20 research-quality plots
  │                   │     Output: synthetic_data/visualizations/*.png
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │ Stage 11:         │     validate_synthetic.py
  │ Validate          │     Phase 1: Rule-based (9 check categories)
  │ (3-Phase)         │     Phase 2: LLM-as-a-Judge (8 quality dimensions)
  │                   │     Phase 3: Seed cross-reference traceability
  │                   │     Output: synthetic_data/_validation_report.json
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │ Stage 12:         │     fix_synthetic.py
  │ Auto-Fix          │     7 fix categories (deterministic + LLM redaction)
  │                   │     Output: synthetic_data/_synthetic_dataset_fixed.json
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │ Stage 13:         │     validate_synthetic.py --input ... (re-run)
  │ Re-Validate &     │     compare_before_after.py
  │ Compare           │     5 before/after comparison plots
  │                   │     Output: synthetic_data/visualizations/cmp_*.png
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │ FINAL OUTPUT      │
  │                   │     synthetic_data/_synthetic_dataset_fixed.json
  │ 1000 synthetic    │     ✓ Validated, de-PII'd, traceability-checked
  │ ITSM incidents    │     ✓ 36 fields per record
  └──────────────────┘     ✓ Research-grade quality
```

---

## 3. Directory Structure

```
data_generation_v2/
│
├── PIPELINE.md                          # This documentation
│
├── raw_data/                            # Stage 1 output
│   ├── <customer>/
│   │   └── raw_incidents.json           # Raw AIDE prompt/response pairs
│   └── ...                              # (100 customers)
│
├── extracted_data/                      # Stage 2-3 output
│   ├── <customer>/
│   │   └── extracted_incidents.json     # Per-customer extracted fields
│   ├── _master_extracted.json           # All customers combined
│   ├── _validated_extracted.json        # After quality gates
│   └── _validation_report.json          # Extraction validation stats
│
├── exploration_data/                    # Stage 4 output
│   ├── unique_values_before_standardization.json
│   ├── unique_values_after_standardization.json
│   └── visualizations/                  # Field distribution plots
│
├── standardized_data/                   # Stage 5-6 output
│   ├── _standardized_master.json        # LLM-standardized records
│   ├── _standardization_progress.json   # Resume checkpoint
│   └── visualizations/                  # 15 standardization plots
│
├── clustered_data/                      # Stage 7 output
│   ├── _clustered_master.json           # Records with cluster_id
│   ├── _cluster_summary.json            # Cluster statistics
│   ├── _embeddings.npy                  # Raw embedding vectors
│   └── visualizations/                  # Cluster plots (t-SNE, etc.)
│
├── sampled_data/                        # Stage 8 output
│   ├── _sampled_seeds.json              # 1000 selected seed records
│   ├── _sampling_report.json            # Stratification statistics
│   └── _quality_filter_report.json      # Quality gate results
│
├── synthetic_data/                      # Stage 9-13 output
│   ├── _synthetic_dataset.json          # Generated synthetic records (original)
│   ├── _synthetic_dataset_fixed.json    # After auto-fix (FINAL OUTPUT)
│   ├── _generation_progress.json        # Generation resume checkpoint
│   ├── _validation_report.json          # Full validation results
│   ├── _validation_summary.json         # Summary statistics
│   ├── _problematic_records.json        # Flagged records with repair guidance
│   ├── _traceability_report.json        # PII traceability analysis
│   ├── _fix_log.json                    # Detailed log of all fixes applied
│   └── visualizations/                  # All plots
│       ├── syn_01_*.png ... syn_20_*.png  # 20 synthetic data plots
│       ├── val_01_*.png ... val_05_*.png  # 5 validation plots
│       └── cmp_01_*.png ... cmp_05_*.png  # 5 comparison plots
│
├── save_raw_incidents_v2.py             # Stage 1
├── check_raw_fields.py                  # Stage 0 (exploration)
├── explore_templates.py                 # Stage 0 (exploration)
├── rule_based_extractor.py              # Stage 2
├── merge_extracted_fields.py            # Stage 2 (helper: merge new fields)
├── validate_extracted.py                # Stage 3
├── explore_raw_fields.py                # Stage 4
├── standardize_v2.py                    # Stage 5
├── visualize_standardized.py            # Stage 6
├── embedding_cluster.py                 # Stage 7
├── stratified_sampler.py                # Stage 8
├── generate_synthetic.py                # Stage 9
├── visualize_synthetic.py               # Stage 10
├── validate_synthetic.py                # Stage 11
├── fix_synthetic.py                     # Stage 12
└── compare_before_after.py              # Stage 13
```

---

## Stage 0 — Data Exploration

### Scripts

| Script | Purpose |
|--------|---------|
| `explore_templates.py` | Explore AIDE prompt/response templates across all `skill_application_versions` to understand the data structure |
| `check_raw_fields.py` | Scan raw data to verify which ITSM fields (category, assignment_group, etc.) are actually present in the prompts |

### What It Does

Before building the extraction pipeline, we need to understand what the raw data looks like. AIDE stores incident summarization data as prompt/response pairs, where the prompt contains the original incident fields and the response contains the AI-generated summary.

**Template Families Discovered:**
- **Family A** (v6.x, v8.x, v9.x): "You are a customer service representative..." prompt format
- **Family B** (v11.x, v12.x, v10.x): "You are an IT Service Agent..." prompt format

Both families share identical field delimiters (`**Field Name:**` format) in prompts and responses, which makes rule-based extraction feasible without LLM calls.

### Run
```bash
python explore_templates.py    # Prints sample prompts/responses per version
python check_raw_fields.py     # Scans for field presence patterns
```

### Output
Console output only — used for analysis, no files saved.

---

## Stage 1 — Raw Data Collection

### Script: `save_raw_incidents_v2.py`

### What It Does

Fetches raw incident summarization records from the AIDE platform for all 100 enterprise customers. Each customer has between ~500-5000 records stored as prompt/response pairs in AIDE's database.

**Key features:**
- **Batched fetching**: 50 records per API call (no date chunking needed)
- **Rate limiting**: 3-second delay between API calls, 5-second delay between customers
- **Resume-safe**: Skips customers that already have saved data
- **Timeout protection**: 3-minute timeout per customer to prevent hangs
- **Progress tracking**: Saves summary after every 10 customers

### Run
```bash
python save_raw_incidents_v2.py            # Full run (all 100 customers)
python save_raw_incidents_v2.py --test     # Test with 3 customers
python save_raw_incidents_v2.py --batch 1  # Run batch 1 of 5 (customers 1-20)
```

### Input
AIDE platform API (requires `aide` Python package on AIDE JupyterHub)

### Output
```
raw_data/<customer>/raw_incidents.json     # Per-customer raw data
```

Each record contains the original AIDE prompt (with incident fields), the AI response (summarization), the customer name, and the skill application version.

---

## Stage 2 — Field Extraction

### Script: `rule_based_extractor.py`

### What It Does

Extracts structured incident fields from the raw prompt/response data using **regex and template-aware parsing only** — no LLM calls needed. This is possible because both template families use consistent `**Field:**` delimiters.

**Fields extracted (30+ per record):**
- **Core**: sys_id, number, short_description, description
- **Classification**: category, subcategory, priority, impact, urgency
- **People**: assignment_group, assigned_to, resolved_by, caller_id, opened_by, contact_type
- **Context**: location, department
- **Timestamps**: opened_at, resolved_at, closed_at
- **Resolution**: state, resolution_code, close_notes, root_cause, workaround, error_messages
- **Technical**: affected_ci, impacted_services, related_kb_articles, severity
- **Work Log**: work_notes (array), comments (array)
- **SLA**: sla_breach, sla_due, reassignment_count, escalated

**How extraction works:**
1. Parse the prompt text to extract input fields (short_description, priority, category, etc.)
2. Parse the response text to extract AI-generated fields (close_notes, work_notes, root_cause, etc.)
3. Combine into a single structured record per incident
4. Tag with customer name and template family

### Helper Script: `merge_extracted_fields.py`

When the extractor is updated with new fields (e.g., severity, error_messages), this script re-runs extraction and merges the new fields into already-processed downstream data (sampled seeds, clustered master) by matching on `sys_id`. This avoids re-running the expensive LLM standardization and GPU clustering stages.

### Run
```bash
python rule_based_extractor.py             # Extract all customers
python merge_extracted_fields.py           # Merge new fields into existing data
```

### Output
```
extracted_data/<customer>/extracted_incidents.json    # Per-customer
extracted_data/_master_extracted.json                 # All customers combined
```

---

## Stage 3 — Extraction Validation

### Script: `validate_extracted.py`

### What It Does

Validates extracted records before standardization. Applies 5 quality gates to filter out low-quality or corrupt records:

| Gate | Check | Action |
|------|-------|--------|
| 1 | Must have `short_description` OR `issue_summary` | Remove if missing |
| 2 | Must have `priority` | Remove if missing |
| 3 | Must not be a duplicate (by `sys_id`) | Remove duplicates |
| 4 | Must have minimum content length | Remove if too short |
| 5 | Response must not be None/empty | Remove if empty |

### Run
```bash
python validate_extracted.py
```

### Output
```
extracted_data/_validated_extracted.json    # Clean records only
extracted_data/_validation_report.json     # Statistics and issues
```

---

## Stage 4 — Field Exploration

### Script: `explore_raw_fields.py`

### What It Does

Explores unique values of key classification fields (category, subcategory, assignment_group, priority) **before and after standardization** to verify whether standardization was needed and how effective it was.

Generates visualizations showing:
- Unique value counts per field (before vs after)
- Value frequency distributions
- Normalization impact (how many variants collapsed into standard values)

### Run
```bash
python explore_raw_fields.py
```

### Output
```
exploration_data/unique_values_before_standardization.json
exploration_data/unique_values_after_standardization.json
exploration_data/visualizations/*.png
```

---

## Stage 5 — Standardization

### Script: `standardize_v2.py`

### What It Does

Uses **GPT-5.2** to assign standardized `category`, `subcategory`, and `assignment_group` values to each validated record. The raw extracted data has hundreds of inconsistent variants (e.g., "Network", "network", "Networking", "Network Infrastructure" all mean the same thing). The LLM normalizes these into a controlled vocabulary.

**Key features:**
- **Batched**: 5 incidents per LLM call for efficiency
- **Resume-safe**: Saves checkpoint every batch
- **Consistent taxonomy**: The LLM is prompted with the standard ITSM taxonomy (Network, Software, Hardware, Database, Email, Security, Inquiry/Help, Request)

**Why LLM instead of rule-based?** The raw category values are too varied and context-dependent for simple string matching. A record might have `subcategory: "Citrix"` but `category: "Request"` when it should be `category: "Software"`. The LLM understands the semantic meaning and assigns correctly.

### Run
```bash
python standardize_v2.py              # Full run (resume-safe)
python standardize_v2.py --test       # Test with 10 records
python standardize_v2.py --resume     # Resume from last checkpoint
```

### Output
```
standardized_data/_standardized_master.json         # Standardized records
standardized_data/_standardization_progress.json    # Resume checkpoint
```

---

## Stage 6 — Standardized Data Visualization

### Script: `visualize_standardized.py`

### What It Does

Generates **15 professional, research-grade plots** from the standardized data to verify distributions and quality before proceeding to clustering and generation.

**Plots generated:**
1. Category distribution (bar chart)
2. Subcategory distribution (horizontal bar)
3. Priority distribution (colored by severity)
4. Category × Priority heatmap
5. Assignment group top-N
6. Customer distribution
7. Content length distributions (short_desc, description, work_notes)
8. Impact / Urgency distributions
9. Contact type distribution
10. Resolution code distribution
11. Timestamp analysis (time-of-day, day-of-week)
12. Field completeness heatmap
13. Records per customer (sorted bar)
14. Template family distribution
15. Summary statistics card

### Run
```bash
python visualize_standardized.py
```

### Output
```
standardized_data/visualizations/*.png    # 15 plots
```

---

## Stage 7 — Embedding & Clustering

### Script: `embedding_cluster.py`

### What It Does

Embeds all standardized records using a high-quality embedding model, then clusters them to identify semantic groups of similar incidents. This enables stratified sampling that ensures the final dataset covers the full diversity of incident types.

**Embedding:**
- Model: `tencent_KaLM_Embedding_Gemma3_12B` via vLLM endpoint
- Dimension: 3840
- Batch size: 32 texts per API call
- Text: Concatenation of short_description + description + category + subcategory
- Artifact cleaning: Removes known data extraction artifacts before embedding

**Clustering (two-stage):**
1. **HDBSCAN** (primary): Density-based clustering that auto-detects cluster count
   - If noise percentage > 50%, falls back to KMeans
2. **KMeans** (fallback): Searches optimal K in range [10, 60] via silhouette score

**Deduplication:**
- Computes cosine similarity between all embedding pairs within each cluster
- Flags near-duplicates (similarity > 0.95) for removal

**Visualization:**
- t-SNE 2D projection colored by cluster
- Cluster size distribution
- Category distribution per cluster

### Run
```bash
python embedding_cluster.py           # Full run
python embedding_cluster.py --test    # Test with 50 records
```

### Output
```
clustered_data/_clustered_master.json      # Records with cluster_id field
clustered_data/_cluster_summary.json       # Cluster statistics
clustered_data/_embeddings.npy             # Raw embedding vectors (numpy)
clustered_data/visualizations/             # Cluster plots
```

---

## Stage 8 — Stratified Sampling

### Script: `stratified_sampler.py`

### What It Does

Selects **1,000 representative seed records** from the clustered data using stratified sampling across multiple dimensions. These seeds will each be transformed into one synthetic record in the next stage.

**Stratification dimensions:**
- Category
- Subcategory
- Priority (P1-P5)
- Cluster ID
- Short description length (variety)

**Quality filtering (applied BEFORE sampling):**
- Description must be present and meaningful
- Short description must not be junk/redacted IDs
- Prefer records with: work_notes, resolution details, affected_ci, error_messages
- Each record gets a quality score (0-100); low-scoring records are deprioritized

**Rare category/priority preservation:**
- Even if only 3-4 records exist for P1-Critical in a category, they are included
- The sampler does NOT enforce a minimum threshold — all categories and priorities get representation

**Cluster-category correlation analysis:**
- Generates a report showing which clusters map to which categories
- Ensures sampling covers all clusters, not just the large ones

### Run
```bash
python stratified_sampler.py          # Full run (~1000 seeds)
python stratified_sampler.py --test   # Test with preview only
```

### Output
```
sampled_data/_sampled_seeds.json           # 1000 selected seed records
sampled_data/_sampling_report.json         # Stratification statistics
sampled_data/_quality_filter_report.json   # Quality gate results
```

---

## Stage 9 — Synthetic Generation

### Script: `generate_synthetic.py`

### What It Does

Uses **GPT-5.2** to generate 1,000 fully synthetic ITSM incident records. Each seed record is transformed into a completely new incident that preserves the category, subcategory, priority, and assignment_group from the seed but invents everything else fresh.

**Generation approach per record:**
1. Load the primary seed record
2. Load 2 companion seeds from the same cluster (for stylistic variety)
3. Clean all seed data (remove extraction artifacts, redacted strings, internal codes)
4. Send to GPT-5.2 with a detailed system prompt covering:
   - **Writing style**: Write like a real IT professional, not an AI
   - **PII replacement**: All real identifiers → realistic dummy values
   - **36 required fields**: Every record must have all fields
   - **Logical consistency**: Timestamps ordered, priority↔impact aligned, resolution matches issue
   - **Diversity**: Every record must be a unique scenario

**System prompt rules (5 critical areas):**

| Rule | What It Enforces |
|------|-----------------|
| Writing Style | Natural, specific descriptions. No generic AI phrases like "User is experiencing an issue" |
| PII Replacement | All names, emails, IPs, hostnames, ticket numbers → dummy values. Never copy real IDs |
| Required Fields | All 36 fields present with correct types (strings, arrays, booleans, integers) |
| Logical Consistency | Timestamps ordered, priority↔impact↔urgency aligned, resolution time proportional to priority |
| Diversity | Different root causes, symptoms, systems, names, locations for every record |

**Seed data cleaning patterns:**
- `DATA_EXTRACTION_*` → `[REDACTED_ID]`
- `***` redacted strings → cleaned
- Real correlation IDs → removed
- Internal processing artifacts → stripped

**Safety features:**
- Rate limiting: 1-second delay between API calls
- 3 retries with exponential backoff on failure
- Checkpoint every 50 records (resume-safe)
- JSON validation of every response before saving

### Run
```bash
python generate_synthetic.py           # Full run (resume-safe)
python generate_synthetic.py --test    # Test with 5 records
python generate_synthetic.py --resume  # Resume from checkpoint
```

### Output
```
synthetic_data/_synthetic_dataset.json           # 1000 synthetic records
synthetic_data/_generation_progress.json         # Resume checkpoint
```

**Record format (36 fields):**
```json
{
  "sys_id": "a1b2c3d4e5f6...",
  "number": "INC0012345",
  "short_description": "Outlook keeps crashing when opening attachments over 5MB",
  "description": "Multiple users in Finance dept (Building C, 3rd floor)...",
  "category": "Software",
  "subcategory": "Application",
  "priority": "P2-High",
  "severity": "1-High",
  "impact": "1-High",
  "urgency": "2-Medium",
  "assignment_group": "Desktop Support",
  "assigned_to": "John Smith",
  "resolved_by": "John Smith",
  "caller_id": "Jane Doe",
  "opened_by": "Service Desk Agent",
  "contact_type": "Phone",
  "location": "Building C, Floor 3",
  "department": "Finance",
  "opened_at": "2024-03-15T09:15:00",
  "resolved_at": "2024-03-15T14:30:00",
  "closed_at": "2024-03-15T15:00:00",
  "state": "Resolved",
  "resolution_code": "Solved (Permanently)",
  "close_notes": "Outlook profile rebuilt, cache cleared...",
  "root_cause": "Corrupted Outlook profile caused by failed update KB5023706",
  "workaround": "Use OWA (webmail) until profile rebuild completes",
  "error_messages": "APPCRASH OUTLOOK.EXE fault module ntdll.dll",
  "affected_ci": "Outlook 2021 (build 16.0.14326)",
  "impacted_services": ["Email", "Calendar"],
  "related_kb_articles": ["KB0091205"],
  "work_notes": [
    {"date": "2024-03-15T09:30:00", "type": "work_note", "content": "Checked event viewer..."},
    {"date": "2024-03-15T10:15:00", "type": "work_note", "content": "Ran sfc /scannow..."},
    ...
  ],
  "comments": [
    {"date": "2024-03-15T11:00:00", "type": "comment", "content": "User confirmed issue..."}
  ],
  "sla_breach": false,
  "sla_due": "2024-03-15T17:15:00",
  "reassignment_count": 0,
  "escalated": false,
  "seed_sys_id": "<original seed sys_id>",
  "assistant_seed_sys_ids": ["<companion seed 1>", "<companion seed 2>"]
}
```

---

## Stage 10 — Synthetic Visualization

### Script: `visualize_synthetic.py`

### What It Does

Generates **20 professional, research-grade plots** from the synthetic dataset to verify quality, diversity, and distribution before validation.

**All 20 plots:**

| # | Filename | What It Shows |
|---|----------|--------------|
| 1 | `syn_01_category.png` | Category distribution (bar chart with counts + percentages) |
| 2 | `syn_02_subcategory.png` | Subcategory distribution (horizontal bar) |
| 3 | `syn_03_priority.png` | Priority distribution (P1-P5, color-coded) |
| 4 | `syn_04_cat_x_priority.png` | Category × Priority heatmap |
| 5 | `syn_05_assignment_group.png` | Top assignment groups |
| 6 | `syn_06_impact_urgency.png` | Impact and urgency distributions |
| 7 | `syn_07_content_length.png` | Description/short_desc/work_notes length distributions |
| 8 | `syn_08_work_notes_count.png` | Number of work notes per record |
| 9 | `syn_09_field_completeness.png` | Field completeness heatmap (which fields are filled) |
| 10 | `syn_10_contact_resolution.png` | Contact type and resolution code distributions |
| 11 | `syn_11_word_cloud.png` | Word cloud of short descriptions |
| 12 | `syn_12_resolution_time.png` | Resolution time distribution by priority |
| 13 | `syn_13_sla_breach.png` | SLA breach rate by priority |
| 14 | `syn_14_reassignment_escalation.png` | Reassignment count and escalation rates |
| 15 | `syn_15_desc_scatter.png` | Short desc length vs description length scatter |
| 16 | `syn_16_severity.png` | Severity distribution |
| 17 | `syn_17_location_dept.png` | Location and department diversity |
| 18 | `syn_18_timestamps.png` | Timestamp analysis (time-of-day, day-of-week, month) |
| 19 | `syn_19_cluster_customer.png` | Source cluster and customer coverage |
| 20 | `syn_20_summary_card.png` | Summary statistics card (key metrics at a glance) |

### Run
```bash
python visualize_synthetic.py
```

### Output
```
synthetic_data/visualizations/syn_01_*.png ... syn_20_*.png
```

---

## Stage 11 — Synthetic Validation

### Script: `validate_synthetic.py`

### What It Does

The most comprehensive validation script in the pipeline. Runs **3 phases** of validation to assess quality, consistency, and privacy safety of the synthetic dataset.

---

### Phase 1: Rule-Based Validation (all records)

Applies **9 check categories** to every record with weighted scoring:

| Check | Weight | What It Validates |
|-------|--------|------------------|
| `field_presence` | 15 | All 36 required fields present with correct types |
| `content_quality` | 15 | Description/work_notes not too short, not just repeating short_description |
| `priority_consistency` | 10 | Priority ↔ impact ↔ urgency ↔ severity alignment per ServiceNow matrix |
| `timestamp_ordering` | 10 | opened_at < resolved_at < closed_at, reasonable resolution times |
| `enum_validity` | 10 | Priority, impact, urgency, severity, state, contact_type are valid values |
| `id_format` | 10 | sys_id is 30-34 char hex, number matches INC+7 digits |
| `duplicate_sys_id` | -5 | Post-pass check: deducts 5 points for shared sys_ids |
| `pii_detection` | 15 | Regex patterns detect real emails, real ticket numbers, extraction artifacts |
| `ai_generic_detection` | 15 | Detects overly generic AI phrases ("User is experiencing an issue") |

**Scoring**: Each record gets a score 0-100. Records are tiered:
- **PASS** (≥75): Good quality, no action needed
- **FIXABLE** (50-74): Minor issues, can be auto-patched
- **REGENERATE** (<50): Severe issues, needs full re-generation

**Post-pass duplicate sys_id check**: After all records are individually scored, a cross-record check identifies duplicate `sys_id` values and deducts 5 points from each duplicate.

---

### Phase 2: LLM-as-a-Judge (sampled records)

Uses GPT-5.2 to score sampled records on **8 quality dimensions**:

| Dimension | Weight | What It Evaluates |
|-----------|--------|------------------|
| `realism` | 2.0 | Does it read like a real ServiceNow ticket? Specific details, natural language? |
| `content_quality` | 2.0 | Are description, work_notes, close_notes well-written with varied vocabulary? |
| `consistency` | 1.5 | Do all fields align? Priority↔impact, timestamps ordered, resolution matches issue? |
| `work_notes_quality` | 1.5 | Do work notes tell a progressive troubleshooting story with specific actions? |
| `technical_accuracy` | 1.0 | Are error messages, CI names, KB references, technical terms plausible? |
| `pii_safety` | 1.5 | Are all identifiers obviously dummy/generic? No real emails, hostnames, serials? |
| `diversity` | 0.5 | Is this a unique scenario or just another "password reset"? |
| `completeness` | 1.0 | Are all fields meaningfully filled, not just present but actually useful? |

Each dimension scored **1-10**, combined into a **weighted average**. Final verdict per record: EXCELLENT (≥9) / GOOD (≥7) / ACCEPTABLE (≥5) / POOR (≥3) / FAIL (<3).

---

### Phase 3: Seed Cross-Reference Traceability (sampled records)

The most novel validation phase. For each sampled synthetic record, the script:

1. Looks up the original seed record(s) using `seed_sys_id` and `assistant_seed_sys_ids`
2. Sends both the synthetic record AND the original seeds to GPT-5.2
3. Asks the LLM: *"Is there anything in the synthetic record that was directly copied from or is traceable to the real seed data?"*

**What the LLM looks for:**
- Verbatim phrases (>8 words) copied from seeds
- Real team/assignment group names
- Real KB article IDs
- Real hostnames, IP addresses, serial numbers
- Real person names
- Real error codes or internal identifiers
- Real location strings
- Any content that could uniquely identify the source customer

**Risk classification per traceable item:**
- `high`: Uniquely identifies the source (real KB ID, real hostname, real person name)
- `medium`: Somewhat identifiable (common-but-real team name, non-unique code)
- `low`: Too generic to trace (e.g., "restarted the service")

**Overall verdict per record:**
- **CLEAN**: Zero traceable items
- **LOW_RISK**: Only low-risk items
- **MEDIUM_RISK**: At least one medium-risk item
- **HIGH_RISK**: At least one high-risk item

---

### Validation Visualizations

5 validation plots are generated:

| # | Filename | Content |
|---|----------|---------|
| V1 | `val_01_rule_scores.png` | Rule-based score histogram + tier distribution |
| V2 | `val_02_issue_frequency.png` | Most common issues by check type |
| V3 | `val_03_score_by_category.png` | Box plot of scores by category |
| V4 | `val_04_llm_judge.png` | LLM dimension averages + verdict distribution |
| V5 | `val_05_traceability.png` | Traceability verdict pie + traceable item types |

### Run
```bash
python validate_synthetic.py                           # Rule-based only (fast)
python validate_synthetic.py --llm --sample 50         # + LLM phases, 50 records
python validate_synthetic.py --llm --sample 1000       # All 3 phases, all records
python validate_synthetic.py --input <path> --llm      # Validate a different file
```

### Output
```
synthetic_data/_validation_report.json        # Full per-record results
synthetic_data/_validation_summary.json       # Summary statistics
synthetic_data/_problematic_records.json      # Flagged records with repair guidance
synthetic_data/_traceability_report.json      # Traceability analysis results
synthetic_data/visualizations/val_*.png       # 5 validation plots
```

### Results from our run (1000 records):

| Metric | Value |
|--------|-------|
| Rule-based average | 95.9/100 |
| Rule-based pass rate | 99.8% (998/1000) |
| FIXABLE records | 2 |
| REGENERATE records | 0 |
| LLM Judge average | 7.46/10 (GOOD) |
| Traceability: CLEAN | 8 (0.8%) |
| Traceability: LOW_RISK | 303 (30.3%) |
| Traceability: MEDIUM_RISK | 500 (50.0%) |
| Traceability: HIGH_RISK | 189 (18.9%) |

**Key finding**: Quality is excellent, but traceability needs fixing — 689 records have medium/high risk content that could be traced back to real customers.

---

## Stage 12 — Auto-Fix

### Script: `fix_synthetic.py`

### What It Does

Reads the validation outputs and applies **7 categories of fixes** to the synthetic dataset. Deterministic fixes are applied instantly; LLM-based redaction requires API calls.

| # | Fix | Mode | What It Does |
|---|-----|------|-------------|
| 1 | **Duplicate sys_ids** | Always | Regenerates unique 32-char hex for duplicate sys_ids |
| 2 | **Priority consistency** | `--strict` only | Aligns impact/urgency to match the standard priority matrix. Skipped by default because real ITSM data often has inconsistent matrices — leaving as-is is more realistic |
| 3 | **PII / artifacts** | Always | Regex-replaces real emails, ticket numbers, extraction artifacts across all text fields, work_notes, and comments |
| 4 | **Timestamp ordering** | Always | Fixes resolved < opened, closed < resolved; caps unreasonably long resolution times; corrects SLA breach flag |
| 5 | **Missing fields** | Always | Fills missing required fields with sensible defaults |
| 6 | **Invalid enums** | Always | Corrects invalid state, contact_type, severity values with fuzzy matching |
| 7 | **Traceability redaction** | `--llm` only | For MEDIUM_RISK and HIGH_RISK records: sends the exact traceable items + affected fields to GPT-5.2 and asks it to rewrite only those fields, replacing leaked content with plausible dummy values |

**Fix 7 (Traceability Redaction) in detail:**

The script reads `_traceability_report.json` which contains, for each flagged record, the exact list of traceable items with their type, the leaked value, the field it appears in, and the risk level. It sends this precise information to the LLM along with the affected field content, and asks for a surgical rewrite — not a blind regeneration, but a targeted replacement of only the leaked values while preserving the rest of the content's style and detail level.

### Run
```bash
python fix_synthetic.py                  # Deterministic fixes only (fast, ~10 sec)
python fix_synthetic.py --llm            # + LLM redaction for traceability (~45-60 min)
python fix_synthetic.py --strict         # + force priority consistency alignment
python fix_synthetic.py --strict --llm   # All fixes
```

### Output
```
synthetic_data/_synthetic_dataset_fixed.json    # Patched dataset (FINAL)
synthetic_data/_fix_log.json                    # Detailed log of every fix applied
```

---

## Stage 13 — Re-Validation & Comparison

### Scripts: `validate_synthetic.py` (re-run) + `compare_before_after.py`

### What It Does

After fixing, re-run validation on the fixed dataset to confirm improvements. Then generate side-by-side comparison visualizations.

### Step 1: Re-validate
```bash
python validate_synthetic.py --input synthetic_data/_synthetic_dataset_fixed.json --llm --sample 1000
```

### Step 2: Rename outputs for comparison
```bash
cp synthetic_data/_validation_report.json synthetic_data/_validation_report_fixed.json
cp synthetic_data/_validation_summary.json synthetic_data/_validation_summary_fixed.json
cp synthetic_data/_traceability_report.json synthetic_data/_traceability_report_fixed.json
```

### Step 3: Generate comparison plots
```bash
python compare_before_after.py
```

### Comparison Plots

| # | Filename | Content |
|---|----------|---------|
| 1 | `cmp_01_rule_scores.png` | Score distributions + tier counts — before vs after |
| 2 | `cmp_02_issues.png` | Issue frequency by type — before vs after (with delta annotations) |
| 3 | `cmp_03_traceability.png` | CLEAN/LOW/MEDIUM/HIGH risk pie charts — before vs after |
| 4 | `cmp_04_llm_judge.png` | Per-dimension LLM scores + weighted average — before vs after |
| 5 | `cmp_05_fix_summary.png` | Fix summary card (what was applied, how many records touched) |

### Output
```
synthetic_data/visualizations/cmp_*.png    # 5 comparison plots
```

---

## Execution Order Summary

The complete pipeline from start to finish:

```
# ─── EXPLORATION (one-time) ───────────────────────────────────
python explore_templates.py                    # Understand data format
python check_raw_fields.py                     # Verify field presence

# ─── DATA COLLECTION ──────────────────────────────────────────
python save_raw_incidents_v2.py                # Fetch raw data (100 customers)

# ─── EXTRACTION & VALIDATION ──────────────────────────────────
python rule_based_extractor.py                 # Extract structured fields
python validate_extracted.py                   # Quality-gate extracted data

# ─── EXPLORATION & STANDARDIZATION ─────────────────────────────
python explore_raw_fields.py                   # Analyze field distributions
python standardize_v2.py                       # LLM-standardize categories
python visualize_standardized.py               # 15 plots

# ─── CLUSTERING & SAMPLING ────────────────────────────────────
python embedding_cluster.py                    # Embed + cluster
python stratified_sampler.py                   # Select 1000 seeds

# ─── GENERATION ───────────────────────────────────────────────
python generate_synthetic.py                   # Generate 1000 synthetic records

# ─── VISUALIZATION ────────────────────────────────────────────
python visualize_synthetic.py                  # 20 plots

# ─── VALIDATION ───────────────────────────────────────────────
python validate_synthetic.py --llm --sample 1000   # 3-phase validation

# ─── FIX ──────────────────────────────────────────────────────
python fix_synthetic.py --llm                  # Auto-patch all issues

# ─── RE-VALIDATION & COMPARISON ───────────────────────────────
python validate_synthetic.py --input synthetic_data/_synthetic_dataset_fixed.json --llm --sample 1000
cp synthetic_data/_validation_report.json synthetic_data/_validation_report_fixed.json
cp synthetic_data/_validation_summary.json synthetic_data/_validation_summary_fixed.json
cp synthetic_data/_traceability_report.json synthetic_data/_traceability_report_fixed.json
python compare_before_after.py                 # 5 comparison plots
```

---

## Key Design Decisions

### Why rule-based extraction instead of LLM?
The AIDE prompt/response templates use consistent `**Field:**` delimiters across all versions. Regex extraction is faster, cheaper, and more deterministic. LLM extraction would add cost and introduce inconsistency without significant accuracy gains.

### Why LLM standardization?
Category/subcategory values from raw data have hundreds of inconsistent variants that require semantic understanding to normalize. Simple string matching fails on ambiguous cases.

### Why embedding-based clustering?
Clustering by semantic similarity (not just category labels) ensures the sampler picks from genuinely diverse incident types. Two records with the same category can describe very different scenarios.

### Why stratified sampling instead of random?
Random sampling would under-represent rare categories and priorities (e.g., P1-Critical Database incidents). Stratified sampling guarantees representation across all dimensions.

### Why per-record generation instead of batch?
Each synthetic record needs to be a unique, self-consistent 36-field document. Per-record generation with companion seeds gives the LLM enough context to produce high-quality output while ensuring diversity.

### Why 3-phase validation?
- **Rule-based** catches structural issues (fast, deterministic, all records)
- **LLM-as-a-Judge** catches quality/realism issues humans would notice (expensive, sampled)
- **Traceability** catches privacy leaks that neither rules nor quality scoring would detect (novel, critical for publishable data)

### Why not fix priority consistency by default?
Real ITSM data frequently has mismatched priority/impact/urgency values because analysts override the calculated priority. Leaving these inconsistencies makes the synthetic data more realistic. The `--strict` flag is available for use cases requiring a clean priority matrix.

---

## Models & Infrastructure

| Component | Model/Service | Purpose |
|-----------|--------------|---------|
| **Raw data access** | AIDE Platform API | Fetch incident summarization records |
| **Standardization** | GPT-5.2 (via AIDE) | Normalize category/subcategory/assignment_group |
| **Embeddings** | tencent_KaLM_Embedding_Gemma3_12B (via vLLM) | 3840-dim semantic embeddings |
| **Clustering** | HDBSCAN + KMeans (scikit-learn) | Identify semantic incident groups |
| **Generation** | GPT-5.2 (via AIDE) | Generate synthetic incident records |
| **LLM-as-a-Judge** | GPT-5.2 (via AIDE) | Quality scoring on 8 dimensions |
| **Traceability** | GPT-5.2 (via AIDE) | Detect leaked seed content |
| **Traceability redaction** | GPT-5.2 (via AIDE) | Rewrite fields with leaked content |
| **Visualization** | Matplotlib + NumPy | All plots |

**Estimated total pipeline cost**: ~$50-70 in LLM API calls (standardization + generation + validation + fixing)

**Estimated total pipeline runtime**: ~8-12 hours (dominated by LLM calls; can be parallelized)

---

*Last updated: April 2026*
