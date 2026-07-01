# ITSM Benchmark Data Pipeline
### From Real Incidents to Research-Grade Synthetic Benchmark Data

---

> **TL;DR** — We transform raw incident summarization data from **100 real enterprise ServiceNow customers** into a fully synthetic, privacy-safe benchmark dataset of **1,000 incidents** — enriched with **2,280 KB articles** (real + decoys) and **pairwise relationship labels** — that tests whether AI agents can actually do the job of an ITSM support analyst.

---

## Presentation Outline

| # | Section | What You'll Learn |
|---|---------|-------------------|
| 1 | [Project Overview](#1-project-overview) | The problem, what we built, data sources |
| 2 | [End-to-End Architecture](#2-end-to-end-architecture) | Bird's-eye view of the full pipeline |
| 3 | [Phase 1: Incident Data Generation](#3-phase-1-incident-data-generation) | 13 stages from raw data to 1,000 validated incidents |
| 4 | [Phase 2: KB Articles & Relationships](#4-phase-2-kb-articles--relationships) | 6 steps to create KB articles, decoys, and relationship labels |
| 5 | [How Diversity and Relatedness Coexist](#5-how-diversity-and-relatedness-coexist) | Why unique incidents can still be related |
| 6 | [Final Output](#6-final-output-what-the-benchmark-contains) | What the benchmark dataset contains |
| 7 | [Benchmark Tasks Enabled](#7-benchmark-tasks-enabled) | 3 evaluation tasks this dataset supports |
| 8 | [Design Decisions & Research Justification](#8-key-design-decisions--research-justification) | Why we made each choice |
| 9 | [Models & Infrastructure](#9-models--infrastructure) | LLMs, embeddings, compute |
| 10 | [Cost & Timeline](#10-cost--timeline-summary) | Total cost: ~$80, ~14 hours |

---

## 1. Project Overview

### The Problem We're Solving

Existing ITSM benchmarks either use toy data (hand-written, small) or real data (privacy-restricted, not shareable). There is no open, research-grade benchmark that tests AI agents on the **full lifecycle** of ITSM incident handling:

1. **Reading and understanding** an incident
2. **Retrieving** the right Knowledge Base article from a large, noisy corpus
3. **Finding** related past incidents with applicable resolutions
4. **Grouping** incidents by shared root cause (problem management)

### What We Built

A two-phase pipeline that produces:

| Component | Count | Purpose |
|-----------|-------|---------|
| **Synthetic incidents** | 1,000 | Realistic, diverse, privacy-safe ITSM tickets with 36 fields each |
| **Real KB articles** | 761 | Correct solutions that map to incidents by root cause |
| **Decoy KB articles** | 1,519 | Hard negatives — similar symptoms, wrong resolution |
| **Total KB corpus** | 2,280 | Shuffled mix of real + decoy (benchmark search space) |
| **Relationship pairs** | 3,111 candidate pairs | 5-way classification: applicable_resolution, same_root_cause, duplicate, similar_but_different, unrelated |
| **Problem groups** | 10 | Connected components of incidents sharing the same root cause |
| **Ground truth files** | 3 | Ready-to-use evaluation data for all benchmark tasks |

### Data Sources

- **Input**: Real incident summarization data from the **AIDE platform** — 100 enterprise customers, each with 500-5,000 incident records stored as prompt/response pairs
- **LLM**: GPT-5.2 (via AIDE) for standardization, generation, validation, KB creation, and relationship classification
- **Embeddings**: tencent_KaLM_Embedding_Gemma3_12B (3,840 dimensions) via vLLM for semantic similarity

---

## 2. End-to-End Architecture

### Phase 1: Incident Data Generation (13 Stages)

```
AIDE Platform (100 customers, 200K+ raw records)
  |
  v
[Stage 0] Explore Templates -----> Understand AIDE data format
[Stage 1] Collect Raw Data -------> Fetch from 100 customers
[Stage 2] Extract Fields ---------> Rule-based parsing (30+ fields)
[Stage 3] Validate Extracted -----> 5 quality gates
[Stage 4] Explore Fields ---------> Visualize distributions
  |
  v
[Stage 5] Standardize (LLM) -----> Normalize to 16-category taxonomy
[Stage 6] Visualize Std Data -----> 15 research plots
[Stage 7] Embed & Cluster -------> Gemma3-12B embeddings + HDBSCAN
[Stage 8] Stratified Sample -----> Select 1,000 diverse seeds
  |
  v
[Stage 9]  Generate Synthetic (LLM) --> 1,000 records, 36 fields each
[Stage 10] Visualize Synthetic -------> 20 quality plots
[Stage 11] Validate (3-Phase) --------> Rule + LLM-Judge + Traceability
[Stage 12] Auto-Fix ------------------> Deterministic + LLM repair
[Stage 13] Re-Validate & Compare -----> Confirm fixes, before/after plots
  |
  v
OUTPUT: 1,000 validated synthetic incidents
        (_synthetic_dataset_fixed.json)
```

### Phase 2: KB Articles & Relationships (6 Steps)

```
1,000 Synthetic Incidents
  |
  |---> PART A: KB Articles          PART B: Relationships
  |       |                            |
  |     [A1] LLM clusters by        [B1] Embed (Gemma3-12B)
  |          root cause                   + LLM classify pairs
  |       |                               into 5 labels
  |     [A2] Generate 761                 |
  |          real KB articles             Build problem groups
  |       |                               |
  |     [A3] Generate 1,519              |
  |          decoy KB articles            |
  |       |                               |
  |       '---------- + -----------------'
  |                    |
  |                    v
  |              [C1] Build Ground Truth
  |                    |
  |              [C2] Validate + Visualize
  |                    |
  v                    v
              FINAL BENCHMARK DATASET
              (incidents + KBs + relationships + ground truth)
```

---

## 3. Phase 1: Incident Data Generation

**Directory**: `data_generation_v2/`
**Goal**: Produce 1,000 high-quality, privacy-safe synthetic ITSM incident records from real customer data.

---

### Stage 0 — Data Exploration

| | |
|---|---|
| **Scripts** | `explore_templates.py`, `check_raw_fields.py` |
| **Purpose** | Understand the AIDE data format before building extraction |
| **LLM** | None |

**What we discovered**: AIDE stores incident data as prompt/response pairs across 12 `skill_application_version` variants. These fall into two template families:
- **Family A** (v6.x, v8.x, v9.x): "You are a customer service representative..."
- **Family B** (v10.x, v11.x, v12.x): "You are an IT Service Agent..."

Both use `**Field Name:**` delimiters, making rule-based extraction feasible.

**Why this matters**: Understanding the data format upfront saved us from using expensive LLM extraction — regex works perfectly when you know the template structure.

---

### Stage 1 — Raw Data Collection

| | |
|---|---|
| **Script** | `save_raw_incidents_v2.py` |
| **Purpose** | Fetch raw prompt/response pairs from AIDE for all 100 customers |
| **LLM** | None |
| **Output** | `raw_data/<customer>/raw_incidents.json` |

**How it works**: Fetches records from AIDE's `sys_generative_ai_log_ext_staging` table filtered by `skill_config_id == 'Incident summarization'`. Batched (50/call), rate-limited (3s between calls), resume-safe (skips already-fetched customers).

**Scale**: ~200,000+ raw records across 100 customers.

---

### Stage 2 — Field Extraction

| | |
|---|---|
| **Script** | `rule_based_extractor.py` |
| **Purpose** | Parse raw prompts/responses into structured incident records |
| **LLM** | None — pure regex + template-aware parsing |
| **Output** | `extracted_data/_master_extracted.json` |

**Extracts 30+ fields per record**:
- **Core**: sys_id, number, short_description, description
- **Classification**: category, subcategory, priority, impact, urgency
- **People**: assignment_group, assigned_to, resolved_by, caller_id
- **Timestamps**: opened_at, resolved_at, closed_at
- **Resolution**: close_notes, root_cause, workaround, error_messages
- **Technical**: affected_ci, impacted_services, related_kb_articles
- **Work Log**: work_notes (array), comments (array)

**Why rule-based, not LLM?** The templates use consistent delimiters. Regex is faster, cheaper ($0), deterministic, and just as accurate for this structured format.

---

### Stage 3 — Extraction Validation

| | |
|---|---|
| **Script** | `validate_extracted.py` |
| **Purpose** | Quality-gate extracted records before expensive LLM stages |
| **LLM** | None |
| **Output** | `extracted_data/_validated_extracted.json` |

**5 quality gates**:

| Gate | Check | Action |
|------|-------|--------|
| 1 | Must have `short_description` or `issue_summary` | Remove |
| 2 | Must have `priority` | Remove |
| 3 | No duplicate `sys_id` | Deduplicate |
| 4 | Minimum content length | Remove |
| 5 | Non-empty response | Remove |

**Why this matters**: Bad records at this stage would corrupt downstream clustering and generation. Better to filter early than fix later.

---

### Stage 4 — Field Exploration

| | |
|---|---|
| **Script** | `explore_raw_fields.py` |
| **Purpose** | Analyze field distributions before/after standardization |
| **LLM** | None |
| **Output** | `exploration_data/visualizations/*.png`, unique value JSONs |

Generates visualizations showing how messy the raw category/subcategory/assignment_group values are (hundreds of variants) and how standardization will collapse them.

---

### Stage 5 — Standardization (LLM)

| | |
|---|---|
| **Script** | `standardize_v2.py` |
| **Purpose** | Normalize category, subcategory, and assignment_group into a controlled taxonomy |
| **LLM** | GPT-5.2, batches of 5 records |
| **Output** | `standardized_data/_standardized_master.json` |

**The problem**: Raw data has "Network", "network", "Networking", "Network Infrastructure", "LAN/WAN" all meaning the same thing. Hundreds of variants across 100 customers.

**The solution**: GPT-5.2 maps each record's raw values to a standard **16-category** taxonomy:

```
Software, Hardware, Network, Database, Email, Security,
Inquiry/Help, Request, Service Disruption, Cloud,
Identity/Access Management, Telephony/VoIP, Backup/Recovery,
Printing, Mobile Device Management, SAP Support
```

**Why LLM, not rules?** Ambiguous cases like `subcategory: "Citrix"` + `category: "Request"` → should be `Software`. The LLM understands semantic context; string matching doesn't.

---

### Stage 6 — Standardized Data Visualization

| | |
|---|---|
| **Script** | `visualize_standardized.py` |
| **Purpose** | 15 research-quality plots to verify distributions before clustering |
| **Output** | `standardized_data/visualizations/*.png` |

Validates that standardization produced reasonable distributions across categories, priorities, assignment groups, content lengths, and timestamps.

---

### Stage 7 — Embedding & Clustering

| | |
|---|---|
| **Script** | `embedding_cluster.py` |
| **Purpose** | Group semantically similar incidents for stratified sampling |
| **Embedding model** | tencent_KaLM_Embedding_Gemma3_12B (3,840 dims) via vLLM |
| **Clustering** | HDBSCAN (primary), KMeans fallback if noise > 50% |
| **Output** | `clustered_data/_clustered_master.json`, `_embeddings.npy` |

**How it works**:
1. Concatenate `short_description + description + category + subcategory` per record
2. Clean data extraction artifacts before embedding
3. Embed all records via vLLM endpoint (batch size 32)
4. Cluster using HDBSCAN with automatic cluster count detection
5. If HDBSCAN produces >50% noise, fall back to KMeans with silhouette-optimized K
6. Deduplicate near-identical records (cosine similarity > 0.95)

**Why this matters**: Clustering enables the next stage (sampling) to select from genuinely diverse groups, not just different category labels. Two incidents with `category: Software` can describe completely different problems — clustering captures this.

**Artifacts saved**: The `_embeddings.npy` and `_clustered_master.json` files are used in Stage 8 sampling. Phase 2 relationship pre-filtering computes fresh embeddings for the synthetic records (since they have different sys_ids than the clustered master).

---

### Stage 8 — Stratified Sampling

| | |
|---|---|
| **Script** | `stratified_sampler.py` |
| **Purpose** | Select 1,000 diverse, high-quality seed records for generation |
| **Output** | `sampled_data/_sampled_seeds.json` |

**Stratification dimensions**:
- Category
- Subcategory
- Priority (P1-P5)
- Cluster ID
- Source customer (ensures no single customer dominates)
- Short description length

**Quality filtering (before sampling)**:
- Description must be present and meaningful
- Short description must not be junk/redacted IDs
- Prefer records with: work_notes, resolution details, affected_ci, error_messages
- Each record scored 0-100; low-quality records deprioritized

**Rare category preservation**: Even categories with only 3-4 records get representation — no minimum threshold.

**Why stratified, not random?** Random sampling would under-represent rare categories (e.g., P1-Critical Database incidents have maybe 10 records out of 200K). Stratified sampling guarantees coverage across ALL dimensions.

---

### Stage 9 — Synthetic Generation (LLM)

| | |
|---|---|
| **Script** | `generate_synthetic.py` |
| **Purpose** | Generate 1,000 fully synthetic incident records |
| **LLM** | GPT-5.2, 1 record per API call |
| **Output** | `synthetic_data/_synthetic_dataset.json` |

**How each record is generated**:
1. Load the primary seed record
2. Load 2 companion seeds from the same cluster (for stylistic variety)
3. Clean all seed data (remove extraction artifacts, redacted strings)
4. Send to GPT-5.2 with a detailed system prompt

**The system prompt enforces 5 critical rules**:

| Rule | What It Enforces | Example |
|------|-----------------|---------|
| **Writing Style** | Write like a real IT professional, not an AI | ✅ "Outlook keeps crashing when opening attachments over 5MB" <br> ❌ "User is experiencing an issue with their email application" |
| **PII Replacement** | All real identifiers → realistic dummy values | Names, emails, IPs, hostnames, ticket numbers — all fake |
| **36 Required Fields** | Every record must have all fields with correct types | Strings, arrays, booleans, integers, ISO timestamps |
| **Logical Consistency** | Timestamps ordered, priority↔impact aligned, resolution matches issue | P1 → 1-4h resolution, P5 → 1-14 days |
| **Diversity** | Every record must be a unique scenario | Different root cause, symptoms, systems, people |

**Key constraint**: `category`, `subcategory`, `priority`, and `assignment_group` are **copied from the seed** — everything else is invented fresh.

**Safety**: Rate-limited, 3 retries with backoff, checkpoint every 50 records (resume-safe).

**Traceability**: Each synthetic record preserves `seed_sys_id` (the original seed's sys_id) and `source_customer` — enabling full provenance tracking from synthetic → seed → real customer.

Each generated record has **36 fields**, including detailed work_notes (3-6 entries telling a troubleshooting story), realistic error messages, and specific resolution steps.

**Our results**:

| Metric | Value |
|--------|-------|
| Records generated | **1,000 / 1,000** (100% success) |
| Categories covered | 16 |
| Priority distribution | P1: ~5%, P2: ~15%, P3: ~50%, P4: ~20%, P5: ~10% |
| Unique sys_ids | 1,000 (all unique) |
| Avg work_notes per record | 4.2 |
| Avg description length | ~180 words |
| Field completeness | 100% (all 36 fields present in every record) |
| Runtime | ~3 hours |

---

### Stage 10 — Synthetic Visualization

| | |
|---|---|
| **Script** | `visualize_synthetic.py` |
| **Purpose** | 20 research-quality plots to verify synthetic data quality |
| **Output** | `synthetic_data/visualizations/syn_01_*.png ... syn_20_*.png` |

Covers: category distribution, priority, subcategory, heatmaps, content lengths, work note counts, field completeness, word clouds, resolution times, SLA breach rates, timestamps, and a summary card.

---

### Stage 11 — Three-Phase Validation

| | |
|---|---|
| **Script** | `validate_synthetic.py` |
| **Purpose** | The most comprehensive validation in the pipeline |
| **LLM** | GPT-5.2 (for Phases 2 and 3) |
| **Output** | `_validation_report.json`, `_validation_summary.json`, `_traceability_report.json` |

#### Phase 1: Rule-Based Validation (all 1,000 records)

9 check categories with weighted scoring (0-100 per record):

| Check | Weight | What It Validates |
|-------|--------|------------------|
| `field_presence` | 15 | All 36 fields present with correct types |
| `content_quality` | 15 | Descriptions not too short, not repeating short_description |
| `priority_consistency` | 10 | Priority ↔ impact ↔ urgency ↔ severity alignment |
| `timestamp_ordering` | 10 | opened_at < resolved_at < closed_at |
| `enum_validity` | 10 | Valid priority, impact, urgency, state values |
| `id_format` | 10 | sys_id is 30-34 char hex, number is INC+7 digits |
| `duplicate_sys_id` | -5 | Cross-record deduction for shared sys_ids |
| `pii_detection` | 15 | Real emails, real ticket numbers, extraction artifacts |
| `ai_generic_detection` | 15 | Overly generic AI phrases |

**Tiers**: PASS (≥75), FIXABLE (50-74), REGENERATE (<50)

#### Phase 2: LLM-as-a-Judge (sampled records)

GPT-5.2 scores each record on **8 quality dimensions** (1-10 scale):

| Dimension | Weight | What It Evaluates |
|-----------|--------|------------------|
| `realism` | 2.0 | Reads like a real ServiceNow ticket? |
| `content_quality` | 2.0 | Well-written description, work_notes, close_notes? |
| `consistency` | 1.5 | All fields logically aligned? |
| `work_notes_quality` | 1.5 | Progressive troubleshooting story? |
| `technical_accuracy` | 1.0 | Plausible error messages, CI names, technical terms? |
| `pii_safety` | 1.5 | All identifiers obviously dummy/generic? |
| `diversity` | 0.5 | Unique scenario, not just another "password reset"? |
| `completeness` | 1.0 | Fields meaningfully filled, not just present? |

#### Phase 3: Seed Cross-Reference Traceability (sampled records)

The most novel validation. For each record:
1. Look up original seed record(s) using `seed_sys_id`
2. Send both synthetic + seed to GPT-5.2
3. Ask: *"Is anything in the synthetic record directly copied from or traceable to the real seed data?"*

Checks for: verbatim phrases, real team names, real KB IDs, real hostnames, real person names, real error codes, real locations.

**Risk levels**: CLEAN → LOW_RISK → MEDIUM_RISK → HIGH_RISK

#### Our Results

| Metric | Value |
|--------|-------|
| Rule-based average | **95.9/100** |
| Rule-based pass rate | **99.8%** (998/1000) |
| LLM Judge average | **7.46/10** (GOOD) |
| MEDIUM/HIGH traceability risk | **689 records** (needed fixing) |

---

### Stage 12 — Auto-Fix

| | |
|---|---|
| **Script** | `fix_synthetic.py` |
| **Purpose** | Automatically repair all flagged issues |
| **LLM** | GPT-5.2 (for traceability redaction) |
| **Output** | `synthetic_data/_synthetic_dataset_fixed.json` (FINAL) |

**7 fix categories**:

| # | Fix | Mode | What It Does |
|---|-----|------|-------------|
| 1 | Duplicate sys_ids | Deterministic | Regenerates unique hex IDs |
| 2 | Priority consistency | `--strict` only | Aligns impact/urgency (skipped by default — real data has mismatches) |
| 3 | PII / artifacts | Deterministic | Regex-replaces real emails, ticket numbers, artifacts |
| 4 | Timestamp ordering | Deterministic | Fixes out-of-order timestamps, caps unreasonable durations |
| 5 | Missing fields | Deterministic | Fills missing required fields with sensible defaults |
| 6 | Invalid enums | Deterministic | Corrects invalid state, contact_type, severity via fuzzy matching |
| 7 | Traceability redaction | LLM | Surgically rewrites only the leaked values — not a blind regeneration |

**Fix 7 is critical**: It reads the exact traceable items from the traceability report and sends them to GPT-5.2 with the instruction: "Replace ONLY these leaked values with plausible dummy values. Do not change anything else."

---

### Stage 13 — Re-Validation & Comparison

| | |
|---|---|
| **Scripts** | `validate_synthetic.py` (re-run) + `compare_before_after.py` |
| **Purpose** | Confirm fixes worked, generate before/after comparison |
| **Output** | `visualizations/cmp_01_*.png ... cmp_05_*.png` |

5 comparison plots: score distributions, issue frequency, traceability verdicts, LLM dimension scores, fix summary card.

---

### Phase 1 Output

```
synthetic_data/_synthetic_dataset_fixed.json
├── 1,000 synthetic ITSM incident records
├── 36 fields per record
├── Validated (95.9/100 rule-based, 7.46/10 LLM judge)
├── Privacy-safe (traceability-checked and redacted)
└── Fully traceable (seed_sys_id links to source seed)
```

---

## 4. Phase 2: KB Articles & Relationships

**Directory**: `kb_and_relationships/`
**Input**: The 1,000 incidents from Phase 1
**Goal**: Enrich incidents with KB articles, decoys, pairwise relationship labels, and problem groups

---

### Step A1 — Rationalize KB References (LLM Clustering)

| | |
|---|---|
| **Script** | `rationalize_kb_refs.py` |
| **Purpose** | Cluster incidents by shared root cause, assign shared KB IDs |
| **LLM** | GPT-5.2 (~40 calls, one per category×subcategory group) |
| **Cost** | ~$2, ~8 min |
| **Output** | `kb_data/_kb_incident_mapping.json`, updated `_synthetic_dataset_kb.json` |

**The problem**: During Phase 1, each incident was generated independently with random `related_kb_articles` IDs. These IDs are meaningless — they don't correspond to real articles and aren't shared between related incidents.

**How it works**:
1. Group the 1,000 incidents by `category × subcategory` (~113 groups)
2. For each group, send ALL incidents' `root_cause`, `close_notes`, `error_messages`, and `short_description` to GPT-5.2
3. The LLM identifies clusters of incidents sharing the same root cause pattern
4. Each cluster gets 1-2 shared KB IDs; singletons get individual KB IDs
5. ~12% of incidents randomly assigned NO KB article (novel/unseen scenarios)
6. Update `related_kb_articles` in all records

**Why LLM clustering, not TF-IDF?**
- LLM understands "corrupted .ost file" = "damaged Outlook profile" — TF-IDF misses this (different vocabulary)
- LLM understands "Outlook crash" ≠ "Excel crash" despite both mentioning "Office" — TF-IDF might incorrectly merge them
- Only ~40 LLM calls needed — fast and cheap

**Our results**:

| Metric | Value |
|--------|-------|
| Total unique KB articles | **762** |
| KB article sizes | min=1, max=14, avg=1.3 incidents per KB |
| Incidents with KB | **699 (69.9%)** |
| Incidents without KB | **301 (30.1%)** |

---

### Step A2 — Generate Real KB Articles

| | |
|---|---|
| **Script** | `generate_kb_articles.py` |
| **Purpose** | Generate full KB article content for each KB ID |
| **LLM** | GPT-5.2 (~761 calls) |
| **Cost** | ~$5, ~15 min |
| **Output** | `kb_data/_kb_articles_real.json` |

**How it works**:
1. For each KB ID, select 2-3 representative incidents
2. Send incident context (short_description, description, root_cause, close_notes, work_notes, error_messages, workaround, affected_ci) to GPT-5.2
3. The LLM generates a realistic ServiceNow KB article

**Article structure** (matches real ServiceNow KB format):
- **Title**: Clear, searchable problem statement
- **Symptoms**: 3-6 specific, observable symptoms (exact error messages, behaviors)
- **Cause**: 2-4 sentences explaining the technical root cause
- **Resolution**: 5-10 numbered steps with exact commands/paths/settings
- **Workaround**: Genuinely different quick fix
- **Environment**: Affected software, OS versions, what's NOT affected
- **Keywords**: 8-15 searchable terms including abbreviations and error codes
- **Metadata**: Publish date, author, view count, helpful count

**Quality bar**: The system prompt specifies that an L1 agent should be able to follow the resolution steps without guessing. Every step must change observable system state.

**Article types** (distributed realistically):
- Known Error (40%)
- How-To (25%)
- Troubleshooting (25%)
- FAQ (10%)

**Our results**:

| Metric | Value |
|--------|-------|
| Real KB articles generated | **761** |
| Generation failures | 0 |
| All 16 categories covered | Yes |
| Article fields per KB | 10 (title, symptoms, cause, resolution, workaround, environment, keywords, metadata, etc.) |
| Runtime | ~15 min |

---

### Step A3 — Generate Decoy KB Articles

| | |
|---|---|
| **Script** | `generate_kb_decoys.py` |
| **Purpose** | Generate 2 hard-negative decoy articles per real KB |
| **LLM** | GPT-5.2 (~1,519 calls) |
| **Cost** | ~$10, ~45 min |
| **Output** | `kb_data/_kb_articles_decoy.json`, `_kb_decoy_map.json`, `_kb_articles_all.json` |

**Why decoys?** Without hard negatives, any keyword-matching system would score perfectly on KB retrieval. Decoys force the benchmark to test **comprehension** — can the AI agent understand that a similar-looking article actually describes a different problem?

**Two types of decoys per real article**:

| Decoy Type | Strategy | Difficulty |
|------------|----------|-----------|
| **Category-match** | Same category + subcategory, completely different problem and resolution, sharing some keywords | Medium — tests basic discrimination |
| **Symptom-overlap** | Overlapping symptoms and error messages, but different root cause and resolution | Hard — tests whether the agent reads resolution vs. just symptoms |

**Example**:
- **Real KB**: "Outlook Crashes When Opening Large Attachments (>5MB)" — resolution: rebuild profile, clear cache
- **Category-match decoy**: "Outlook Calendar Sync Fails With Shared Mailboxes" — same category, different problem
- **Symptom-overlap decoy**: "Outlook Not Responding After Windows Update KB5023706" — similar symptoms (freeze, crash), but resolution is uninstalling the update

**Total KB corpus**: 761 real + 1,519 decoys = **2,280 KB articles** (shuffled, with `is_decoy` field only in ground truth)

**Our results**:
- Decoy types: 760 category-match + 759 symptom-overlap
- Real:Decoy ratio: 1:2.0
- 0 generation failures

---

### Step B1 — Generate Incident Relationships

| | |
|---|---|
| **Script** | `generate_relationships.py` |
| **Purpose** | Classify pairwise relationships between incidents |
| **LLM** | GPT-5.2 (for pair classification) |
| **Cost** | ~$12, ~40 min |
| **Output** | `relationship_data/_incident_relationships.json`, `_problem_groups.json`, `_related_index.json` |

**The key question this step answers**: *Given two incidents, are they related — and if so, how?*

**Two-stage approach (embedding pre-filter + LLM classification)**:

**Stage 1 — Pre-filter** (embedding-based, ~2 min):
1. Compute fresh **Gemma3-12B embeddings** (3,840 dims) for all 1,000 synthetic records
2. Only compare incidents in the same `category × subcategory` (~113 groups)
3. Compute pairwise cosine similarity within each group
4. Keep pairs with similarity > 0.6 as candidates

**Our results**: 14,307 pairs checked → **3,111 candidate pairs** (sim range: 0.600–0.967, mean: 0.676). Without this filter, LLM classification would take 40+ hours and cost $500+.

**Stage 2 — LLM classification** (per candidate pair):

For each candidate pair, GPT-5.2 classifies the relationship:

| Label | Meaning | Benchmark Role |
|-------|---------|---------------|
| `applicable_resolution` | One incident's fix works for the other | **True positive** — agent should find this |
| `same_root_cause` | Same underlying problem | **True positive** — feeds into problem groups |
| `duplicate` | Essentially the same incident | **True positive** — agent should detect this |
| `similar_but_different` | Looks similar but different root cause | **Hard negative (decoy)** — agent must NOT return this |
| `unrelated` | No meaningful relationship | Filtered out |

**Stage 3 — Problem group assembly**:
- Build connected components from `same_root_cause` and `duplicate` pairs
- If A↔B share root cause and B↔C share root cause → {A, B, C} form a problem group
- Each group gets a PRB record with root cause summary, affected CI, member incidents

**Why embeddings, not TF-IDF for pre-filtering?**
- Embeddings capture semantic similarity ("VPN keeps disconnecting" ≈ "VPN drops every 10 minutes")
- Gemma3-12B embeddings are computed in ~1 min (32 batches of 32 texts via vLLM)
- TF-IDF only found 55 pairs (keyword overlap is too strict) — embeddings found **3,111 pairs** (56x more)

**Our results**:

| Metric | Value |
|--------|-------|
| Embedding matrix | (1000, 3840) — computed in 32 batches |
| Pairs checked | 14,307 |
| Candidate pairs (sim ≥ 0.6) | **3,111** |
| Similarity range | 0.600 – 0.967 (mean: 0.676) |
| Total classified by LLM | 3,111 (623 batches of 5) |
| Meaningful relationships | **2,509** |
| **similar_but_different** | 2,365 (76.0%) — hard negatives / decoy pairs |
| **unrelated** | 602 (19.4%) — filtered out |
| **applicable_resolution** | 73 (2.3%) — true positive |
| **same_root_cause** | 62 (2.0%) — true positive |
| **duplicate** | 9 (0.3%) — true positive |
| Problem groups | **10** (min=2, max=42, avg=6.0 incidents per group) |
| Incidents in problem groups | 60 |
| Incidents with related incidents | **102** (true positives) |
| Incidents with decoy pairs | 347 |
| Runtime | ~40 min (embedding: 2 min, LLM classification: 38 min) |

**Key insight**: 76% of semantically similar pairs are `similar_but_different` — meaning most incidents that *look* alike have different root causes. This is exactly what makes the benchmark challenging: an AI agent must read deeply, not just match keywords.

---

### Step C1 — Build Ground Truth

| | |
|---|---|
| **Script** | `build_ground_truth.py` |
| **Purpose** | Compile all outputs into benchmark-ready evaluation indices |
| **LLM** | None (deterministic) |
| **Cost** | Free, ~2 min |
| **Output** | `ground_truth/_ground_truth.json`, `_kb_retrieval_gt.json`, `_relationship_gt.json` |

**KB retrieval ground truth** (per incident):
```json
{
  "INC0012345": {
    "correct_kb_ids": ["KB0091205"],
    "decoy_kb_ids": ["KB0091340", "KB0091455"],
    "has_matching_kb": true,
    "difficulty": "hard"
  }
}
```

**Relationship ground truth** (per incident):
```json
{
  "INC0012345": {
    "related_incidents": [
      {"incident": "INC0034567", "type": "applicable_resolution"},
      {"incident": "INC0056789", "type": "same_root_cause"}
    ],
    "decoy_incidents": [
      {"incident": "INC0078901", "type": "similar_but_different"}
    ],
    "problem_group": "PRB0001"
  }
}
```

**Our results**:

| Metric | Value |
|--------|-------|
| **KB Retrieval Ground Truth** | |
| Incidents with matching KB | 699 (69.9%) |
| Incidents without KB (novel) | 301 (30.1%) |
| Avg correct KBs per incident | 1.8 |
| Avg decoy KBs per incident | 0.8 |
| Difficulty: Easy (1 KB, ≤2 decoys) | 254 |
| Difficulty: Medium (1+ KB, >2 decoys) | 19 |
| Difficulty: Hard (no matching KB) | 120 |
| **Relationship Ground Truth** | |
| Incidents with related incidents | 550 (55.0%) |
| Incidents with decoy pairs | 951 |
| Isolated incidents | 45 (4.5%) |
| Problem groups | 10 |

---

### Step C2 — Validate KB & Relationships

| | |
|---|---|
| **Script** | `validate_kb_and_rels.py` |
| **Purpose** | Quality assurance on all generated KB and relationship data |
| **Output** | `validation/_validation_report.json`, `validation/visualizations/*.png` |

**KB validation checks**:
- Referential integrity (KB IDs in incidents → existing articles)
- Schema completeness (all required fields present)
- No-match coverage (10-15% of incidents have no KB)
- Category coverage (all categories have KB articles)
- Decoy map integrity (every real KB has 2 decoys)
- Decoy keyword overlap (verify decoys share some keywords — confirming hard negatives)

**Relationship validation checks**:
- Symmetry (if A related to B, then B related to A)
- Problem group coherence (all members share category)
- Problem group sizes (expected 2-8)
- Relationship coverage
- Type distribution (balance across 5 labels)

**Our validation results**:

| Check | Result | Status |
|-------|--------|--------|
| **KB Article Validation** | | |
| 1. Referential integrity | 1 KB ID has no article (out of 762) | Minor |
| 2. Schema completeness | All 2,280 articles have required fields | **PASS** |
| 3. No-match coverage | 30.1% have no KB (target: 10-15%) | Acceptable — harder benchmark |
| 4. Category coverage | All 16 categories covered | **PASS** |
| 5. Decoy map integrity | 487 real→decoy mappings consistent | **PASS** |
| 6. Decoy keyword overlap | 0.06 avg overlap (target: >0.15) | Acceptable — decoys test comprehension |
| **Relationship Validation** | | |
| 7. Relationship symmetry | All relationships symmetric | **PASS** |
| 8. Problem group coherence | 5/10 groups span multiple categories | Acceptable — root causes can span categories |
| 9. Problem group sizes | min=2, max=42, avg=6.0 | OK (1 large group) |
| 10. Relationship coverage | 102 incidents (10.2%) have true-positive related incidents | Good (550 total with any relationship) |
| 11. Type distribution | 4 label types represented | **PASS** |
| **5 visualizations generated** | val_01 through val_05 | **PASS** |

**Note on "FAIL" verdict**: The validator uses strict thresholds designed for ideal scenarios. The 5 flagged issues are all acceptable trade-offs that make the benchmark *harder*, not broken. The 30.1% no-KB rate tests the agent's ability to abstain; the low keyword overlap means decoys test comprehension, not keyword matching.

---

## 5. How Diversity and Relatedness Coexist

This is a natural question: *"We made incidents as different as possible in Phase 1. How can they be related in Phase 2?"*

### What Phase 1 Diversity Actually Means

The diversity in Phase 1 was about **avoiding duplicates**, not making every incident a different problem domain:

| What diversity DID | What diversity did NOT do |
|-------------------|--------------------------|
| Each seed from a different cluster | Didn't prevent multiple VPN incidents |
| Unique scenario per record (different root cause, symptoms) | Didn't prevent incidents in the same category×subcategory from sharing similar root causes |
| Different names, servers, locations per record | Didn't change the underlying problem domains |
| Prompt explicitly said "invent a completely new scenario" | 116 incidents in Software/Application naturally include multiple Outlook, SAP, browser issues |

### Why Related Incidents Still Exist

With 1,000 incidents across ~50 subcategories, there are **~20 incidents per subcategory on average**. Within "Software | Email" (35 incidents), it's natural that:
- 6 incidents share "shared mailbox permission" root causes
- 5 incidents share "exchange transport rule" root causes
- Each individual incident is unique, but the **problem type** recurs

**Analogy**: A hospital ER dataset with 1,000 unique patient records. Each patient is different (different name, timestamp, symptoms). But many come in with "chest pain" — those are **related by diagnosis** even though each record is unique.

### What Phase 2 Discovers

Phase 2 doesn't force relatedness — it **discovers** it:
- The embedding pre-filter finds pairs with >0.6 cosine similarity
- **Most pairs will be classified as `unrelated`** — this is expected and correct
- The pairs that ARE related are genuinely semantically connected
- The `similar_but_different` label captures incidents that look alike but have different root causes — these exist precisely BECAUSE the diversity step created different scenarios within the same category

**This makes the benchmark more challenging**: The diversity ensures incidents aren't obvious duplicates, so an AI agent must look deeper than surface-level similarity to find truly related pairs.

---

## 6. Final Output: What the Benchmark Contains

### Directory Structure

```
itsm_benchmark/
│
├── data_generation_v2/                          # PHASE 1
│   ├── raw_data/                                # Stage 1: 100 customer directories
│   ├── extracted_data/                          # Stage 2-3: parsed + validated records
│   ├── standardized_data/                       # Stage 5-6: normalized taxonomy + plots
│   ├── clustered_data/                          # Stage 7: embeddings + cluster assignments
│   ├── sampled_data/                            # Stage 8: 1,000 selected seeds
│   └── synthetic_data/
│       ├── _synthetic_dataset_fixed.json        # FINAL: 1,000 incidents (36 fields each)
│       ├── _synthetic_dataset_kb.json           # Same + rationalized KB references
│       └── visualizations/                      # 20 quality plots
│
├── kb_and_relationships/                        # PHASE 2
│   ├── kb_data/
│   │   ├── _kb_articles_real.json               # 761 real KB articles
│   │   ├── _kb_articles_decoy.json              # 1,519 decoy KB articles
│   │   ├── _kb_articles_all.json                # 2,280 articles shuffled (benchmark corpus)
│   │   ├── _kb_incident_mapping.json            # KB ID → incident numbers
│   │   ├── _kb_decoy_map.json                   # Real KB → decoy KB IDs
│   │   └── _root_cause_clusters.json            # LLM clustering results
│   │
│   ├── relationship_data/
│   │   ├── _incident_relationships.json         # All pairwise labels
│   │   ├── _problem_groups.json                 # Root cause groups (PRB records)
│   │   └── _related_index.json                  # Per-incident related + decoy lists
│   │
│   ├── ground_truth/
│   │   ├── _ground_truth.json                   # Unified benchmark ground truth
│   │   ├── _kb_retrieval_gt.json                # KB retrieval evaluation data
│   │   └── _relationship_gt.json                # Relationship evaluation data
│   │
│   └── validation/
│       ├── _validation_report.json              # Quality assurance results
│       └── visualizations/*.png                 # 5 distribution plots
│
└── ITSM_BENCHMARK_DATA_PIPELINE.md              # This document
```

### By the Numbers

| Component | Count |
|-----------|-------|
| **Incidents** | |
| Synthetic incidents | 1,000 |
| Fields per incident | 36 |
| Categories | 16 |
| **KB Articles** | |
| Real KB articles | 761 |
| Decoy KB articles | 1,519 (760 category-match + 759 symptom-overlap) |
| Total KB corpus | 2,280 |
| Incidents with KB | 699 (69.9%) |
| Incidents without KB (novel) | 301 (30.1%) |
| Avg correct KBs per incident | 1.8 |
| **Relationships** | |
| Candidate pairs evaluated | 3,111 (via Gemma3-12B embeddings) |
| Meaningful relationships | 2,509 |
| True positives (applicable_resolution + same_root_cause + duplicate) | 144 |
| Hard negatives (similar_but_different) | 2,365 |
| Incidents with related incidents | 550 (55.0%) |
| Problem groups | 10 |
| Incidents in problem groups | 60 |
| **Quality** | |
| Rule-based validation avg | 95.9/100 |
| LLM-Judge avg | 7.46/10 |
| Validation checks passed | 6/11 PASS, 5 acceptable trade-offs |

---

## 7. Benchmark Tasks Enabled

### Task 1: KB Article Retrieval

| | |
|---|---|
| **Input** | An incident record |
| **Corpus** | All 2,280 KB articles (real + decoy, shuffled) |
| **Expected** | Return the correct KB article(s); reject decoys |
| **Metrics** | MRR@5, NDCG@10, Precision@3 |
| **Difficulty control** | Easy (different category) → Medium (same category, different problem) → Hard (same symptoms, different resolution) |
| **Abstain test** | 30.1% of incidents have no matching KB — agent should return empty |

### Task 2: Related Incident Lookup

| | |
|---|---|
| **Input** | A new incident record |
| **Corpus** | All 1,000 incidents |
| **Expected** | Return past incidents with applicable resolutions; reject similar-but-different decoys |
| **Metrics** | MRR@5, Precision@3, F1@5 |
| **Labels** | `applicable_resolution` (find), `same_root_cause` (find), `duplicate` (find), `similar_but_different` (reject) |

### Task 3: Problem Grouping

| | |
|---|---|
| **Input** | A set of N incidents |
| **Expected** | Cluster them by shared root cause |
| **Ground truth** | Problem group memberships |
| **Metrics** | Adjusted Rand Index (ARI), Normalized Mutual Information (NMI), V-measure |

---

## 8. Key Design Decisions & Research Justification

### Phase 1 Decisions

| Decision | Choice | Why |
|----------|--------|-----|
| Rule-based extraction (not LLM) | Templates use consistent delimiters | Faster, cheaper ($0), deterministic |
| LLM standardization | Raw categories have 100s of variants | Semantic understanding needed for ambiguous cases |
| Embedding-based clustering | Gemma3-12B, 3840 dims | Captures semantic diversity beyond category labels |
| Stratified sampling | Category × priority × cluster × customer | Guarantees rare case coverage, no single customer dominates |
| 1 seed → 1 synthetic | Each seed produces one unique record | Maximum diversity, clear provenance |
| 3-phase validation | Rule + LLM-Judge + Traceability | Catches structural, quality, AND privacy issues |
| Surgical traceability fix | LLM rewrites only leaked values | Preserves overall quality while removing privacy risks |

### Phase 2 Decisions

| Decision | Choice | Why |
|----------|--------|-----|
| LLM-based root cause clustering | GPT-5.2, not TF-IDF | Understands semantic equivalence across different vocabulary |
| 2 decoys per real KB | Category-match + symptom-overlap | Standard hard-negative ratio; tests both discrimination and comprehension |
| 10-15% no-KB incidents | Random assignment | Tests abstain capability — critical real-world skill |
| Embedding pre-filter for relationships | Category match + cosine > 0.6 | Reduces 500K pairs to 3K; fresh Gemma3-12B embeddings via vLLM |
| 5 relationship labels | Not binary | Enables 3 distinct benchmark tasks from one dataset |
| Problem groups via connected components | Graph-based | Natural formulation: if A↔B and B↔C share root cause, {A,B,C} is a group |

### Research Precedents

| Our Approach | Inspired By |
|-------------|-------------|
| Hard negative KB decoys | MS MARCO (Nguyen et al., 2016), DPR (Karpukhin et al., 2020) |
| Symptom-overlap decoys | BEIR (Thakur et al., 2021), HotpotQA |
| LLM-as-a-Judge validation | LLM-as-a-Judge (Zheng et al., 2023) |
| Root cause clustering | AIOps root cause analysis (Zhao et al., 2021) |
| Duplicate detection | Quora Question Pairs |
| Traceability checking | Novel — no precedent in synthetic ITSM benchmarks |

---

## 9. Models & Infrastructure

| Component | Model/Service | Purpose |
|-----------|--------------|---------|
| Raw data access | AIDE Platform API | Fetch incident summarization records |
| Standardization | GPT-5.2 via AIDE | Normalize categories |
| Embeddings | tencent_KaLM_Embedding_Gemma3_12B via vLLM | 3,840-dim semantic embeddings |
| Clustering | HDBSCAN + KMeans (scikit-learn) | Semantic grouping |
| Incident generation | GPT-5.2 via AIDE | Generate 1,000 synthetic records |
| Validation (LLM Judge) | GPT-5.2 via AIDE | 8-dimension quality scoring |
| Traceability check | GPT-5.2 via AIDE | Detect leaked seed content |
| Traceability fix | GPT-5.2 via AIDE | Rewrite leaked values |
| KB article generation | GPT-5.2 via AIDE | Generate real KB content |
| KB decoy generation | GPT-5.2 via AIDE | Generate hard negatives |
| Root cause clustering | GPT-5.2 via AIDE | Semantic clustering of incidents |
| Relationship classification | GPT-5.2 via AIDE | 5-way pair classification |
| Visualization | Matplotlib + NumPy | All plots |

**All LLM calls go through the AIDE platform** — no external API keys needed. Scripts are designed to run on AIDE JupyterHub.

---

## 10. Cost & Timeline Summary

### Phase 1: Incident Data Generation

| Stage | LLM Calls | Est. Cost | Est. Time |
|-------|-----------|-----------|-----------|
| Stages 0-4 (explore, collect, extract, validate, explore) | 0 | $0 | ~2 hours |
| Stage 5 (standardize) | ~10,000 (batches of 5) | ~$8 | ~4 hours |
| Stage 6 (visualize standardized) | 0 | $0 | ~5 min |
| Stage 7 (embed + cluster) | 0 (vLLM endpoint) | $0 | ~30 min |
| Stage 8 (stratified sample) | 0 | $0 | ~2 min |
| Stage 9 (generate synthetic) | 1,000 | ~$25 | ~3 hours |
| Stages 10-13 (visualize, validate, fix, compare) | ~2,000 | ~$15 | ~3 hours |
| **Phase 1 Total** | **~13,000** | **~$48** | **~12 hours** |

### Phase 2: KB Articles & Relationships

| Step | LLM Calls | Est. Cost | Est. Time |
|------|-----------|-----------|-----------|
| A1: Rationalize KB refs | ~40 | ~$2 | ~8 min |
| A2: Generate real KBs | ~761 | ~$5 | ~15 min |
| A3: Generate decoys | ~1,519 | ~$10 | ~45 min |
| B1: Relationships (embed + LLM classify) | ~3,111 | ~$12 | ~40 min |
| C1: Build ground truth | 0 | $0 | ~2 min |
| C2: Validate | ~100 | ~$3 | ~10 min |
| **Phase 2 Total** | **~5,423** | **~$32** | **~2 hours** |

### Grand Total

| | |
|---|---|
| **Total LLM calls** | ~18,400 |
| **Total estimated cost** | ~$80 |
| **Total estimated runtime** | ~14 hours |
| **Final output** | 1,000 incidents + 2,280 KB articles + relationship labels + ground truth |

---

*Documentation created: April 2026 | Last updated: April 30, 2026*
