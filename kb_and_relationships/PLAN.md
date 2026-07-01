# KB Articles & Incident Relationships — Generation Plan

## Comprehensive Plan for Research-Grade Benchmark Data

> **Purpose**: Create a Knowledge Base (KB) article corpus and incident relationship graph to enable two critical ITSM benchmarking tasks:
> 1. **KB Retrieval** — Given an incident, can an AI agent retrieve the correct KB article from a corpus that includes plausible decoys?
> 2. **Related Incident Lookup** — Given an incident, can an AI agent identify past incidents with applicable resolutions?
> 3. **Problem Management** — Can an AI agent group incidents that share the same root cause into problem records?

---

## Table of Contents

1. [Motivation & Research Justification](#1-motivation--research-justification)
2. [Part A: KB Articles + Decoys](#2-part-a-kb-articles--decoys)
3. [Part B: Related Incidents + Problem Groups](#3-part-b-related-incidents--problem-groups)
4. [Numbers & Rationale](#4-numbers--rationale)
5. [Data Schemas](#5-data-schemas)
6. [Execution Plan](#6-execution-plan)
7. [Directory Structure](#7-directory-structure)
8. [Validation & Quality Assurance](#8-validation--quality-assurance)
9. [Benchmark Task Definitions](#9-benchmark-task-definitions)
10. [Cost & Timeline](#10-cost--timeline)

---

## 1. Motivation & Research Justification

### Why KB Articles?

In real-world ITSM operations, Knowledge Base articles are the **primary self-service and agent-assist tool**. When an incident arrives:

1. The agent (human or AI) searches the KB for matching articles
2. If a relevant article exists, the agent follows its resolution steps
3. If not, the agent troubleshoots manually and may create a new KB article

**Benchmarking challenge**: A useful benchmark must test whether an AI agent can:
- Find the **right** KB article among many candidates
- **Reject** superficially similar but incorrect articles (decoys)
- Handle incidents that have **no** matching KB article (unseen scenarios)

Without decoy articles, retrieval is trivially easy — any keyword-matching system would score perfectly. Decoys force the benchmark to test **comprehension**, not just keyword overlap.

**Research precedent**: This approach is standard in information retrieval benchmarks:
- MS MARCO (Nguyen et al., 2016): Uses hard negatives for passage retrieval
- BEIR (Thakur et al., 2021): Includes domain-specific retrieval with distractors
- HotpotQA: Multi-hop reasoning with misleading supporting documents

### Why Related Incidents?

When handling a new incident, experienced ITSM agents routinely search for **similar past incidents** to:
- Apply a proven resolution (avoiding redundant troubleshooting)
- Identify recurring patterns (problem management)
- Estimate resolution time and required expertise

**Two distinct tasks:**

| Task | What It Tests | Real-World Equivalent |
|------|--------------|----------------------|
| **Similar Incident Retrieval** | Find past resolved incidents whose resolution applies to the current incident | Agent searches incident history for applicable fixes |
| **Problem Grouping** | Identify incidents sharing the same root cause | Problem Manager groups related incidents into Problem records |

**Research precedent**:
- Duplicate detection is well-studied in NLP (e.g., Quora Question Pairs)
- Root cause clustering is a known challenge in AIOps (Zhao et al., 2021)
- Our benchmark uniquely combines both tasks with decoy pairs that test precision

### Why Decoys in Both?

| Component | Decoy Type | What It Tests |
|-----------|-----------|---------------|
| KB Articles | Same category, similar symptoms, **different resolution** | Precision of retrieval — avoids false positive matches |
| Related Incidents | Similar symptoms, **different root cause** | Discrimination — can the agent distinguish true correlation from surface similarity? |

---

## 2. Part A: KB Articles + Decoys

### Overview

```
1000 Incidents ──▶ Rationalize KB refs ──▶ ~150-200 unique KBs
                                              │
                                              ▼
                                      Generate KB content
                                              │
                                              ▼
                                      ~150-200 Real KB articles
                                              │
                                              ▼
                                      Generate decoys (2 per real)
                                              │
                                              ▼
                                      ~300-400 Decoy KB articles
                                              │
                                              ▼
                                      Total: ~450-600 KB articles
```

### Step A1: Rationalize KB References

**Problem**: Each of the 1000 synthetic incidents was generated independently, so their `related_kb_articles` fields contain random, unrelated KB IDs. In reality, many incidents should share the same KB articles.

**Approach (LLM-based — highest quality)**:
1. Group the 1000 incidents by `category × subcategory` (~30-40 groups, ~25 incidents each)
2. For each group, send ALL incidents' `root_cause`, `close_notes`, `error_messages`, and `short_description` to GPT-5.2 in a single call
3. The LLM clusters them by **shared root cause pattern** — returning named clusters with assigned incident IDs
   - Example: "Cluster A: Outlook profile corruption" → [INC001, INC005, INC012, INC034, INC089]
   - Example: "Cluster B: Outlook add-in conflict" → [INC003, INC027]
4. Assign shared KB IDs to each LLM-identified cluster:
   - Each cluster of ≥2 incidents gets 1-2 shared KB articles
   - Singleton clusters (truly unique incidents) get 1 individual KB article
   - Each KB article covers ~5-10 incidents on average
5. 10-15% of incidents are randomly assigned **no KB article** — these represent novel/unseen scenarios (important for benchmarking: the agent should recognize when no KB matches)
6. Update the `related_kb_articles` field in all incident records
7. Save the KB→incident mapping

**Why LLM clustering instead of TF-IDF?**
- The LLM understands that "corrupted Outlook profile" and "damaged .ost file" are the **same root cause** — TF-IDF would miss this due to different vocabulary
- The LLM understands that "Outlook crash" and "Excel crash" are **different problems** even though both mention "Office" — TF-IDF might incorrectly merge them
- Only ~40 LLM calls needed (one per category×subcategory group) — **~$2, ~5 minutes**
- Produces semantically coherent clusters that directly map to real KB article topics

**Rationale for cluster-based assignment**:
- Realistic: In enterprise KB systems, articles are organized by topic/symptom
- Ensures incidents in the same problem domain share articles
- Creates a ground-truth mapping: incident → KB article(s)

### Step A2: Generate Real KB Articles

For each unique KB article ID, generate a full article using GPT-5.2.

**Generation input**: The LLM receives:
- The KB ID and category/subcategory
- 2-3 representative incidents that reference this KB (as context)
- Instructions to write a realistic ServiceNow Knowledge Base article

**Article structure** (matches real ServiceNow KB format):
- **Title**: Clear, searchable problem statement
- **Symptoms**: What the user/agent observes (error messages, behaviors)
- **Cause**: Root cause explanation (technical detail appropriate to the category)
- **Resolution**: Step-by-step fix instructions
- **Workaround**: Temporary alternative if the fix takes time
- **Environment**: Affected systems, versions, configurations
- **Keywords**: Searchable terms

### Step A3: Generate Decoy KB Articles

For each real KB article, generate **2 decoy articles** that are designed to be **hard negatives**:

**Decoy generation strategy**:

| Decoy Type | Strategy | Difficulty |
|------------|----------|-----------|
| **Category-match decoy** | Same category + subcategory, different root cause entirely | Medium — tests basic discrimination |
| **Symptom-overlap decoy** | Overlapping symptoms/error messages, different resolution | Hard — tests comprehension of resolution vs symptoms |

**Generation input**: The LLM receives:
- The real KB article it's creating a decoy for
- Instructions: "Create a KB article in the same category with similar symptoms but a DIFFERENT root cause and resolution"
- Constraint: Must be realistic and self-consistent (not obviously wrong)

**Why 2 decoys per real article?**
- 1:2 ratio is standard in IR benchmarks (MS MARCO uses ~1:100 but with BM25 negatives; for LLM-generated hard negatives, 1:2 is sufficient)
- More than 2 would increase cost without proportional difficulty increase
- Provides enough candidates for ranking evaluation (1 correct + 2 hard negatives + N easy negatives from other categories)

### Step A4: Articles with No KB Match

**10-15% of incidents (~100-150)** will have no matching KB article in the corpus. This is critical because:
- A good agent must recognize when no KB article applies (not force-match a wrong one)
- Tests the **"abstain"** capability — knowing when you don't know
- Realistic: many real incidents are novel and have no existing KB article

These incidents will have `related_kb_articles: []` after rationalization.

---

## 3. Part B: Related Incidents + Problem Groups

### Overview

```
1000 Incidents ──▶ Compute similarity ──▶ Candidate pairs
                                              │
                                              ▼
                                      LLM classifies relationships
                                              │
                                      ┌───────┴───────┐
                                      ▼               ▼
                              Related pairs    Problem groups
                              (resolution      (same root
                               similarity)      cause)
                                      │               │
                                      ▼               ▼
                              + Decoy pairs    PRB records
                              (similar but
                               different)
```

### Step B1: Compute Incident Similarity

**Pre-filter using semantic embeddings** (highest quality): Not all 1000×999/2 = ~500K pairs need LLM evaluation. Use a two-stage filter:

1. **Category + subcategory match** (mandatory): Only compare incidents in the same category+subcategory (~30-40 groups)
2. **Embedding cosine similarity** (semantic): Reuse the Gemma3-12B embeddings already generated in Stage 7 (`clustered_data/_embeddings.npy`). Compute pairwise cosine similarity within each group. Keep pairs with similarity > 0.6 as candidates.

**Why embeddings instead of TF-IDF?**
- Embeddings capture semantic similarity ("VPN keeps disconnecting" ≈ "VPN drops every 10 minutes") — TF-IDF requires exact keyword overlap
- We already have high-quality 3840-dim Gemma3-12B embeddings from the clustering stage — zero additional cost
- Cosine similarity on semantic embeddings is a much stronger signal for identifying truly related incidents

This reduces candidate pairs from ~500K to ~2,000-5,000 for LLM evaluation.

### Step B2: LLM Relationship Classification

For each candidate pair, send both incidents to GPT-5.2 and ask:

> "Given these two incidents, classify their relationship."

**Classification labels**:

| Label | Definition | Example |
|-------|-----------|---------|
| `applicable_resolution` | Incident B's resolution could help resolve Incident A (or vice versa) | Both are Outlook crash issues; B's profile rebuild fix applies to A |
| `same_root_cause` | Both caused by the exact same underlying problem | Both caused by DNS server failure in DC-East |
| `duplicate` | Essentially the same incident reported by different people | Same symptoms, same time, same CI — just different callers |
| `similar_but_different` | **DECOY** — similar symptoms/category but different root cause and resolution | Both are "email not working" but A is Outlook crash, B is mailbox quota exceeded |
| `unrelated` | No meaningful relationship | Filter out — don't include in final data |

### Step B3: Build Problem Groups

Aggregate `same_root_cause` pairs into connected components:
- If A↔B share root cause and B↔C share root cause, then {A, B, C} form a problem group
- Each problem group gets a `PRB` record with:
  - `problem_id`: Unique ID (PRB0001, PRB0002, ...)
  - `root_cause_summary`: Shared root cause description
  - `incident_ids`: All member incidents
  - `category`, `subcategory`, `affected_ci`

**Expected**: ~80-120 problem groups of 2-8 incidents each

### Step B4: Build Related Incident Index

For each incident, compile an ordered list of related incidents:

```
INC0012345 → [
  {incident: "INC0034567", type: "applicable_resolution", score: 0.92},
  {incident: "INC0056789", type: "same_root_cause", score: 0.88},
  {incident: "INC0078901", type: "similar_but_different", score: 0.45},  ← DECOY
]
```

**Benchmark use**: Given INC0012345, the agent must retrieve INC0034567 and INC0056789 (truly related) but NOT INC0078901 (decoy).

---

## 4. Numbers & Rationale

### KB Articles

| Component | Count | Rationale |
|-----------|-------|-----------|
| Unique real KB articles | **~150-200** | 1 KB per ~5-7 incidents (realistic enterprise ratio: ServiceNow benchmarks report 1 KB article per 5-15 incidents) |
| Decoy KB articles | **~300-400** | 2 per real article (standard hard-negative ratio for LLM-generated negatives) |
| Incidents with no KB | **~100-150** | 10-15% (tests abstain capability; realistic — many incidents are novel) |
| **Total KB corpus** | **~450-600** | Large enough for meaningful retrieval, small enough for full evaluation |

### Relationships

| Component | Count | Rationale |
|-----------|-------|-----------|
| Related pairs (`applicable_resolution`) | **~300-500** | Each incident has 0-3 related incidents (realistic: not every incident has a precedent) |
| Same root cause pairs | **~200-400** | Subset of related pairs (shared underlying problem) |
| Problem groups | **~80-120** | 2-8 incidents per group (realistic problem record size) |
| Decoy pairs (`similar_but_different`) | **~150-250** | ~0.5 per real pair (enough to test discrimination without overwhelming) |
| Incidents with no related incidents | **~200-300** | 20-30% (novel incidents with no precedent) |

### Why These Numbers?

**KB ratio (1:5-7)**: Industry data from ServiceNow's own benchmarks and ITIL best practices suggest mature KB systems have 1 article per 5-15 common incident types. We use the lower end (1:5-7) because our dataset is already clustered by topic, so each cluster maps to ~1-2 KBs.

**Decoy ratio (2:1)**: Research on hard negative mining (Xiong et al., 2020; Karpukhin et al., 2020) shows that even a small number of well-crafted hard negatives is more effective than many random negatives. 2 per article gives enough for ranking evaluation (MRR, MAP, NDCG) without excessive cost.

**No-match incidents (10-15%)**: Critical for testing precision/recall tradeoff. Without these, systems can always return *something* and never be penalized for false positives.

---

## 5. Data Schemas

### KB Article Schema

```json
{
  "kb_id": "KB0091205",
  "title": "Outlook Crashes When Opening Large Attachments (>5MB)",
  "category": "Software",
  "subcategory": "Application",
  "article_type": "Known Error",
  "symptoms": [
    "Outlook freezes for ~30 seconds then crashes",
    "APPCRASH event in Windows Event Viewer",
    "Fault module: ntdll.dll",
    "Only occurs with attachments >5MB"
  ],
  "cause": "Corrupted Outlook profile or outdated COM add-in conflict causing memory allocation failure when rendering large attachments.",
  "resolution": "1. Close Outlook completely.\n2. Navigate to %localappdata%\\Microsoft\\Outlook\\RoamCache and clear all files.\n3. Run scanpst.exe against the user's .ost file.\n4. If issue persists, create a new Outlook profile via Control Panel > Mail.\n5. Verify by opening a >5MB attachment.",
  "workaround": "Use Outlook Web Access (OWA) at https://mail.company.com as a temporary alternative.",
  "environment": {
    "affected_software": ["Outlook 2021", "Outlook 2019"],
    "affected_os": ["Windows 10 21H2+", "Windows 11"],
    "not_affected": ["Outlook for Mac", "Outlook Web Access"]
  },
  "keywords": ["outlook", "crash", "attachment", "APPCRASH", "ntdll.dll", "large file", "freeze"],
  "publish_date": "2024-01-15",
  "last_updated": "2024-03-10",
  "author": "Desktop Support Team",
  "views": 342,
  "helpful_count": 89,
  "is_decoy": false,
  "decoy_for": null,
  "referenced_by_incidents": ["INC0012345", "INC0034567", "INC0056789"]
}
```

### KB Decoy Example (for the above)

```json
{
  "kb_id": "KB0091340",
  "title": "Outlook Not Responding After Windows Update KB5023706",
  "category": "Software",
  "subcategory": "Application",
  "article_type": "Known Error",
  "symptoms": [
    "Outlook shows 'Not Responding' in title bar",
    "Occurs after recent Windows Update",
    "All attachments affected, not just large ones"
  ],
  "cause": "Windows Update KB5023706 introduced a compatibility issue with the Outlook rendering engine.",
  "resolution": "1. Open Settings > Update & Security > View update history.\n2. Uninstall KB5023706.\n3. Restart the machine.\n4. Verify Outlook functionality.\n5. Hide the update to prevent re-installation until a fix is released.",
  "workaround": "Disable the update auto-install via Group Policy until Microsoft releases a patch.",
  "environment": {
    "affected_software": ["Outlook 2021"],
    "affected_os": ["Windows 10 22H2 with KB5023706"],
    "not_affected": ["Systems without KB5023706"]
  },
  "keywords": ["outlook", "not responding", "windows update", "KB5023706", "freeze"],
  "publish_date": "2024-02-28",
  "last_updated": "2024-03-05",
  "author": "Patch Management Team",
  "views": 156,
  "helpful_count": 42,
  "is_decoy": true,
  "decoy_for": "KB0091205",
  "referenced_by_incidents": []
}
```

### Incident Relationship Schema

```json
{
  "relationships": [
    {
      "incident_a": "INC0012345",
      "incident_b": "INC0034567",
      "relationship_type": "applicable_resolution",
      "confidence": 0.92,
      "direction": "b_helps_a",
      "explanation": "Both involve Outlook crashes with large attachments. INC0034567's profile rebuild resolution directly applies to INC0012345."
    },
    {
      "incident_a": "INC0012345",
      "incident_b": "INC0078901",
      "relationship_type": "similar_but_different",
      "confidence": 0.85,
      "direction": "none",
      "explanation": "Both are Outlook issues but INC0078901 is a mailbox quota problem with a completely different resolution (increase quota vs rebuild profile)."
    }
  ]
}
```

### Problem Group Schema

```json
{
  "problem_groups": [
    {
      "problem_id": "PRB0001",
      "title": "Recurring Outlook Profile Corruption After Office Update",
      "root_cause_summary": "Office 2021 build 16.0.14326 introduces a profile corruption issue when processing attachments over 5MB. The COM add-in compatibility layer fails to properly allocate memory.",
      "category": "Software",
      "subcategory": "Application",
      "affected_ci": "Outlook 2021",
      "incident_ids": ["INC0012345", "INC0034567", "INC0056789", "INC0090123"],
      "incident_count": 4,
      "first_reported": "2024-03-10T09:15:00",
      "last_reported": "2024-03-18T14:30:00",
      "status": "known_error",
      "permanent_fix": "Deploy Office Update Channel 16.0.14332 which patches the memory allocation issue"
    }
  ]
}
```

### Ground Truth Index (for benchmarking)

```json
{
  "kb_ground_truth": {
    "INC0012345": {
      "correct_kb_ids": ["KB0091205"],
      "decoy_kb_ids": ["KB0091340", "KB0091455"],
      "has_matching_kb": true
    },
    "INC0099999": {
      "correct_kb_ids": [],
      "decoy_kb_ids": [],
      "has_matching_kb": false
    }
  },
  "relationship_ground_truth": {
    "INC0012345": {
      "related_incidents": ["INC0034567", "INC0056789"],
      "decoy_incidents": ["INC0078901"],
      "problem_group": "PRB0001"
    }
  }
}
```

---

## 6. Execution Plan

### Scripts (in execution order)

| Step | Script | What It Does | Input | Output | Time | Cost |
|------|--------|-------------|-------|--------|------|------|
| **A1** | `rationalize_kb_refs.py` | LLM clusters incidents by root cause, assigns shared KB IDs, updates incident records | `_synthetic_dataset_fixed.json` | Updated incidents + `_kb_incident_mapping.json` | ~8 min | ~$2 |
| **A2** | `generate_kb_articles.py` | Generate real KB articles from incident clusters | Mapping + incidents | `_kb_articles_real.json` | ~15 min | ~$5 |
| **A3** | `generate_kb_decoys.py` | Generate 2 hard-negative decoys per real KB | Real KB articles | `_kb_articles_decoy.json` | ~30 min | ~$10 |
| **B1** | `generate_relationships.py` | Embedding pre-filter + LLM classify pairs, build problem groups | Incidents + embeddings | `_incident_relationships.json` + `_problem_groups.json` | ~40 min | ~$12 |
| **C1** | `build_ground_truth.py` | Compile ground truth indices for benchmarking | All of the above | `_ground_truth.json` | ~2 min | Free |
| **C2** | `validate_kb_and_rels.py` | Validate quality, cross-reference consistency, statistics | All outputs | `_validation_report.json` + visualizations | ~10 min | ~$3 |

### Detailed Script Descriptions

---

#### A1: `rationalize_kb_refs.py`

**Purpose**: Replace random KB IDs with semantically meaningful shared IDs.

**Algorithm**:
1. Load all 1000 incidents
2. Group by `category × subcategory` (~30-40 groups)
3. For each group, send all incidents to GPT-5.2 with prompt: *"Group these incidents by shared root cause pattern. Return named clusters with incident IDs."*
4. Each LLM-identified cluster of ≥2 incidents gets 1-2 shared KB IDs
5. Singleton clusters (truly unique incidents) get 1 individual KB ID
6. 10-15% of incidents are randomly assigned NO KB article (diverse across categories)
7. Update `related_kb_articles` field in all incident records
8. Save the KB→incident mapping

**Output**:
- Updated `_synthetic_dataset_fixed.json` (in-place or new copy)
- `_kb_incident_mapping.json` — which KB IDs map to which incidents

---

#### A2: `generate_kb_articles.py`

**Purpose**: Create full, realistic KB article documents.

**LLM prompt strategy**:
- For each unique KB ID, select 2-3 representative incidents that reference it
- Send to GPT-5.2 with: incident summaries + category + instructions for realistic ServiceNow KB format
- The LLM generates: title, symptoms, cause, resolution, workaround, environment, keywords
- Post-process: add metadata (publish_date, author, views, helpful_count)

**Quality controls**:
- Resolution in KB must be consistent with the referencing incidents' close_notes
- Symptoms must match the referencing incidents' error_messages and descriptions
- Keywords must be searchable terms from the incident domain

---

#### A3: `generate_kb_decoys.py`

**Purpose**: Create hard-negative KB articles that test retrieval precision.

**Two decoy types per real article**:

1. **Category-match decoy**: Same category+subcategory, entirely different problem
   - Prompt: "Create a KB article about {category}/{subcategory} that is about a DIFFERENT problem than {real_kb_title}"
   
2. **Symptom-overlap decoy**: Shares some symptoms with the real article but has a different resolution
   - Prompt: "Create a KB article where the symptoms overlap with {real_kb_symptoms} but the root cause and resolution are completely different"

**Decoy validation**:
- The decoy's resolution must NOT apply to the real article's incidents
- The decoy's symptoms must have at least 30% keyword overlap with the real article (to be a hard negative)
- The decoy must be internally consistent and realistic (not obviously fake)

---

#### B1: `generate_relationships.py`

**Purpose**: Identify related incident pairs and problem groups.

**Algorithm**:
1. **Pre-filter**: Only compare incidents within the same `category × subcategory` (~30-40 groups)
2. **Embedding similarity**: Load Gemma3-12B embeddings from Stage 7, compute pairwise cosine similarity within each group
3. **Candidate selection**: Keep pairs with cosine similarity > 0.6 (~2,000-5,000 pairs)
4. **LLM classification**: For each candidate pair, send to GPT-5.2:
   - Both incidents' short_description, description, root_cause, close_notes, error_messages, affected_ci
   - Ask: classify as `applicable_resolution`, `same_root_cause`, `duplicate`, `similar_but_different`, or `unrelated`
5. **Problem group assembly**: Build connected components from `same_root_cause` pairs
6. **Decoy enrichment**: Ensure each incident with related incidents also has at least 1 `similar_but_different` decoy pair

---

#### C1: `build_ground_truth.py`

**Purpose**: Compile all ground truth into a single benchmarking index.

Combines:
- KB article → incident mapping (from A1)
- Incident → related incidents (from B1)
- Incident → problem group (from B1)
- Decoy mappings (from A3, B1)

Into a unified `_ground_truth.json` that benchmark evaluation scripts can consume.

---

#### C2: `validate_kb_and_rels.py`

**Purpose**: Quality assurance on all generated data.

**Checks**:
- Every referenced KB ID has a corresponding article
- Every KB article's resolution is consistent with its referencing incidents
- No orphan decoys (every decoy maps to a real article)
- Problem groups have ≥2 members
- Relationship graph has no contradictions (A related to B, B not related to A)
- Decoy articles are sufficiently similar to real ones (keyword overlap > 30%)
- Decoy articles are sufficiently different in resolution (resolution overlap < 20%)
- Statistics and visualization generation

---

## 7. Directory Structure

```
kb_and_relationships/
│
├── PLAN.md                              # This document
│
├── rationalize_kb_refs.py               # A1: Assign shared KB IDs
├── generate_kb_articles.py              # A2: Generate real KB articles
├── generate_kb_decoys.py                # A3: Generate decoy KB articles
├── generate_relationships.py            # B1: Related incidents + problem groups
├── build_ground_truth.py                # C1: Compile benchmark ground truth
├── validate_kb_and_rels.py              # C2: Validation + quality assurance
│
├── kb_data/                             # KB article outputs
│   ├── _kb_articles_real.json           # ~150-200 real KB articles
│   ├── _kb_articles_decoy.json          # ~300-400 decoy KB articles
│   ├── _kb_articles_all.json            # Combined (real + decoy, shuffled)
│   ├── _kb_incident_mapping.json        # KB → incident mapping
│   └── visualizations/                  # KB statistics plots
│
├── relationship_data/                   # Relationship outputs
│   ├── _incident_relationships.json     # All pairwise relationships
│   ├── _problem_groups.json             # Problem groupings (PRB records)
│   ├── _related_index.json              # Per-incident related list
│   └── visualizations/                  # Relationship statistics plots
│
├── ground_truth/                        # Benchmark ground truth
│   ├── _ground_truth.json               # Unified benchmark index
│   ├── _kb_retrieval_gt.json            # KB retrieval ground truth
│   └── _relationship_gt.json            # Relationship ground truth
│
└── validation/                          # QA outputs
    ├── _validation_report.json          # Quality check results
    └── visualizations/                  # Validation plots
```

---

## 8. Validation & Quality Assurance

### KB Article Validation

| Check | What It Validates |
|-------|------------------|
| **Referential integrity** | Every KB ID in incidents has a corresponding article document |
| **Resolution consistency** | KB resolution aligns with close_notes of referencing incidents |
| **Symptom coverage** | KB symptoms match error_messages/descriptions of referencing incidents |
| **Decoy distinctness** | Decoy resolution does NOT solve the real article's incidents |
| **Decoy similarity** | Decoy has ≥30% keyword overlap with real article (hard enough to be useful) |
| **No-match coverage** | 10-15% of incidents correctly have no matching KB |
| **Category coverage** | Every category has at least some KB articles |
| **Schema completeness** | All required fields present in every article |

### Relationship Validation

| Check | What It Validates |
|-------|------------------|
| **Symmetry** | If A is related to B, B is related to A |
| **Transitivity** | If A and B share root cause, and B and C share root cause, A/C are in the same problem group |
| **Decoy validity** | `similar_but_different` pairs have genuinely different root causes |
| **Problem group coherence** | All incidents in a group share the same root cause description |
| **Coverage** | 70-80% of incidents have at least 1 related incident |
| **No-match coverage** | 20-30% correctly have no related incidents |

---

## 9. Benchmark Task Definitions

These are the benchmark tasks that the generated data enables:

### Task 1: KB Article Retrieval

> **Given**: An incident record (short_description, description, error_messages, category)
> **Task**: Retrieve the correct KB article(s) from the full corpus (real + decoy)
> **Metrics**: MRR@5, MAP@10, NDCG@10, Precision@3, Recall@5
> **Difficulty levels**:
> - Easy: Incident with 1 matching KB, 2 decoys in same category
> - Medium: Incident with 1 matching KB, 5+ articles in same category
> - Hard: Incident with NO matching KB (must abstain / return empty)

### Task 2: Related Incident Lookup

> **Given**: A new incident record
> **Task**: Retrieve past incidents whose resolution could help resolve this one
> **Metrics**: MRR@5, Precision@3, F1@5
> **Difficulty levels**:
> - Easy: Incident with 3+ related incidents with clear overlap
> - Medium: Incident with 1-2 related incidents and 1+ decoy pairs
> - Hard: Incident with no related incidents (must return empty)

### Task 3: Problem Grouping

> **Given**: A set of N incidents
> **Task**: Group them into problem clusters (shared root cause)
> **Metrics**: Adjusted Rand Index (ARI), Normalized Mutual Information (NMI), V-measure
> **Evaluation**: Compare predicted groupings against ground-truth problem groups

---

## 10. Cost & Timeline

### Estimated Costs

| Step | API Calls | Input Tokens | Output Tokens | Cost |
|------|-----------|-------------|--------------|------|
| A1: Rationalize (LLM clustering) | ~40 | ~400K | ~100K | ~$2 |
| A2: Generate real KBs | ~200 | ~600K | ~200K | ~$5 |
| A3: Generate decoys | ~400 | ~1.2M | ~400K | ~$10 |
| B1: Embedding pre-filter + LLM classify | ~3,000 | ~3M | ~300K | ~$12 |
| C1: Ground truth | 0 (deterministic) | — | — | Free |
| C2: Validate | ~100 | ~200K | ~50K | ~$3 |
| **Total** | **~3,740** | **~5.4M** | **~1.05M** | **~$32** |

### Estimated Timeline

| Step | Duration | Notes |
|------|----------|-------|
| A1 | ~8 min | ~40 LLM calls (1 per category×subcategory group) |
| A2 | ~15 min | ~200 LLM calls |
| A3 | ~30 min | ~400 LLM calls |
| B1 | ~40 min | ~3,000 LLM calls (pre-filtered) |
| C1 | ~2 min | Deterministic |
| C2 | ~10 min | Validation + plots |
| **Total** | **~1.5-2 hours** | Can run sequentially on AIDE |

---

## Appendix: Key References

- **MS MARCO** (Nguyen et al., 2016) — Passage retrieval with hard negatives
- **BEIR** (Thakur et al., 2021) — Zero-shot information retrieval benchmark across domains
- **DPR** (Karpukhin et al., 2020) — Dense passage retrieval with hard negative mining
- **ANCE** (Xiong et al., 2020) — Approximate nearest neighbor negative contrastive estimation
- **ITIL v4** — IT Infrastructure Library best practices for problem management and knowledge management
- **ServiceNow KB Best Practices** — Enterprise KB ratios and article structure guidelines

---

*Generated: April 2026*
