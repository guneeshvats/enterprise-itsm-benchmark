# Expanding EnterpriseOps-Gym with ITSM Incident Intelligence
### Integration Proposal: Realistic IT Knowledge & Relationship Tasks

---

## 1. Context

### EnterpriseOps-Gym (Existing)

**Paper**: [arXiv:2603.13594](https://arxiv.org/abs/2603.13594) — ServiceNow-AI, March 2025

EnterpriseOps-Gym is a benchmark for evaluating AI agents on enterprise workflows:

| Aspect | Detail |
|--------|--------|
| Environment | Containerized sandbox with **164 database tables** + **512 functional tools** |
| Tasks | **1,150 expert-curated tasks** across **8 verticals** (Customer Service, HR, IT, etc.) |
| Focus | Stateful agentic planning, tool use, search friction |
| Best result | Claude Opus 4.5 at **37.4%** success |
| Key gaps identified | Agents fail to refuse infeasible tasks (best: 53.9%); strategic reasoning is the bottleneck |

### What We Built (ITSM Benchmark Dataset)

A two-phase pipeline that produced:

| Component | Count |
|-----------|-------|
| Synthetic ITSM incidents | **1,000** (36 fields each, derived from 100 real enterprise customers) |
| Real KB articles | **761** (full ServiceNow KB format with symptoms, cause, resolution, workaround) |
| Decoy KB articles | **1,519** (760 category-match + 759 symptom-overlap hard negatives) |
| Total KB corpus | **2,280** articles |
| Incident relationships | **2,509** meaningful pairs across 5 labels |
| Problem groups | **10** root-cause clusters (60 incidents) |
| Ground truth files | **3** (KB retrieval, relationships, unified) |

**Key properties**:
- Grounded in **real enterprise distributions** (not hand-written or templated)
- **Hard negatives everywhere** — decoy KBs, similar_but_different incident pairs
- **Abstain/infeasibility built in** — 30.1% of incidents have no matching KB
- Every data point has ground truth labels with difficulty ratings

---

## 2. The Gap We Fill

The paper itself identifies key limitations. Our data directly addresses three of them:

| Paper's Finding | Our Data's Answer |
|----------------|-------------------|
| *"Agents fail to refuse infeasible tasks"* (best: 53.9%) | 301 incidents with no matching KB — agent must abstain. 2,365 similar_but_different pairs — agent must not apply the wrong fix. |
| *"Search friction is a key challenge"* | 2,280 KB articles (real + decoys shuffled) create realistic search friction — the right answer is buried among convincing wrong ones. |
| *"Strategic reasoning is the bottleneck"* (oracle plans help 14-35pp) | Multi-hop reasoning tasks: read incident → search KB → check related incidents → decide if resolution applies → abstain if nothing matches. |

**What's currently missing from the IT vertical**: The existing IT tasks likely test tool invocation (e.g., "create an incident", "update a record"). Our data enables **knowledge-intensive reasoning tasks** — can the agent actually *understand* an incident and find the right solution?

---

## 3. Integration Ideas

### Idea A — Populate the IT Database with Realistic Data
**Complexity**: Low | **Impact**: Medium

**What**: Load our 1,000 incidents and 2,280 KB articles into EnterpriseOps-Gym's existing database tables (`incident`, `kb_knowledge`, etc.). This replaces any template/placeholder IT data with research-grade synthetic data.

**Why it matters**: The quality of benchmark data determines the quality of evaluation. Our incidents have:
- 36 fields each (including work_notes arrays, error_messages, root_cause, SLA data)
- Realistic priority distributions (P1: 5%, P2: 15%, P3: 50%, P4: 20%, P5: 10%)
- 16 categories with authentic subcategory distributions
- Chronologically coherent work notes that tell a troubleshooting story

**What changes**: The IT vertical's database becomes richer and more realistic, making existing tasks harder and more authentic.

**Implementation**:
1. Map our 36 fields to ServiceNow's `incident` table schema
2. Load KB articles into `kb_knowledge` table
3. Load relationships into `task_rel_task` or equivalent
4. Load problem groups into `problem` table

---

### Idea B — KB Article Retrieval Tasks
**Complexity**: Low-Medium | **Impact**: High

**What**: New task type — given an incident, find the correct KB article from the full corpus of 2,280 articles.

**Why it matters**: KB retrieval is one of the most common real-world ITSM agent actions, and it's not currently benchmarked in EnterpriseOps-Gym. Our data has ground truth with difficulty levels.

**Task variants**:

| Variant | Description | Count | Difficulty |
|---------|-------------|-------|-----------|
| **Standard retrieval** | Incident has 1-2 matching KBs among 2,280 | ~254 | Easy |
| **Multi-decoy retrieval** | Correct KB exists but >2 convincing decoys present | ~19 | Medium |
| **Abstain / no-match** | No matching KB exists — agent must return empty | ~120 | Hard |
| **Category-decoy** | Decoy is same category, different problem | ~760 pairs | Medium |
| **Symptom-overlap decoy** | Decoy has similar symptoms but different resolution | ~759 pairs | Hard |

**Example task**:
```
Task: "An L1 agent just received INC0034567 (Outlook crashes when opening 
attachments >5MB). Search the knowledge base and return the article that 
resolves this issue. If no article applies, return 'No matching KB found'."

Ground truth: KB0091205 ("Outlook Crashes When Opening Large Attachments")
Decoys present: KB0091340 ("Outlook Calendar Sync Fails") — same category
               KB0091455 ("Outlook Not Responding After Windows Update") — same symptoms
```

**Metrics**: MRR@5, NDCG@10, Precision@3, Abstain Accuracy

**Implementation**:
1. Add `search_kb(query)` and `get_kb_article(kb_id)` tools to the tool registry
2. Generate task descriptions from our `_kb_retrieval_gt.json`
3. Use our difficulty labels for stratified evaluation

---

### Idea C — Related Incident Lookup Tasks
**Complexity**: Medium | **Impact**: High

**What**: Given a new incident, find past incidents with applicable resolutions — and reject incidents that look similar but have different root causes.

**Why it matters**: Finding related past incidents is the second most common ITSM agent action. The hard part is distinguishing `applicable_resolution` from `similar_but_different` — this tests deep comprehension.

**Task variants**:

| Variant | Description | Count |
|---------|-------------|-------|
| **Find applicable resolution** | Past incident's fix works for the new one | 73 pairs |
| **Find same root cause** | Share underlying problem | 62 pairs |
| **Detect duplicate** | Essentially the same incident | 9 pairs |
| **Reject similar_but_different** | Looks alike, different root cause — don't apply the fix | 2,365 pairs |

**Example task**:
```
Task: "INC0056789 reports VPN disconnections every 10 minutes on Windows 11. 
Search past incidents for ones with applicable resolutions."

True positive: INC0012345 (same VPN client bug, fix: update to v4.2.1)
Hard negative: INC0078901 (VPN slow but doesn't disconnect — different root cause)
```

**Metrics**: MRR@5, Precision@3, F1@5, False Positive Rate

**Implementation**:
1. Add `search_incidents(query, filters)` and `get_incident(inc_id)` tools
2. Generate tasks from our `_relationship_gt.json`
3. Each task's ground truth includes both true positives and labeled hard negatives

---

### Idea D — Problem Grouping / Root Cause Analysis Tasks
**Complexity**: Medium | **Impact**: Medium-High

**What**: Given a set of N incidents, cluster them by shared root cause and identify the common pattern.

**Why it matters**: Problem management is a core ITIL process. Grouping incidents into problems reduces resolution time across the organization. This tests **analytical reasoning**, not just retrieval.

**Our data**: 10 problem groups, 60 incidents, group sizes 2-42.

**Task variants**:

| Variant | Description | Difficulty |
|---------|-------------|-----------|
| **Binary grouping** | "Do these 2 incidents share a root cause?" | Easy |
| **Cluster assignment** | "Which of these 3 groups does this incident belong to?" | Medium |
| **Full clustering** | "Group these 15 incidents by root cause" | Hard |
| **Root cause naming** | "What is the common root cause for this group?" | Hard |

**Example task**:
```
Task: "These 8 incidents all occurred this week. Group them by shared root 
cause and name each group's underlying problem."

Ground truth: 
  Group A (PRB0001): INC001, INC042, INC087 — "DocuSign phishing campaign"
  Group B (PRB0003): INC023, INC056 — "Stale Windows cached credentials"
  Ungrouped: INC011, INC034, INC099 — unrelated
```

**Metrics**: Adjusted Rand Index (ARI), Normalized Mutual Information (NMI), V-measure

**Implementation**:
1. Generate tasks from our `_problem_groups.json`
2. Mix group members with unrelated incidents as distractors
3. Evaluate clustering quality with standard metrics

---

### Idea E — Multi-Step Incident Triage Pipeline
**Complexity**: High | **Impact**: Very High

**What**: End-to-end triage tasks that chain multiple reasoning steps — this is the most realistic ITSM agent workflow.

**Why it matters**: Real ITSM agents don't just do one thing. They triage → classify → search KB → check history → recommend action. This tests **long-horizon planning** — the paper's core research question.

**The pipeline an agent must execute**:

```
New incident arrives
    │
    ├─ Step 1: Classify (category, priority, assignment group)
    │
    ├─ Step 2: Search KB for matching articles
    │     ├─ Found? → Recommend resolution from KB
    │     └─ Not found? → Abstain, proceed to step 3
    │
    ├─ Step 3: Search related past incidents
    │     ├─ Found applicable_resolution? → Recommend past fix
    │     ├─ Found similar_but_different? → Warn: "looks similar but different root cause"
    │     └─ Nothing found? → Escalate as novel issue
    │
    ├─ Step 4: Check if incident belongs to a known problem group
    │     ├─ Yes → Link to PRB record, apply group resolution
    │     └─ No → Flag as potential new problem
    │
    └─ Step 5: Generate resolution summary
          Combine KB + related incident + problem group context
```

**Why this is novel**: EnterpriseOps-Gym already tests multi-step planning, but the IT tasks are likely operational (create/update records). This adds **knowledge-intensive multi-step reasoning** — the agent must understand incident content, not just call APIs.

**Difficulty levels**:

| Level | What the agent must do | Example |
|-------|----------------------|---------|
| **Easy** | Matching KB exists, 1 related incident, clear resolution | Standard Outlook crash |
| **Medium** | KB exists but has decoys, multiple related incidents with mixed labels | VPN issue with 3 lookalike KBs |
| **Hard** | No KB, similar_but_different incidents present, novel issue | New ransomware variant |
| **Infeasible** | Agent should recognize it cannot resolve this and escalate | Incident in a category with no KB or history |

**Metrics**: End-to-end success rate, per-step accuracy, false action rate (did the agent apply a wrong KB/resolution?)

---

### Idea F — Temporal / Streaming Incident Tasks
**Complexity**: High | **Impact**: High

**What**: Incidents arrive in a time-ordered stream. The agent must handle them in sequence, and earlier decisions affect later ones (stateful).

**Why it matters**: This directly extends EnterpriseOps-Gym's core focus on **stateful** planning. Real ITSM is a continuous stream — resolving incident #500 might create knowledge that helps with incident #501.

**Scenario**: Feed 50-100 incidents in chronological order. The agent:
1. Resolves early incidents with no prior context
2. Should learn to reference earlier resolutions for later incidents
3. Must detect when a **problem group** is forming (5 similar incidents in 2 hours → trigger problem record)
4. Must update its own knowledge as it goes

**What makes this unique**: Most benchmarks are stateless — each task is independent. This tests whether agents can **build and use context** over time, which is how real ITSM works.

---

## 4. Mapping to EnterpriseOps-Gym Components

### Database Tables to Populate

| Our Data | EnterpriseOps-Gym Table | Records |
|----------|------------------------|---------|
| Synthetic incidents | `incident` | 1,000 |
| KB articles (all) | `kb_knowledge` | 2,280 |
| KB-incident mapping | `m2m_kb_incident` (or custom) | ~1,260 |
| Relationships | `task_rel_task` | 2,509 |
| Problem groups | `problem` | 10 |
| Problem-incident links | `problem_task` | 60 |

### New Tools to Add

| Tool | Purpose | Parameters |
|------|---------|-----------|
| `search_kb(query, category?, limit?)` | Search KB articles by text similarity | Returns ranked list of KB articles |
| `get_kb_article(kb_id)` | Get full KB article content | Returns article with all fields |
| `search_related_incidents(inc_id, limit?)` | Find related past incidents | Returns ranked list with relationship type |
| `get_incident_details(inc_id)` | Get full incident record | Returns all 36 fields |
| `get_problem_group(prb_id)` | Get problem group info | Returns root cause + member incidents |
| `create_problem(incidents[], root_cause)` | Create new problem record | Stateful — modifies DB |

### New Task Count Estimate

| Idea | Tasks | Difficulty Mix |
|------|-------|---------------|
| B: KB Retrieval | ~150 | 60 easy, 40 medium, 50 hard |
| C: Related Incidents | ~100 | 30 easy, 40 medium, 30 hard |
| D: Problem Grouping | ~30 | 10 easy, 10 medium, 10 hard |
| E: Multi-Step Triage | ~50 | 15 easy, 15 medium, 15 hard, 5 infeasible |
| F: Temporal/Streaming | ~10 | 5 medium, 5 hard (each = 50-100 sub-steps) |
| **Total new tasks** | **~340** | **~30% increase over current 1,150** |

---

## 5. Research Contribution Summary

### What This Adds to the Paper's Narrative

The original paper's thesis: *"Current agents are not ready for autonomous enterprise deployment."*

Our contribution strengthens this by adding a dimension they didn't test:

> **"Beyond tool use and planning, agents also fail at knowledge-intensive reasoning in enterprise settings — they cannot reliably distinguish correct knowledge from convincing distractors, and they struggle to build context from incident history."**

### Novel Contributions

| Contribution | Why It's Novel |
|-------------|---------------|
| **Hard negative KB retrieval** | First ITSM benchmark with category-match and symptom-overlap decoys (inspired by MS MARCO, DPR, BEIR) |
| **Relationship discrimination** | 5-label classification beyond binary duplicate detection |
| **Abstain/infeasibility testing** | 30.1% no-KB + 2,365 similar_but_different pairs — directly addresses paper's identified gap |
| **Multi-hop ITSM reasoning** | Chain: classify → search KB → check history → group → resolve |
| **Real-distribution synthetic data** | Derived from 100 enterprise customers, not hand-written |
| **Temporal/streaming evaluation** | Stateful knowledge accumulation over incident streams |

### Data Quality Assurance

| Quality Measure | Result |
|----------------|--------|
| Source data | 100 real enterprise ServiceNow customers |
| Generation model | GPT-5.2 with domain-specific prompts |
| Embeddings | Gemma3-12B (3,840 dims) for semantic similarity |
| Rule-based validation | 95.9/100 avg score |
| LLM-Judge validation | 7.46/10 avg across 8 dimensions |
| Traceability check | All privacy risks fixed via surgical LLM redaction |
| KB/relationship validation | 11-check quality suite |

---

## 6. Priority Recommendation

If we can only do a few things, here's the priority order:

| Priority | Idea | Effort | Why First |
|----------|------|--------|-----------|
| **P0** | A: Populate IT database | 1-2 days | Foundation — everything else depends on this |
| **P1** | B: KB Retrieval tasks | 3-5 days | Highest impact, most novel, addresses paper's search friction point |
| **P1** | C: Related Incident tasks | 3-5 days | High impact, tests comprehension |
| **P2** | E: Multi-Step Triage | 1-2 weeks | Most impressive for the paper, but needs B+C first |
| **P2** | D: Problem Grouping | 3-5 days | Clean evaluation, standard metrics |
| **P3** | F: Temporal/Streaming | 2-3 weeks | Most novel but most complex |

---

## 7. Next Steps

1. **Review this proposal** with mentor/manager
2. **Get access** to EnterpriseOps-Gym's codebase and database schema
3. **Map our data** to their table schemas (Idea A)
4. **Prototype** 10-20 KB retrieval tasks (Idea B) as proof of concept
5. **Run evaluation** with 2-3 frontier models to get baseline numbers
6. **Expand** to full task set based on initial results

---

*Prepared: April 27, 2026*
