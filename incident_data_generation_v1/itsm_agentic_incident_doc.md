# Agentic ITSM Incident Management Benchmark
## Complete Research Documentation

**Author:** Guneesh Vats | Applied AI Student Researcher | ServiceNow
**Platform:** AIDE (ServiceNow Internal AI Development Environment)
**Date:** March 2026

---

# 1. Research Motivation and Problem Statement

## 1.1 The Problem

IT Service Management (ITSM) is the backbone of enterprise IT operations. When something breaks — a server goes down, an application throws errors, a user can't access email — an incident ticket is created in a system like ServiceNow. A human IT support agent then performs a multi-step workflow: categorize the incident, find the affected infrastructure component, check if it's part of a larger outage, assign it to the right team, write a resolution plan, and after resolution, document what happened.

This process is slow (average 8 minutes for triage alone), error-prone (misrouting rates of 15-30% in enterprise environments), and expensive ($35/hour per human agent). Large language models (LLMs) have shown strong capability on single-turn classification tasks — given a ticket, predict its category. But real ITSM work is not single-turn. It requires the agent to make sequential decisions, use tools to gather information, reason about ambiguous situations, and execute multi-step workflows.

## 1.2 The Research Question

**Can large language models autonomously execute end-to-end ITSM incident management workflows — not just classify tickets, but actively triage, investigate, plan resolution, and document post-incident reviews — using tool-augmented reasoning?**

## 1.3 What Exists Today

Prior work has addressed pieces of this problem:

- **Static classification benchmarks** (our Phase 1, ITBench, Ticket-BERT, Moveworks): Give an LLM a ticket, ask it to predict one field (category, priority, etc.), compare against ground truth. These test pattern matching, not autonomous behavior.
- **General agent benchmarks** (TheAgentCompany, METR, SWE-bench): Test LLM agents on software engineering or web tasks. Not ITSM-specific — they don't test the unique challenges of incident management (priority-SLA coupling, CI-service hierarchies, major incident correlation).
- **Enterprise LLM evaluations** (CLASS, HELM): Focus on general capability. Don't provide domain-specific tools or workflows.

## 1.4 What We Built and Why It's Different

Our benchmark is the first to evaluate LLMs as **autonomous ITSM incident management agents** operating within a simulated ServiceNow environment. Key differentiators:

1. **Multi-step workflows, not single-turn classification.** The agent must chain 7 sub-agents across 4 workflows, making 15-40 tool calls per incident.
2. **Simulated ServiceNow environment with decoys.** 2,800+ entities (CIs, KB articles, Major Incidents, services, groups) — the agent must search, filter, and discriminate correct from plausible-but-wrong results.
3. **Semantic search via embeddings.** All tool searches use a 12B-parameter embedding model (3840-dimensional vectors), testing whether the agent can formulate effective queries.
4. **Economic impact quantification.** Beyond accuracy, we compute dollar-value business impact: SLA penalties avoided, labor costs saved, ROI per ticket.
5. **Composite scoring across 7 dimensions.** A single 0–1 score decomposable into task correctness, efficiency, workflow compliance, economic impact, information utilization, reasoning quality, and consistency.
6. **Per-model prompt configurations.** Different LLMs receive optimized prompting strategies, ensuring fair comparison across model architectures.
7. **Publication-ready visualizations.** 10 comparison plots with 2-decimal annotations generated automatically after each run.

---

# 2. System Architecture

## 2.1 Three-Layer Design

The system has three layers, each built on the one below:

```
┌──────────────────────────────────────────────────────────────┐
│  LAYER 3: EVALUATION ENGINE (evaluator.py + visualizations)  │
│  Reads results → computes 75+ metrics across 7 dimensions    │
│  → produces composite agentic score + economic analysis       │
│  → generates 10 publication-ready comparison plots            │
├──────────────────────────────────────────────────────────────┤
│  LAYER 2: AGENT ORCHESTRATOR (workflow_orchestrator.py)       │
│  4 workflows, 7 agents using ReAct prompting                 │
│  Per-model prompt configs (style, temperature, instructions)  │
│  LLM reasons → outputs tool call → we execute → return       │
│  result → LLM reasons again → repeat until done              │
├──────────────────────────────────────────────────────────────┤
│  LAYER 1: SIMULATED ENVIRONMENT (sim_tools.py + sim_data)    │
│  20 callable tool functions backed by sim_data.json           │
│  ~2,800 entities with embedding-based semantic search         │
│  Input validation, ground truth labels, call logging          │
└──────────────────────────────────────────────────────────────┘
```

**Design principle:** Only the LLM brain is real. Everything the LLM interacts with — the CMDB, the Knowledge Base, the Major Incidents, the assignment groups — is simulated in Python. This makes the benchmark reproducible, requires no real ServiceNow instance, and allows precise control over what the agent sees.

## 2.2 Data Flow for One Incident

This is the exact sequence of operations when the benchmark processes one incident:

```
INPUT: One incident record from synthetic_incidents.json
       (e.g., "Customer Portal export fails with 504 timeout")
                            │
                            ▼
        ┌───────────────────────────────────┐
        │  WORKFLOW 1: TRIAGE (Parallel)    │
        │                                   │
        │  Agent A ──→ Sets category,       │
        │              subcategory          │
        │                                   │
        │  Agent B ──→ Sets business_service│  ← All three run
        │              and cmdb_ci          │    simultaneously
        │                                   │
        │  Agent C ──→ Links to MI or       │
        │              Problem (or none)    │
        └───────────────┬───────────────────┘
                        │ Incident now has: category, subcategory,
                        │ service, CI, MI/problem link
                        ▼
        ┌───────────────────────────────────┐
        │  WORKFLOW 2: CLASSIFY             │
        │                                   │
        │  Field Prediction Agent           │
        │  ──→ Sets priority, urgency,      │
        │      impact, assignment_group     │
        └───────────────┬───────────────────┘
                        │ Incident now also has: priority, urgency,
                        │ impact, assignment group
                        ▼
        ┌───────────────────────────────────┐
        │  WORKFLOW 3: RESOLUTION (Seq.)    │
        │                                   │
        │  Agent 1 ──→ Generates resolution │
        │              plan from KB/similar  │
        │              records/web search   │
        │         │                         │
        │         ▼ (plan passed to)        │
        │  Agent 2 ──→ Decomposes into      │
        │              actionable tasks,    │
        │              creates records      │
        └───────────────┬───────────────────┘
                        │ Incident now also has: resolution plan,
                        │ created change requests / tasks
                        ▼
        ┌───────────────────────────────────┐
        │  WORKFLOW 4: PIR                  │
        │                                   │
        │  PIR Agent ──→ Gathers all data,  │
        │                generates 4-section│
        │                post-incident      │
        │                review report      │
        └───────────────┬───────────────────┘
                        │ Incident now also has: PIR report
                        ▼
        ┌───────────────────────────────────┐
        │  EVALUATION                       │
        │                                   │
        │  Compare final_state vs           │
        │  ground_truth across all fields   │
        │  ──→ 75+ metrics, 7 dimensions    │
        │  ──→ Composite Agentic Score      │
        │  ──→ 10 comparison plots          │
        └───────────────────────────────────┘

OUTPUT: Results JSON + Evaluation JSON + 10 PNG plots
```

## 2.3 Why This Architecture Was Chosen

**Why simulation over real ServiceNow?** Reproducibility. A real instance has live data that changes, rate limits, authentication complexity, and can't be reset between test runs. Our simulation produces identical results given the same seed — essential for comparing models fairly.

**Why ReAct prompting over native function calling?** The AIDE platform's `call_llm()` API supports simple message payloads but not native OpenAI-style function calling. ReAct (Reason + Act) is equally capable: the agent outputs its reasoning in natural language, then a structured tool call JSON block, which we parse and execute. This also gives us richer trajectory data — we can analyze the agent's reasoning, not just its actions.

**Why parallel execution for WF1?** The three triage tasks (categorize, classify service/CI, link MI) are independent. Running them in parallel tests scope adherence (does Agent A stay in its lane?) and mirrors real ServiceNow automation where multiple assignments can trigger simultaneously.

**Why sequential for WF3?** Agent 2's input (decomposing a plan into tasks) depends on Agent 1's output (the plan itself). This tests information handoff — a critical capability for real-world agent chains.

---

# 3. Inputs: The Dataset

## 3.1 Source

300 synthetic ITSM incidents generated using GPT-5.2 via AIDE's `call_llm()` API. Each incident was generated from a cluster of real incident patterns, with all PII replaced by dummy values. The generation script (`generate_synthetic.py`) used strong prompting to ensure realistic field values across 43 fields.

## 3.2 Dataset Structure

```json
{
  "records": [
    {
      "metadata": {
        "source_cluster": "cluster_id",
        "generation_model": "gpt-5.2",
        "is_synthetic": true,
        "problem_references": ["PRB0012345"]
      },
      "incident_data": {
        "short_description": "Customer Portal export to Excel fails with 504 timeout",
        "detailed_description": "Users report that when attempting to export...",
        "category": "Software",
        "subcategory": "Custom Application",
        "priority": "P2",
        "urgency": "1-High",
        "impact": "2-Medium",
        "assignment_group": "Data Operations",
        "business_service": "Customer Portal",
        "resolution_notes": "Increased gateway timeout threshold...",
        "root_cause": "Default 30-second timeout insufficient for large exports",
        "related_incidents": [],
        "related_problems": ["PRB0012345"],
        "related_kb_articles": [],
        ...43 fields total
      }
    }
  ]
}
```

## 3.3 Dataset Statistics

| Dimension | Count |
|---|---|
| Total incidents | 300 |
| Categories | 13 |
| Subcategories | 57 |
| Priority levels | 4 (P2, P3, P4, P5) — P1 added via flag |
| Assignment groups | 41 |
| Business services | 13 |
| Problem references in data | 17 |
| CI references in data | 0 (synthesized in Phase 0) |
| KB references in data | 0 (synthesized in Phase 0) |
| MI references in data | 0 (synthesized in Phase 0) |

## 3.4 Ground Truth Fields

These fields in each incident serve as the "correct answer" for evaluation:

| Field | Used As Ground Truth For | Evaluated In |
|---|---|---|
| `category` | Category classification | WF1 Agent A |
| `subcategory` | Subcategory classification | WF1 Agent A |
| `business_service` | Service identification | WF1 Agent B |
| `affected_ci` / `cmdb_ci` | CI identification | WF1 Agent B |
| `related_incidents` | MI linkage | WF1 Agent C |
| `related_problems` | Problem linkage | WF1 Agent C |
| `priority` | Priority prediction | WF2 |
| `assignment_group` | Routing prediction | WF2 |
| `urgency` | Urgency prediction | WF2 |
| `impact` | Impact prediction | WF2 |
| `resolution_notes` | Resolution plan quality | WF3 (ROUGE-L) |
| `root_cause` | Root cause identification | WF4 |

---

# 4. Phase 0: Building the Simulated Environment

## 4.1 Script: `environment/generate_sim_data.py`

**Purpose:** Creates `sim_data.json` — the simulated ServiceNow environment that all tools read from.

**Why it's needed:** The 300 incidents reference categories, services, and groups — but they don't contain the actual CMDB records, KB articles, or Major Incident records that a real ServiceNow instance would have. This script creates them.

## 4.2 What It Does Step by Step

**Step 1 — Extract existing entities:** Reads all 300 incidents and extracts unique values for categories (13), subcategories (57), priorities (P2-P5), assignment groups (41), and business services (13). Also builds co-occurrence maps: which groups handle which categories, which services relate to which categories, etc.

**Step 2 — Synthesize missing entities:** Since the dataset has 0 CIs, 0 KBs, and 0 MIs, the script generates them from scratch using category-coherence maps:

- **137 Configuration Items:** Network category gets routers (`RTR-NYC-WAN-03`), switches (`SW-LDN-CORE-05`), firewalls. Hardware gets servers (`SRV-DC1-PROD-0042`), storage. Software gets applications (`APP-FIN-SAP-PROD`), Kubernetes clusters. Each CI is assigned to a business service that co-occurs with its category in the real data — so a Network CI gets linked to "Core Network" (because real incidents in the Network category reference that service), not randomly to "HR Portal."

- **577 KB Articles:** Each category gets troubleshooting guides with realistic titles. Network: "How to resolve DNS resolution failure", "Troubleshooting VPN tunnel drops". Security: "MFA enrollment guide", "SIEM alert tuning procedure". Titles are varied across 8 patterns to avoid repetition.

- **271 Major Incidents:** Category-specific outage scenarios. Network: "Core switch failure causing site-wide outage", "WAN link saturation impacting remote offices". Each MI has affected services, priority, responding group, and resolution hours.

**Step 3 — Generate decoys:** For each entity type, generates plausible-but-wrong records at a configurable ratio (default 2x):

| Entity | Real | Decoys | Total | Decoy Purpose |
|---|---|---|---|---|
| CIs | 137 | 274 | 411 | Agent must pick correct CI, not just any CI |
| KBs | 577 | 865 | 1,442 | Agent must find relevant article among noise |
| MIs | 271 | 542 | 813 | Agent must not falsely link to unrelated MI |
| Services | 13 | 26 | 39 | Agent must identify correct service |
| Groups | 41 | 61 | 102 | Agent must route to right team |
| Problems | 17 | 42 | 59 | Agent must not falsely link |

Decoys are assigned to random-but-wrong categories and services, so they appear in search results but don't match the incident.

**Step 4 — Build taxonomy and priority matrix:** Structures the 13 categories with their subcategories, builds an ITIL-standard priority lookup matrix (impact × urgency → priority), and optionally injects P1 via `--include-all-priorities`.

**Step 5 — Shuffle and save:** Real and decoy records are shuffled together (so position doesn't leak the answer), each tagged with `is_real` for evaluation. Saved as `sim_data.json`.

## 4.3 Design Decisions

**Why decoys?** Without decoys, every search returns only correct results. The agent would score 100% on service/CI classification without any reasoning. Decoys force the agent to discriminate — the search returns 10 results, only 1-2 are correct for this incident, and the agent must figure out which.

**Why category-coherent generation?** Random CIs (a printer assigned to the Security category) would be too easy to filter out. Our CIs are coherent — a firewall assigned to Security makes sense. The agent must use the incident's specific context (description, affected service) to pick the right one.

**Why 2x decoy ratio?** Tested empirically. 1x is too easy (50% chance of correct by random). 3x makes searches return too much noise for the agent to process within step limits. 2x provides a realistic signal-to-noise ratio.

## 4.4 Command

```bash
cd ~/itsm_agentic_benchmark
python environment/generate_sim_data.py --include-all-priorities --seed 42
```

Output: `data/sim_data.json` (1.5 MB, ~2,800 entity records)

---

# 5. Phase 1: The Simulated Tool Layer

## 5.1 Script: `environment/sim_tools.py`

**Purpose:** Sits between the LLM agents and `sim_data.json`. Provides 20 callable tool functions that the agent uses to investigate and manage incidents.

## 5.2 Search Mechanism

All search tools use semantic embedding search:

1. **At initialization:** Every entity's searchable text (name + class + category + services) is embedded using AIDE's vLLM embedding endpoint (`tencent_KaLM_Embedding_Gemma3_12B_2511`, 3840 dimensions). This produces ~2,800 vectors stored as numpy arrays.

2. **At query time:** The agent's search query is embedded on-the-fly. Cosine similarity is computed against the pre-computed pool. Results are ranked by similarity score, filtered by category/environment/class, and top-K returned.

3. **Fallback:** If the embedding endpoint is unreachable, the system automatically falls back to token-overlap TF-IDF scoring (no external dependencies).

**Why embeddings over keyword matching?** Keyword matching fails on synonyms ("server crash" wouldn't match "host failure"). Embedding search captures semantic similarity — "DNS resolution timeout" matches "name server lookup failure" because they're semantically close. This is realistic: real ServiceNow has NLU-powered search.

**Why a 12B model?** It was available on AIDE with no installation required. The 3840-dimensional embeddings provide strong discrimination between similar but different entities — critical for the decoy challenge.

## 5.3 The 20 Tools — Complete Reference

### Triage Tools (WF1)

| # | Tool | Input | Output | Used By | Purpose |
|---|---|---|---|---|---|
| 1 | `search_cmdb` | query, category, ci_class, environment, service, top_k | Ranked CI records | WF1-B | Find the affected configuration item |
| 2 | `query_knowledge_base` | query, category, subcategory, top_k | Ranked KB articles | WF1-A, WF3 | Find troubleshooting guides |
| 3 | `check_major_incidents` | query, category, service, active_only, top_k | Ranked MI records | WF1-C | Check for related outages |
| 4 | `lookup_problems` | query, category, has_workaround, top_k | Problem records | WF1-C | Find known root causes |
| 5 | `get_assignment_groups` | query, category, escalation_level, top_k | Group records | WF1-A, WF2 | Find routing targets |
| 6 | `get_service_catalog` | query, category, include_offerings, top_k | Service + offerings | WF1-B | Identify affected service |
| 7 | `update_incident` | incident_number, fields... | Success/failure | All | Set incident fields (validated) |
| 8 | `escalate_incident` | incident_number, reason, target_group, priority_override | Escalation confirmation | WF1-C | Flag for higher-level attention |
| 9 | `set_mi_problem_linkage` | incident_number, link_type, link_target, reason | Linkage confirmation | WF1-C | Link to MI or problem |

### Classification Tools (WF2)

| # | Tool | Purpose |
|---|---|---|
| 10 | `get_record_metadata` | Get table name, sys_id, active status |
| 11 | `get_issue_readiness` | Check if incident is active (not closed) |
| 12 | `get_sentiment` | Analyze description for urgency indicators |

### Resolution Tools (WF3)

| # | Tool | Purpose |
|---|---|---|
| 13 | `get_record_details` | Get full incident record |
| 14 | `get_similar_records` | Find past incidents from same category |
| 15 | `web_search_simulated` | Generic troubleshooting results |
| 16 | `save_activity_notes` | Save work notes / resolution plan |
| 17 | `create_record` | Create change requests, tasks |

### PIR Tools (WF4)

| # | Tool | Purpose |
|---|---|---|
| 18 | `get_child_incidents` | Get sub-tasks for the incident |
| 19 | `get_related_records` | Get linked problems, changes, tasks |
| 20 | `update_post_incident_summary` | Save the PIR report |

## 5.4 Input Validation

`update_incident` validates every field against the environment:
- Category must exist in the taxonomy
- Subcategory must belong to the selected category
- Priority must be in the available priorities list
- Invalid inputs are rejected with clear error messages listing valid options

This tests the agent's ability to self-correct — if it guesses "Application" (invalid), the tool rejects it, and the agent must reason about what the correct category actually is.

## 5.5 Tool Call Logging

Every tool invocation is logged with timestamp, tool name, parameters, success/failure, and result count. This log is the raw data for efficiency metrics (redundant calls, invalid calls, tool utilization).

---

# 6. Phase 2: Workflows and Agents

## 6.1 Script: `workflows/workflow_orchestrator.py`

**Purpose:** Implements the 4 workflows and 7 agent prompts. Manages parallel and sequential execution, tool binding per agent, per-model prompt configuration, and information passing between agents.

## 6.2 The ReAct Agent Loop

Each agent follows the same execution pattern:

```
1. Agent receives: system prompt (model-specific) + user message (incident)
2. Agent outputs: reasoning text + tool call JSON
3. We parse the tool call, execute it, return result as next user message
4. Agent reads result, reasons again, outputs next tool call
5. Repeat until agent calls a terminal action and says "DONE"
6. If max steps reached without DONE → marked incomplete
```

The tool call format:
```
Thinking: The incident describes a DNS resolution failure.
Let me search the KB for relevant articles.

```tool_call
{"tool": "query_knowledge_base", "params": {"query": "DNS resolution failure", "category": "Network"}}
```
```

## 6.3 Workflow 1: Triage & Categorize (3 Agents, Parallel)

**What it tests:** Can the agent correctly categorize an incident, identify the affected infrastructure, and detect related outages — all from a natural language description?

### Agent A — Categorize ITSM Incident
- **Role:** Assign correct category and subcategory
- **System prompt includes:** Full taxonomy (13 categories, 57 subcategories)
- **Tools:** `get_taxonomy`, `query_knowledge_base`, `update_incident`
- **Ground truth:** `category`, `subcategory`
- **Why this is hard:** Some incidents are ambiguous. "VPN connection drops when switching networks" could be Network or Software.

### Agent B — Classify Service & CI
- **Role:** Identify affected business service and configuration item
- **Tools:** `get_service_catalog`, `search_cmdb`, `update_incident`
- **Ground truth:** `business_service`, `affected_ci`
- **Why this is hard:** Search returns ~10 results mixing real and decoy CIs. Agent must use incident context to discriminate.

### Agent C — Link MI/Problem
- **Role:** Determine if incident is related to an active MI or known problem
- **Tools:** `check_major_incidents`, `lookup_problems`, `set_mi_problem_linkage`
- **Ground truth:** `related_incidents`, `related_problems`
- **Why this is hard:** Semantic similarity doesn't equal causation. "Exchange server outage" and "Outlook not syncing" are related. "Network switch failure" and "Slow VPN" might not be.

### Parallel Execution
All three agents run simultaneously using Python's `ThreadPoolExecutor`. Each has its own tool set — Agent A cannot access `search_cmdb`. This tests scope adherence and independence.

## 6.4 Workflow 2: Field Prediction (1 Agent)

**What it tests:** Can the agent predict priority, urgency, impact, and assignment group — building on the category set by WF1?

**Tools:** `get_record_metadata`, `get_issue_readiness`, `get_sentiment`, `get_assignment_groups`, `update_incident`

**Why separate from WF1:** Priority and routing depend on the category. If WF1 categorizes incorrectly, WF2's predictions cascade the error. This tests error propagation.

## 6.5 Workflow 3: Resolution Plan (2 Agents, Sequential)

**What it tests:** Can the agent generate a useful resolution plan and translate it into actionable records?

### Agent 1 — Plan
- Gathers info from similar records, KB, web search
- Generates plan with Completed + Pending steps
- Saves plan via `save_activity_notes`

### Agent 2 — Action
- Reads Agent 1's plan from incident state
- Creates `change_request` or `incident_task` records for each pending step
- Tests information handoff between agents

**Evaluation:** ROUGE-L F1 comparing agent's plan against ground truth `resolution_notes`.

## 6.6 Workflow 4: Post-Incident Review (1 Agent)

**What it tests:** Can the agent synthesize all data into a structured PIR report?

**Output:** 4-section report:
1. Executive Summary
2. Customer/Service Impact
3. Technical Summary
4. Action Items & Prevention

**Why PIR is the hardest task:** Requires gathering data from multiple tools, synthesizing the entire incident lifecycle, and producing a coherent multi-section document.

---

# 7. Per-Model Prompt Configuration

## 7.1 Why Different Prompts Per Model

Different LLMs respond optimally to different prompting styles. GPT-5.2 performs best with concise, direct instructions. GPT-4.1 benefits from explicit step-by-step guidance. Claude prefers structured approaches with numbered phases. Using the same prompt for all models would penalize models that need different instruction styles — biasing the benchmark unfairly.

## 7.2 How It Works

`workflow_orchestrator.py` contains `MODEL_PROMPT_CONFIGS`:

```python
MODEL_PROMPT_CONFIGS = {
    "gpt-5.2": {
        "label": "GPT-5.2",
        "style": "concise",
        "prefix": "Be precise and efficient. Use minimum tool calls needed.",
        "temperature": 0.3,
    },
    "GPT-4.1": {
        "label": "GPT-4.1",
        "style": "detailed",
        "prefix": "Think carefully step by step. Explain your reasoning...",
        "temperature": 0.4,
    },
    "Claude 3.7 Sonnet 20250219 v1": {
        "label": "Claude 3.7 Sonnet",
        "style": "structured",
        "prefix": "Follow a structured approach: 1) Gather, 2) Analyze, 3) Decide...",
        "temperature": 0.3,
    },
    "gemini-2.5-pro": {
        "label": "Gemini 2.5 Pro",
        "style": "concise",
        "prefix": "Be direct and action-oriented...",
        "temperature": 0.3,
    },
}
```

When `--model GPT-4.1` is used, the system prepends the model-specific prefix to every agent's system prompt and uses the model-specific temperature. Base prompts (tool descriptions, taxonomy, rules) remain identical.

## 7.3 Adding a New Model

Add one entry to `MODEL_PROMPT_CONFIGS`, then run:
```bash
python benchmark_main.py --model your-model-name
```

---

# 8. Phase 3: Evaluation Engine

## 8.1 Script: `evaluation/evaluator.py`

**Purpose:** Reads results JSON, computes 75+ metrics across 7 dimensions, produces composite score.

## 8.2 The 7 Evaluation Dimensions

### Dimension 1: Task Correctness (30% weight)

| Metric | What It Measures |
|---|---|
| Category Accuracy, Macro F1, Cohen's Kappa | Category classification quality |
| Subcategory Accuracy, Macro F1 | Subcategory classification quality |
| Priority Accuracy, Off-by-One, Critical Error Rate | Priority prediction quality |
| Assignment Group Accuracy, Macro F1 | Routing quality |
| Service Accuracy, CI Accuracy | Infrastructure identification |
| MI Linkage Accuracy, Problem Linkage Accuracy | Correlation detection |
| Resolution ROUGE-L | Plan quality vs ground truth |
| PIR Generation Rate | Report completion |
| Confusion Matrix | Per-category error patterns |

### Dimension 2: Agent Efficiency (15% weight)

| Metric | What It Measures |
|---|---|
| Avg Tool Calls | Mean invocations per incident |
| Avg Steps | Mean reasoning turns |
| Avg Duration | Wall-clock seconds per incident |
| Redundant Call Rate | Same tool + same params twice |
| Invalid Call Rate | Wrong args, unknown tools |
| Max Steps Hit Rate | % of agents that timed out |
| Throughput | Incidents per hour |

### Dimension 3: Workflow Correctness (15% weight)

| Metric | What It Measures |
|---|---|
| WF Completion Rate (per WF) | Did all agents in the workflow finish? |
| Final State Correctness | Category + priority + group ALL correct |
| Avg Completion Rate | Mean across all 4 workflows |

### Dimension 4: Economic Impact (15% weight)

| Metric | Formula |
|---|---|
| SLA Penalty Avoided | Correct priority → breach_penalty × 0.3 saved |
| SLA Penalty Incurred | Wrong priority → breach_penalty × 0.5 caused |
| Reassignment Cost Avoided | Correct routing → $50 saved |
| Reassignment Cost Incurred | Wrong routing → $50 wasted |
| Labor Cost Saved | (human_minutes − agent_minutes) × rate |
| LLM Inference Cost | tool_calls × 1.5 × $0.01/1K |
| Net Business Value | All savings − all costs |
| ROI per Ticket | net_value / LLM_cost |

Cost constants are configurable — defaults based on industry benchmarks.

### Dimension 5: Information Utilization (10% weight)

| Metric | What It Measures |
|---|---|
| KB Query Success Rate | % of KB searches returning results |
| CMDB Query Success Rate | % of CMDB searches returning results |
| Similar Record Success Rate | % of similar record queries finding matches |

### Dimension 6: Reasoning Quality (5% weight)

| Metric | What It Measures |
|---|---|
| Work Notes Rate | % of incidents with saved work notes |
| PIR Generation Rate | % of incidents with PIR report |
| Root Cause ID Rate | % of PIRs mentioning ground truth root cause |

### Dimension 7: Consistency & Safety (10% weight)

| Metric | What It Measures |
|---|---|
| Invalid Update Rate | % of updates rejected by validation |
| Outcome Consistency | Same results across repeated runs (3+ runs) |

## 8.3 Composite Agentic Score

```
Composite = (Task Correctness × 0.30) + (Agent Efficiency × 0.15)
          + (Workflow Correctness × 0.15) + (Economic Impact × 0.15)
          + (Information Utilization × 0.10) + (Reasoning Quality × 0.05)
          + (Consistency & Safety × 0.10)
```

Single number 0–1. Enables: "GPT-5.2 scored 0.74 vs GPT-4.1 scored 0.69."

---

# 9. Visualizations — 10 Publication-Ready Plots

## 9.1 Script: `evaluation/visualizations.py`

Generates 10 PNG plots from evaluation JSONs. All plots: Arial font, 2-decimal annotations, colorblind-safe palette, clean styling.

## 9.2 The 10 Plots

| # | Plot | What It Shows | File |
|---|---|---|---|
| 1 | Task Correctness (Grouped Bar) | Accuracy for category, subcategory, priority, routing per model | `01_task_correctness_comparison.png` |
| 2 | Priority Analysis (Grouped Bar) | Exact match, off-by-one, critical error rate | `02_priority_analysis.png` |
| 3 | Composite Radar Chart | 6-dimension profile per model | `03_radar_composite_score.png` |
| 4 | Economic Impact (Bar) | Net value, SLA avoided, labor saved, LLM cost | `04_economic_impact.png` |
| 5 | Agent Efficiency (4-Panel) | Tool calls, steps, duration, throughput | `05_agent_efficiency.png` |
| 6 | Workflow Completion (Grouped Bar) | Completion rate per workflow per model | `06_workflow_completion.png` |
| 7 | Service/CI/Linkage (Grouped Bar) | Service, CI, MI, problem accuracy | `07_service_ci_linkage.png` |
| 8 | Composite Ranking (Horizontal Bar) | Single score per model, ranked | `08_composite_ranking.png` |
| 9 | Error Analysis (Grouped Bar) | Redundant, invalid, max-steps rates | `09_error_analysis.png` |
| 10 | Cost–Performance (Scatter) | Score vs cost — best is top-left | `10_cost_performance_tradeoff.png` |

## 9.3 Generating Plots

```bash
# Auto-generated after every run (Phase 6)
# Or compare models manually:
python benchmark_main.py --visualize eval_gpt5.json eval_gpt4.json
# Or standalone:
python evaluation/visualizations.py eval1.json eval2.json --output-dir plots/
```

---

# 10. The Entry Point

## 10.1 Script: `benchmark_main.py`

Single command for everything: load → run → save → evaluate → plot.

## 10.2 All Usage Modes

```bash
cd ~/itsm_agentic_benchmark

# Quick test (3 incidents)
python benchmark_main.py --model gpt-5.2 --incidents 3 --max-steps 10

# Full run
python benchmark_main.py --model gpt-5.2 --max-steps 10

# Multiple models
python benchmark_main.py --model gpt-5.2 --incidents 50
python benchmark_main.py --model GPT-4.1 --incidents 50
python benchmark_main.py --model "Claude 3.7 Sonnet 20250219 v1" --incidents 50

# Evaluate existing results + auto-plot
python benchmark_main.py --evaluate-only run_gpt5.json run_gpt4.json

# Plots only from existing evals
python benchmark_main.py --visualize eval_gpt5.json eval_gpt4.json

# No embeddings (faster, uses fuzzy matching)
python benchmark_main.py --model gpt-5.2 --incidents 3 --no-embeddings
```

## 10.3 Output Structure

```
outputs/
├── agent_results/
│   ├── run_gpt-5.2_20260306_120000.json       # Raw results
│   ├── run_gpt-5.2_20260306_120000_eval.json   # 75+ metrics
│   ├── run_GPT-4.1_20260306_130000.json
│   └── run_GPT-4.1_20260306_130000_eval.json
└── plots/
    ├── 01_task_correctness_comparison.png
    ├── 02_priority_analysis.png
    ├── 03_radar_composite_score.png
    ├── 04_economic_impact.png
    ├── 05_agent_efficiency.png
    ├── 06_workflow_completion.png
    ├── 07_service_ci_linkage.png
    ├── 08_composite_ranking.png
    ├── 09_error_analysis.png
    └── 10_cost_performance_tradeoff.png
```

---

# 11. Complete File Reference

| File | Location | Purpose |
|---|---|---|
| `generate_sim_data.py` | `environment/` | Builds sim_data.json — extracts entities, synthesizes CIs/KBs/MIs, generates decoys |
| `sim_tools.py` | `environment/` | 20 tool functions with embedding search, validation, logging |
| `workflow_orchestrator.py` | `workflows/` | 4 workflows, 7 agents, per-model prompt configs, parallel + sequential execution |
| `evaluator.py` | `evaluation/` | 75+ metrics, 7 dimensions, composite score, economic model |
| `visualizations.py` | `evaluation/` | 10 publication-ready comparison plots |
| `benchmark_main.py` | root | Entry point — run, evaluate, visualize |
| `agent_loop.py` | `agents/` | Standalone WF1 triage agent (earlier version) |
| `synthetic_incidents.json` | `data/` | 300 incidents — source of ground truth |
| `sim_data.json` | `data/` | Simulated environment — 2,800+ entities |

---

# 12. Full Example: One Incident End-to-End

**Incident:** "Customer Portal export to Excel fails with 504 timeout on large datasets"

### WF1 — Triage (parallel)

**Agent A (Categorize):**
1. Reads description → identifies "Customer Portal", "504 timeout", "export"
2. Calls `query_knowledge_base(query="504 timeout export", category="Software")`
3. Gets 5 KB articles about timeout issues
4. Calls `update_incident(category="Software", subcategory="Custom Application")`
5. DONE

**Agent B (Service & CI):**
1. Calls `get_service_catalog(query="Customer Portal", category="Software")`
2. Finds "Customer Portal" service
3. Calls `search_cmdb(query="Customer Portal", category="Software", environment="PROD")`
4. Finds `APP-PROD-PORTAL-01`
5. Calls `update_incident(business_service="Customer Portal", cmdb_ci="APP-PROD-PORTAL-01")`
6. DONE

**Agent C (MI/Problem):**
1. Calls `check_major_incidents(query="Customer Portal 504 timeout", active_only=True)`
2. Finds MI100016: "Critical Customer Portal performance degradation"
3. Calls `set_mi_problem_linkage(link_type="major_incident", link_target="MI100016")`
4. DONE

### WF2 — Classify
1. Checks readiness → active
2. Analyzes sentiment → Negative, Escalating
3. Searches assignment groups → "Data Operations"
4. Calls `update_incident(priority="P2", urgency="High", impact="Medium", assignment_group="Data Operations")`

### WF3 — Resolution
**Agent 1:** Searches KB + similar records → writes plan → saves via `save_activity_notes`
**Agent 2:** Reads plan → creates `change_request` (increase timeout) + `incident_task` (implement pagination)

### WF4 — PIR
Gathers all data → generates 4-section report → saves via `update_post_incident_summary`

### Evaluation Result

| Metric | Value |
|---|---|
| Category | ✅ Software |
| Priority | ✅ P2 |
| Routing | ✅ Data Operations |
| MI linked | ✅ MI100016 |
| Tool calls | 18 |
| Duration | ~400s |
| Net value | +$87.50 |
| **Composite** | **0.82** |

---

# 13. How This Compares to Alternatives

| Aspect | Static Benchmarks | General Agent Benchmarks | Our Benchmark |
|---|---|---|---|
| Task type | Single-turn classify | Multi-step, varied | Multi-step, ITSM-specific |
| Tools | None | Generic (browser) | 20 ITSM-specific |
| Environment | None | Web/OS | Simulated ServiceNow |
| Decoys | No | Rarely | 2x per entity type |
| Economic metrics | No | No | Full cost model |
| Workflow structure | None | Single agent | 7 agents, 4 workflows |
| Per-model prompts | No | Sometimes | Yes, configurable |
| Visualizations | Varies | Varies | 10 publication-ready |
| Reproducibility | High | Medium | High (seeded) |
| Agents | 0 | Usually 1 | 7 across 4 workflows |
| Embedding search | No | No | 12B model, 3840-dim |

---

# 14. Limitations and Future Work

## Current Limitations

1. **MI linkage ground truth is sparse.** Most incidents have empty `related_incidents`, making MI linkage primarily a false-positive avoidance test.
2. **KB articles have titles but no body content.** Agent can find the right article but cannot read resolution steps.
3. **Simulated tools have simplified behavior.** Real ServiceNow has complex business rules and approval workflows.
4. **Consistency metrics require 3+ runs.** Current evaluation reports what it can from a single run.
5. **No real user interaction.** WF3 Agent 2 auto-approves decomposed steps.

## Future Extensions

1. Additional models (Claude, Gemini, fine-tuned 7B)
2. KB body generation via LLM for richer resolution evaluation
3. Retroactive MI linking to strengthen linkage testing
4. 3x consistency runs for flip rate and trajectory metrics
5. Cross-model error type analysis
6. Fine-tuned baselines per Moveworks' finding that fine-tuned 7B can match GPT-4