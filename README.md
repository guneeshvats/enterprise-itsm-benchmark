# Enterprise ITSM Agent Benchmark

<p align="center">
  <strong>1,000 synthetic incidents &nbsp;·&nbsp; 2,280 KB articles &nbsp;·&nbsp; 2,800+ simulated entities &nbsp;·&nbsp; 75+ agentic metrics &nbsp;·&nbsp; 3 evaluation tiers</strong>
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#benchmark-tiers">Benchmark Tiers</a> •
  <a href="#dataset">Dataset</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#repository-structure">Structure</a> •
  <a href="#citation">Citation</a>
</p>

---

## Overview

**Enterprise ITSM Agent Benchmark** is a research-grade evaluation suite for AI systems on IT Service Management (ITSM) work — from single-turn ticket triage to multi-step, tool-augmented incident management.

Most existing ITSM benchmarks test one-shot classification on toy data. Real incident handling is different: agents must search knowledge bases, distinguish plausible decoys, link related incidents, route to the right team, and execute multi-step workflows inside a ServiceNow-like environment.

This project provides:

1. **A privacy-safe synthetic incident corpus** — 1,000 fully synthetic incidents derived from patterns across 100 enterprise customers, with 36 ServiceNow-style fields per record
2. **KB and relationship ground truth** — 761 real + 1,519 decoy KB articles, plus 2,509 labeled incident pairs for retrieval and problem grouping
3. **Three evaluation harnesses** at increasing complexity — static triage, retrieval/grouping, and full agentic workflows

> **Note:** This work was conducted during an Applied AI internship at ServiceNow. It is a personal research project and not an official ServiceNow product.

---

## Benchmark Tiers

The suite evaluates LLMs at three levels of autonomy:

| Tier | Module | Question | Key metrics |
|------|--------|----------|-------------|
| **L1 — Static Triage** | [`itsm_triage_benchmark/`](itsm_triage_benchmark/) | Can the model classify, route, and draft resolution notes in a single turn? | Accuracy, macro F1, Cohen's κ, ROUGE-L, BERTScore |
| **L2 — Retrieval & Grouping** | [`kb_and_relationships/`](kb_and_relationships/) | Can the agent find the right KB article, related incident, or problem cluster among decoys? | MRR@5, NDCG@10, Precision@3, ARI, NMI |
| **L3 — Agentic E2E** | [`itsm_agentic_benchmark/`](itsm_agentic_benchmark/) | Can the model autonomously triage, investigate, plan resolution, and write a PIR? | 75+ metrics across 7 dimensions, composite agentic score |

```mermaid
flowchart TB
    subgraph Data["Data Pipeline"]
        V2["incident_data_generation_v2<br/>1,000 synthetic incidents"]
        KB["kb_and_relationships<br/>2,280 KB articles + relationship labels"]
    end

    subgraph Eval["Evaluation Harnesses"]
        L1["L1: Static Triage<br/>4 tasks · zero-shot"]
        L2["L2: KB & Relationships<br/>retrieval · grouping"]
        L3["L3: Agentic Workflows<br/>4 workflows · 7 agents · 20 tools"]
    end

    V2 --> KB
    V2 --> L1
    KB --> L2
    V2 --> L3
```

---

## Dataset

### Synthetic Incidents (v2 — canonical)

| Statistic | Value |
|-----------|-------|
| Total incidents | **1,000** |
| Fields per incident | **36** |
| Source customers (real patterns) | 100 enterprise accounts |
| Categories | 16 (Software, Network, IAM, Security, Database, …) |
| Priorities | P1–P5 (17 P1, 72 P2, 330 P3, 492 P4, 89 P5) |
| Validation score | Rule avg **96.4/100**, LLM judge **7.38/10** |
| Primary file | `incident_data_generation_v2/synthetic_data/_synthetic_dataset_fixed.json` |

Each incident includes realistic ServiceNow fields: `short_description`, `description`, `category`, `subcategory`, `priority`, `assignment_group`, `root_cause`, `close_notes`, `work_notes`, `related_kb_articles`, and more.

### Knowledge Base Corpus

| Statistic | Value |
|-----------|-------|
| Real KB articles | **761** |
| Decoy KB articles | **1,519** |
| Total corpus | **2,280** |
| Incidents with matching KB | 699 (69.9%) |
| Incidents with no KB (abstain test) | 301 (30.1%) |
| Primary file | `kb_and_relationships/kb_data/_kb_articles_all.json` |

Decoys share category and similar symptoms but have **different resolutions** — forcing comprehension over keyword matching.

### Incident Relationships

| Statistic | Value |
|-----------|-------|
| Labeled pairs | **2,509** |
| Relationship labels | `applicable_resolution`, `same_root_cause`, `duplicate`, `similar_but_different`, `unrelated` |
| Problem groups | **10** (60 incidents) |
| Incidents with related incidents | 550 (55%) |
| Ground truth | `kb_and_relationships/ground_truth/_ground_truth.json` |

### Simulated ServiceNow Environment (Agentic)

| Entity | Real | Decoys | Total |
|--------|------|--------|-------|
| Configuration Items | 137 | 274 | 411 |
| KB articles | 577 | 865 | 1,442 |
| Major Incidents | 271 | 542 | 813 |
| Assignment groups | 41 | 61 | 102 |
| Business services | 13 | 26 | 39 |

The agentic benchmark ships with `itsm_agentic_benchmark/data/sim_data.json` (~2,800 entities) and 20 simulated ServiceNow tools (CMDB search, KB lookup, MI correlation, etc.).

---

## Quick Start

### Requirements

```bash
python >= 3.10
pip install pyyaml pandas numpy scikit-learn matplotlib seaborn requests

# Optional — generation metrics
pip install rouge-score bert-score

# Note: pipeline generation scripts require ServiceNow AIDE platform access.
# Benchmark evaluation can run on released JSON data with a mock or OpenAI-compatible adapter.
```

### L1 — Static Triage Benchmark

```bash
cd itsm_triage_benchmark

# Mock run (no API needed)
python main.py \
  --data ../incident_data_generation_v2/synthetic_data/_synthetic_dataset_fixed.json \
  --config config.yaml \
  --mock

# Full run (requires AIDE or adapted model adapter)
python main.py \
  --data ../incident_data_generation_v2/synthetic_data/_synthetic_dataset_fixed.json \
  --config config.yaml
```

**Four tasks** (weighted composite): categorization (30%), priority assignment (25%), assignment group routing (25%), response generation (20%).

### L3 — Agentic Benchmark

```bash
cd itsm_agentic_benchmark

# Quick smoke test (3 incidents)
python benchmark_main.py --model gpt-5.2 --incidents 3

# Full run (300 incidents)
python benchmark_main.py --model gpt-5.2

# Evaluate saved results + generate comparison plots
python benchmark_main.py --evaluate-only outputs/agent_results/run_*.json
python benchmark_main.py --visualize eval1.json eval2.json
```

**Four workflows, seven agents:** Triage → Classify → Resolution (plan + task decomposition) → Post-Incident Review.

---

## Repository Structure

```
├── README.md                              # This file
├── requirements.txt                       # Shared Python dependencies
│
├── incident_data_generation_v2/           # Canonical data pipeline (13 stages)
│   ├── documentation_updated.md           # Full pipeline documentation
│   ├── synthetic_data/
│   │   ├── _synthetic_dataset_fixed.json  # ★ Released benchmark (1,000 incidents)
│   │   └── _synthetic_dataset_kb.json     # Incidents with KB references
│   └── *.py                               # Pipeline scripts
│
├── incident_data_generation_v1/           # Legacy pipeline (reference)
│   ├── ITSM_BENCHMARK_DATA_PIPELINE.md
│   └── *.py
│
├── kb_and_relationships/                  # KB corpus + relationship labels
│   ├── PLAN.md                            # Generation plan & task definitions
│   ├── kb_data/_kb_articles_all.json      # ★ Full KB corpus (2,280 articles)
│   ├── ground_truth/_ground_truth.json    # ★ Per-incident KB + relationship GT
│   └── *.py
│
├── itsm_triage_benchmark/                 # L1: Static triage harness
│   ├── main.py                            # CLI entry point
│   ├── config.yaml                        # Tasks, models, metrics
│   └── outputs/                           # Sample run results
│
└── itsm_agentic_benchmark/                # L3: Agentic workflow harness
    ├── benchmark_main.py                  # CLI entry point
    ├── documentation.md                   # Full research documentation
    ├── data/
    │   ├── synthetic_incidents.json       # 300-incident agentic subset
    │   └── sim_data.json                  # Simulated ServiceNow environment
    ├── environment/sim_tools.py           # 20 simulated ServiceNow tools
    ├── workflows/workflow_orchestrator.py # 4 workflows, 7 ReAct agents
    └── evaluation/                        # 75+ metrics, visualizations
```

---

## Data Generation Pipeline

The v2 pipeline transforms real incident summarization patterns into fully synthetic records through 13 quality-gated stages:

```
Real patterns (100 customers)
  → Rule-based extraction
  → LLM standardization (GPT-5.2)
  → Embedding & clustering (Gemma3-12B, K=40)
  → Stratified sampling (1,000 seeds)
  → Synthetic generation
  → 3-phase validation + auto-fix
  → Released dataset
```

See [`incident_data_generation_v2/documentation_updated.md`](incident_data_generation_v2/documentation_updated.md) for the full runbook.

> **Privacy:** Raw customer data and intermediate extracts (`raw_data/`, `extracted_data/`, `clustered_data/`) are **not included** in this repository. Only the final synthetic benchmark artifacts are released.

---

## Key Design Choices

- **Decoys everywhere** — KB articles, CIs, major incidents, and related-incident pairs include hard negatives that test precision, not just recall
- **ReAct agents, not native function calling** — the agentic benchmark uses structured reasoning + tool-call JSON, making it model-agnostic
- **Semantic search via embeddings** — simulated tool searches use 3840-dim embeddings (with fuzzy fallback when embeddings are unavailable)
- **Composite scoring** — agentic evaluation decomposes into task correctness, efficiency, workflow compliance, economic impact, information utilization, reasoning quality, and consistency
- **Resume-safe pipelines** — all generation scripts checkpoint progress for long-running jobs

---

## Documentation

| Document | Description |
|----------|-------------|
| [`incident_data_generation_v2/documentation_updated.md`](incident_data_generation_v2/documentation_updated.md) | 13-stage synthetic data pipeline |
| [`kb_and_relationships/PLAN.md`](kb_and_relationships/PLAN.md) | KB + relationship generation plan |
| [`itsm_agentic_benchmark/documentation.md`](itsm_agentic_benchmark/documentation.md) | Agentic benchmark research documentation |
| [`incident_data_generation_v1/ITSM_BENCHMARK_DATA_PIPELINE.md`](incident_data_generation_v1/ITSM_BENCHMARK_DATA_PIPELINE.md) | Legacy v1 pipeline reference |

---

## Citation

If you use this benchmark in your research, please cite:

```bibtex
@misc{vats2026itsmbenchmark,
  title   = {Enterprise ITSM Agent Benchmark: Synthetic Incidents,
             Knowledge Retrieval, and Multi-Step Agentic Evaluation},
  author  = {Guneesh Vats},
  year    = {2026},
  note    = {Applied AI Research, ServiceNow Internship}
}
```

---

## License

Released for research purposes. See [`LICENSE`](LICENSE) for details.

---

## Acknowledgments

This work was conducted as part of an Applied AI internship at **ServiceNow**. The synthetic data pipeline builds on incident summarization patterns from enterprise ITSM operations. The agentic benchmark design draws inspiration from general agent evaluation frameworks and domain-specific ITSM workflow research.
