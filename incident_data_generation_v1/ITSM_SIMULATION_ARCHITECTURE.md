# ITSM Simulation Architecture Document
## Incident Management Benchmark System

**Author:** Guneesh  
**Date:** February 2026  
**Based on:** ServiceNow Zurich ITSM Documentation  
**Purpose:** Benchmark LLM performance on incident triage tasks

---

## 📋 EXECUTIVE SUMMARY

This document outlines the architecture for a **simulated ITSM Incident Management environment** to benchmark LLM performance on incident triage tasks.

**Key Objectives:**
1. Evaluate LLM capability to perform human triage tasks (categorization, prioritization, routing)
2. Measure economic value of LLM-assisted triage vs. baselines
3. Identify strengths and limitations of current LLMs for ITSM workflows
4. Provide actionable insights for ServiceNow product teams

**Scope:** Incident Management module only (future: Problem Management, Change Management)

**Approach:** Static simulation (pre-generated data, no real-time agents initially)

---

## 🏗️ SYSTEM ARCHITECTURE

### **High-Level Architecture**

```
┌─────────────────────────────────────────────────────────────┐
│                    DATA LAYER                               │
│  • Synthetic Incidents (1000-5000)                          │
│  • KB Articles Database (100-200)                           │
│  • CMDB (Configuration Items)                               │
│  • Historical Tickets (2000-5000)                           │
│  • Team/Agent Definitions                                   │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                  CONTEXT LAYER                              │
│  • KB Article Retrieval (Vector Search)                     │
│  • CMDB Lookup (CI Identification)                          │
│  • Historical Ticket Search (Similarity)                    │
│  • Assignment Group Information                             │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                   LLM TRIAGE LAYER                          │
│  • Categorization (Category + Subcategory)                  │
│  • Prioritization (Urgency + Impact → Priority)             │
│  • Routing (Assignment Group)                               │
│  • Initial Response (Optional)                              │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                SIMULATION ENGINE                            │
│  • Apply LLM decisions to incident                          │
│  • Simulate resolution process                              │
│  • Calculate outcomes (resolution time, costs, SLA)         │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                EVALUATION LAYER                             │
│  • Compare predictions vs. ground truth                     │
│  • Calculate accuracy metrics                               │
│  • Calculate economic value metrics                         │
│  • Generate comparison reports                              │
└─────────────────────────────────────────────────────────────┘
```

---

## 📊 DETAILED COMPONENT SPECIFICATIONS

### **1. DATA LAYER**

#### **1.1 Incident Dataset**
**Source:** Synthetic generation (already done ✓)

**Specification:**
- **Size:** 1000 incidents minimum (5000 for publication)
- **Distribution:** 5% P1, 15% P2, 40% P3, 30% P4, 10% P5
- **Categories:** Software, Hardware, Network, Database, Security, Access, Inquiry/Help
- **Fields:** All 40+ ServiceNow standard fields

**Status:** ✅ COMPLETE (data_generation_v2.py)

#### **1.2 KB Articles Database**
**Purpose:** Provide context for LLM triage decisions

**Specification:**
- **Size:** 100-200 articles
- **Coverage:** At least 5-10 articles per major category
- **Structure:**
  ```json
  {
    "article_id": "KB0001234",
    "title": "How to Reset Password",
    "category": "Access",
    "subcategory": "Account Management",
    "symptoms": ["cannot login", "forgot password", "account locked"],
    "resolution_steps": [
      "Navigate to self-service portal",
      "Click 'Forgot Password'",
      "Follow email instructions"
    ],
    "related_errors": ["authentication failed", "invalid credentials"],
    "average_resolution_time": "15 minutes",
    "deflection_capable": true
  }
  ```

**Status:** 🔲 TODO

#### **1.3 CMDB (Configuration Items)**
**Purpose:** Identify affected IT assets

**Specification:**
- **Size:** 100-200 CIs
- **Types:** Servers, Applications, Network Devices, Databases, Workstations
- **Structure:** Already defined in generator ✓

**Status:** ✅ PARTIAL (expand from current 20 to 100-200)

#### **1.4 Historical Tickets**
**Purpose:** Provide "past incident" context

**Specification:**
- **Size:** 2000-5000 resolved incidents
- **Same format as test incidents**
- **Include resolutions and outcomes**

**Generation:** Use same incident generator, mark as "historical"

**Status:** 🔲 TODO

---

### **2. CONTEXT LAYER**

#### **2.1 KB Article Retrieval**

**Technology:**
- **Embedding Model:** sentence-transformers (all-MiniLM-L6-v2)
- **Vector Database:** ChromaDB or FAISS
- **Retrieval:** Top-k semantic similarity

**Implementation:**
```python
class KBRetrieval:
    def __init__(self, kb_articles):
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.vector_store = ChromaDB()
        self._embed_all_articles(kb_articles)
    
    def retrieve_relevant(self, incident_description, top_k=3):
        # Embed incident description
        query_embedding = self.embedder.encode(incident_description)
        
        # Search vector store
        results = self.vector_store.query(
            query_embedding, 
            n_results=top_k
        )
        
        return results
```

**Evaluation Metric:** Retrieval accuracy (are retrieved KBs actually relevant?)

#### **2.2 CMDB Identification**

**Approach 1: Keyword Matching (Simple)**
```python
def identify_ci_keyword(description):
    keywords = {
        'email': 'Email Server',
        'vpn': 'VPN Gateway',
        'database': 'Database Server',
        'oracle': 'Oracle Database',
        # ...
    }
    # Match keywords in description
```

**Approach 2: Embedding-based (Better)**
```python
def identify_ci_embedding(description):
    # Embed description
    # Find most similar CI based on CI descriptions
```

#### **2.3 Historical Ticket Search**

**Implementation:**
```python
class HistoricalSearch:
    def __init__(self, historical_incidents):
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.incidents = historical_incidents
        self._create_index()
    
    def find_similar(self, new_incident, top_k=5):
        # Embed new incident description
        # Search for similar historical incidents
        # Return with their resolutions
```

---

### **3. LLM TRIAGE LAYER**

#### **3.1 Task Decomposition**

**Milestone 1: Categorization Only** (Start here ⭐)
```
Input: Incident description (+ optional KB context)
Output: Category, Subcategory
Evaluation: Accuracy, F1-score
```

**Milestone 2: Priority Assignment**
```
Input: Incident description + context
Output: Urgency, Impact, Priority
Evaluation: Priority F1, SLA compliance rate
```

**Milestone 3: Complete Triage**
```
Input: Incident description + full context
Output: Category, Subcategory, Priority, Assignment Group, Initial Response
Evaluation: All metrics
```

#### **3.2 Prompt Engineering**

**Categorization Prompt Template:**
```
You are a ServiceNow IT service desk agent performing incident triage.

INCIDENT:
Short Description: {short_description}
Detailed Description: {detailed_description}

RELEVANT KB ARTICLES (optional):
1. {kb_article_1_title}: {kb_article_1_summary}
2. {kb_article_2_title}: {kb_article_2_summary}
3. {kb_article_3_title}: {kb_article_3_summary}

VALID CATEGORIES:
- Inquiry / Help (Subcategories: Antivirus, Email, Internal Application)
- Software (Subcategories: Email, Operating System)
- Hardware (Subcategories: CPU, Disk, Keyboard, Memory, Monitor, Mouse)
- Network (Subcategories: DHCP, DNS, IP Address, VPN, Wireless)
- Database (Subcategories: DB2, MS SQL Server, Oracle)
- Security (Subcategories: Potential Breach, Access Control)
- Access (Subcategories: Account Management, Permissions)

TASK: 
Assign the correct category and subcategory to this incident.

OUTPUT FORMAT (JSON only):
{
  "category": "<category>",
  "subcategory": "<subcategory>",
  "confidence": <0-1>,
  "reasoning": "<brief explanation>"
}
```

---

### **4. SIMULATION ENGINE**

#### **4.1 Resolution Simulation**

**Based on LLM Triage Decisions:**

```python
def simulate_resolution(incident, llm_prediction, ground_truth):
    """
    Simulate what happens when LLM makes triage decisions
    """
    # Start with base resolution time
    resolution_time = ground_truth['base_resolution_time']
    costs = {
        'downtime': 0,
        'labor': 0,
        'reassignment': 0,
        'sla_penalty': 0
    }
    
    # If category is wrong → reassignment penalty
    if llm_prediction['category'] != ground_truth['category']:
        resolution_time += 0.5  # 30 min delay
        costs['reassignment'] += 75
    
    # If priority is wrong → SLA impact
    if llm_prediction['priority'] != ground_truth['priority']:
        # Underestimated priority → longer to address
        # Overestimated → wasted resources
        resolution_time = adjust_for_priority_error(...)
    
    # If assignment group is wrong → reassignment
    if llm_prediction['assignment_group'] != ground_truth['assignment_group']:
        resolution_time += 0.5
        costs['reassignment'] += 75
    
    # Calculate final costs
    costs['downtime'] = calculate_downtime_cost(resolution_time, priority)
    costs['labor'] = calculate_labor_cost(resolution_time, team)
    
    # Check SLA breach
    sla_breach = resolution_time > sla_deadline
    if sla_breach:
        costs['sla_penalty'] = get_sla_penalty(priority)
    
    return {
        'resolution_time': resolution_time,
        'costs': costs,
        'sla_breach': sla_breach,
        'total_cost': sum(costs.values())
    }
```

---

### **5. EVALUATION LAYER**

#### **5.1 Metrics Framework**

**Traditional Metrics:**
```python
metrics = {
    'categorization_accuracy': % correct categories,
    'subcategorization_accuracy': % correct subcategories,
    'multi-label_f1': F1 for category+subcategory together,
    'priority_accuracy': % correct priorities,
    'priority_f1': F1 score per priority level,
    'routing_precision': Of LLM assignments, % correct,
    'routing_recall': Of correct assignments, % LLM found
}
```

**Economic Metrics (GDPval-inspired):**
```python
economic_metrics = {
    'value_score': (Cost_baseline - Cost_llm) / Cost_baseline,
    'cost_per_incident': Average total cost,
    'cost_avoidance': Total costs prevented,
    'roi': (Value created - LLM inference cost) / LLM cost
}
```

**Operational Metrics:**
```python
operational_metrics = {
    'mttr_reduction': % decrease in mean time to resolution,
    'reassignment_rate': % incidents requiring reassignment,
    'sla_compliance_rate': % incidents meeting SLA,
    'deflection_rate': % resolved without human (if testing responses)
}
```

---

## 🎯 PHASED IMPLEMENTATION PLAN

### **PHASE 1: Categorization Benchmark (Weeks 1-3)**

**Milestone 1.1: Basic Categorization (Week 1)**
- Generate 100 KB articles
- Test LLM categorization WITHOUT context
- Baseline: Rule-based keyword matching
- Metric: Categorization accuracy

**Milestone 1.2: Context-Enhanced (Week 2)**
- Add KB article retrieval
- Test LLM categorization WITH 3 KB articles
- Compare: No context vs. With context
- Metric: Accuracy improvement

**Milestone 1.3: Multi-Model Comparison (Week 3)**
- Test GPT-4, Claude, Gemini
- Compare performance
- Analyze failure modes
- Deliverable: Categorization benchmark paper/report

**SUCCESS CRITERIA:**
- LLM accuracy > 75% (acceptable)
- LLM accuracy > 85% (strong)
- LLM beats rule-based baseline by >10%

---

### **PHASE 2: Priority Assignment (Weeks 4-5)**

**Milestone 2.1: Priority Prediction**
- LLM predicts Urgency + Impact
- Calculate Priority from matrix
- Compare to ground truth

**Milestone 2.2: Economic Impact**
- Simulate resolution with LLM priorities
- Calculate cost of wrong priorities
- Measure economic value

**SUCCESS CRITERIA:**
- Priority F1 > 70%
- Economic value positive vs. baseline

---

### **PHASE 3: Complete Triage (Weeks 6-8)**

**Milestone 3.1: Full Triage Pipeline**
- Category + Priority + Routing together
- Test end-to-end workflow
- Measure combined performance

**Milestone 3.2: Baseline Comparisons**
- vs. Human performance (ground truth)
- vs. Rule-based systems
- vs. Fine-tuned models (if time)

**Milestone 3.3: Publication-Ready Results**
- Comprehensive evaluation
- Ablation studies (which context helps most?)
- Error analysis
- Recommendations

---

## 📁 SYSTEM COMPONENTS BREAKDOWN

### **Component 1: Knowledge Base System**

**Files:**
- `kb_articles.json` - KB article database
- `kb_generator.py` - Generate synthetic KBs
- `kb_retrieval.py` - Vector search implementation
- `kb_evaluator.py` - Test retrieval quality

**Dependencies:**
- sentence-transformers
- chromadb or faiss-cpu

**Timeline:** Week 1 (2-3 days)

---

### **Component 2: Context Assembly**

**Files:**
- `context_builder.py` - Assembles all context for an incident
- `cmdb_lookup.py` - CI identification
- `historical_search.py` - Find similar tickets

**Timeline:** Week 2 (2-3 days)

---

### **Component 3: LLM Triage System**

**Files:**
- `triage_agent.py` - Main LLM triage logic
- `prompts.py` - Prompt templates
- `prediction_parser.py` - Parse LLM structured outputs

**Timeline:** Week 2-3 (3-4 days)

---

### **Component 4: Evaluation Framework**

**Files:**
- `evaluator.py` - Calculate all metrics
- `simulator.py` - Simulate resolution process
- `baseline_systems.py` - Rule-based and random baselines
- `report_generator.py` - Generate results report

**Timeline:** Week 3-4 (3-4 days)

---

### **Component 5: Experiment Runner**

**Files:**
- `run_experiment.py` - Run full benchmark
- `config.yaml` - Experiment configuration
- `results_analyzer.py` - Analyze and visualize results

**Timeline:** Week 4 (2 days)

---

## 🔬 EXPERIMENT DESIGN

### **Experiment 1: Categorization Only**

**Variables:**
- **Independent:** Context type (None, KB only, KB+CMDB, KB+CMDB+History)
- **Dependent:** Categorization accuracy
- **Control:** Same test set, same models

**Test Set:** 1000 incidents

**Models:** GPT-4, Claude Opus, Gemini Pro

**Baseline:** Keyword-based categorization

---

### **Experiment 2: Priority Assignment**

**Variables:**
- **Independent:** Context richness
- **Dependent:** Priority F1, SLA compliance
- **Control:** Same test set

**Economic Analysis:** Cost of misprioritization

---

### **Experiment 3: Complete Triage**

**Variables:**
- **Independent:** Model type, context type
- **Dependent:** All metrics (accuracy + economic + operational)

**Ablation Studies:**
1. No context vs. full context
2. KB only vs. KB+CMDB vs. KB+CMDB+History
3. Different prompt templates
4. Different model sizes

---

## 📈 SUCCESS METRICS

### **Minimum Viable Performance (MVP)**
- Categorization accuracy: ≥ 75%
- Priority F1: ≥ 70%
- Routing precision: ≥ 70%
- Economic value: ≥ 15% improvement vs. baseline

### **Strong Performance (Publication-Worthy)**
- Categorization accuracy: ≥ 85%
- Priority F1: ≥ 80%
- Routing precision: ≥ 85%
- Economic value: ≥ 30% improvement vs. baseline
- Human parity: ≥ 90% of human performance

### **Red Flags (Need Iteration)**
- Accuracy < 60% on any task
- Negative economic value
- P1 false negative rate > 10%
- Critical errors > 5%

---

## 🛠️ TECHNOLOGY STACK

```
Programming Language: Python 3.10+

Data & ML:
├── pandas (data manipulation)
├── numpy (numerical operations)
├── sentence-transformers (embeddings)
├── chromadb or faiss-cpu (vector search)
└── scikit-learn (metrics, baselines)

LLM Integration:
├── AIDE (ServiceNow internal)
├── OR OpenAI API (external)
├── OR Anthropic API (external)
└── OR HuggingFace (for fine-tuned models)

Visualization:
├── matplotlib
├── seaborn
└── plotly (optional)

Development:
├── jupyter (notebooks for analysis)
├── pytest (testing)
└── git (version control)
```

---

## 📅 TIMELINE (8 Weeks)

### **Week 1: KB Articles & Simple Categorization**
- Day 1-2: Generate KB articles
- Day 3: Implement simple categorization test
- Day 4-5: Run experiments, analyze results

### **Week 2: Context Layer**
- Day 1-2: Build KB retrieval system
- Day 3: Test retrieval quality
- Day 4-5: Re-run categorization with context

### **Week 3: Priority Assignment**
- Day 1-2: Implement priority prediction
- Day 3-4: Economic simulation
- Day 5: Analysis and comparison

### **Week 4: Complete Triage**
- Day 1-2: Integrate all tasks
- Day 3-4: Full pipeline testing
- Day 5: Initial results review

### **Week 5: Baselines & Comparisons**
- Day 1: Implement rule-based baseline
- Day 2: Run baseline experiments
- Day 3-5: Model comparisons

### **Week 6: Ablation Studies**
- Test which context components matter most
- Optimize pipeline
- Error analysis

### **Week 7: Scale-Up & Validation**
- Generate 5000 incident test set
- Run comprehensive evaluation
- Statistical significance testing

### **Week 8: Documentation & Presentation**
- Write methodology
- Create visualizations
- Prepare presentation
- Document findings

---

## 🎯 DELIVERABLES

### **Code Deliverables:**
1. Complete incident generation pipeline ✓
2. KB article database and retrieval system
3. LLM triage implementation
4. Evaluation framework
5. Baseline implementations
6. Experiment runner
7. Results analysis tools

### **Data Deliverables:**
1. Synthetic incident dataset (1000-5000) ✓
2. KB article database (100-200)
3. CMDB database (100-200)
4. Historical tickets (2000-5000)
5. Evaluation results (metrics, charts)

### **Documentation Deliverables:**
1. Architecture document (this doc)
2. Methodology description
3. Results report
4. Code documentation
5. User guide

### **Presentation Deliverables:**
1. Management presentation (15-20 slides)
2. Technical deep-dive
3. Demo (if applicable)
4. Research paper (if publication target)

---

## 🔍 QUALITY ASSURANCE

### **Data Quality:**
- ✓ ServiceNow compliance validated
- ✓ Realistic distributions verified
- ✓ Field consistency checked
- 🔲 LLM validation (AIDE issues - pending)

### **System Quality:**
- Unit tests for each component
- Integration tests for pipeline
- Performance benchmarks
- Error handling

### **Research Quality:**
- Statistical significance testing
- Multiple model comparison
- Ablation studies
- Reproducibility (seed setting, version control)

---

## 🚨 RISK MITIGATION

### **Risk 1: AIDE Platform Issues**
**Mitigation:** 
- Have external API fallback (OpenAI, Anthropic)
- Document AIDE issues
- Work with ServiceNow IT to resolve

### **Risk 2: Poor LLM Performance**
**Mitigation:**
- Start with simple tasks (categorization only)
- Test multiple models
- Try prompt engineering
- Consider fine-tuning if needed

### **Risk 3: Timeline Slippage**
**Mitigation:**
- Focus on Phase 1 (categorization) first
- Phases 2-3 are optional extensions
- Minimum viable: Categorization benchmark only

### **Risk 4: Data Quality Issues**
**Mitigation:**
- Already validated distributions ✓
- Manual spot-checks
- Iterative refinement

---

## 📝 NEXT IMMEDIATE STEPS

### **This Week:**

**Day 1 (Today):**
- ✅ Complete architecture planning (this doc)
- → Generate KB articles (I'll give you code)
- → Test simple categorization (no context)

**Day 2:**
- → Build KB retrieval system
- → Test with context

**Day 3:**
- → Run categorization benchmark
- → Analyze results

**Day 4-5:**
- → Present findings to mentor
- → Get approval for Phase 2
- → Plan next steps

---

## 🎓 LEARNING OBJECTIVES

This benchmark will:
1. Demonstrate LLM capability for structured IT tasks
2. Quantify economic value of LLM-assisted triage
3. Identify optimal context strategies
4. Provide actionable insights for ServiceNow product
5. Establish methodology for future ITSM benchmarks

---

## 📊 EXPECTED OUTCOMES

### **Optimistic Scenario:**
- LLMs achieve >85% categorization accuracy
- 20-30% economic value improvement
- Clear context benefits demonstrated
- Strong case for LLM integration

### **Realistic Scenario:**
- LLMs achieve 75-85% accuracy
- 10-20% economic improvement
- Context helps but marginal gains
- Identifies specific use cases

### **Pessimistic Scenario:**
- LLMs achieve 60-75% accuracy
- Minimal economic benefit
- Context doesn't help much
- Identifies limitations and challenges

**All scenarios are valuable research outcomes!**

---

**STATUS:** Architecture complete, ready for implementation

**NEXT:** KB Article Generator code

---

**END OF ARCHITECTURE DOCUMENT**
