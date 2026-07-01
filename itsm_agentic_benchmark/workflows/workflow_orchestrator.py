#!/usr/bin/env python3
"""
workflow_orchestrator.py — All 4 ITSM Workflows + 7 Agent Prompts
===================================================================
WF1: Triage (3 agents parallel) — categorize, classify service/CI, link MI/problem
WF2: Classify (1 agent) — predict fields + sentiment
WF3: Resolution Plan (2 agents sequential) — plan → decompose actions
WF4: Post-Incident Review (1 agent) — generate PIR report
"""

import json
import os
import re
import time
import copy
from datetime import datetime
from typing import Any, Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from aide import AIDE
    AIDE_AVAILABLE = True
except ImportError:
    AIDE_AVAILABLE = False

import sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "environment")
if ENV_DIR not in sys.path:
    sys.path.insert(0, ENV_DIR)

from sim_tools import SimToolEnvironment, ToolResult


# ============================================================================
# PER-MODEL PROMPT CONFIGURATIONS
# ============================================================================
# Different LLMs respond better to different prompting styles.
# This maps model names to prompt modifiers applied to all agent prompts.

MODEL_PROMPT_CONFIGS = {
    "gpt-5.2": {
        "label": "GPT-5.2",
        "style": "concise",
        "prefix": "Be precise and efficient. Use minimum tool calls needed.",
        "temperature": 0.3,
        "max_completion_tokens": 2000,
    },
    "GPT-4.1": {
        "label": "GPT-4.1",
        "style": "detailed",
        "prefix": "Think carefully step by step. Explain your reasoning before each tool call. Verify your findings before updating.",
        "temperature": 0.4,
        "max_completion_tokens": 2500,
    },
    "Claude 3.7 Sonnet 20250219 v1": {
        "label": "Claude 3.7 Sonnet",
        "style": "structured",
        "prefix": "Follow a structured approach: 1) Gather information, 2) Analyze findings, 3) Make decisions, 4) Execute updates. Be thorough but avoid redundant searches.",
        "temperature": 0.3,
        "max_completion_tokens": 2000,
    },
    "gemini-2.5-pro": {
        "label": "Gemini 2.5 Pro",
        "style": "concise",
        "prefix": "Be direct and action-oriented. Search first, then decide, then update. Minimize unnecessary tool calls.",
        "temperature": 0.3,
        "max_completion_tokens": 2000,
    },
}

# Default config for unknown models
DEFAULT_PROMPT_CONFIG = {
    "label": "Unknown",
    "style": "concise",
    "prefix": "Be efficient. Investigate using tools, then update the incident.",
    "temperature": 0.3,
    "max_completion_tokens": 2000,
}


def get_model_config(model: str) -> dict:
    """Get prompt configuration for a model. Falls back to default."""
    # Try exact match first, then case-insensitive
    if model in MODEL_PROMPT_CONFIGS:
        return MODEL_PROMPT_CONFIGS[model]
    for key, config in MODEL_PROMPT_CONFIGS.items():
        if key.lower() == model.lower():
            return config
    cfg = DEFAULT_PROMPT_CONFIG.copy()
    cfg["label"] = model
    return cfg


def apply_model_style(base_prompt: str, model: str) -> str:
    """Apply model-specific prefix to a base prompt."""
    config = get_model_config(model)
    prefix = config.get("prefix", "")
    if prefix:
        return f"## MODEL INSTRUCTIONS\n{prefix}\n\n{base_prompt}"
    return base_prompt


# ============================================================================
# AGENT PROMPTS (7 agents)
# ============================================================================

def _build_taxonomy_block(env):
    tax = env._taxonomy
    lines = []
    for cat in sorted(tax.keys()):
        lines.append(f"- **{cat}**: {', '.join(tax[cat]['subcategories'])}")
    return "\n".join(lines)

def _build_priorities_block(env):
    pm = env._priority_matrix
    return ", ".join(sorted(pm.get("available_priorities", pm.get("observed_priorities", []))))

def _build_groups_block(env):
    real = [g["name"] for g in env._groups if g.get("is_real", True)]
    return ", ".join(sorted(real)[:50])

TOOL_CALL_FORMAT = """You call tools by outputting a JSON block:
```tool_call
{"tool": "<tool_name>", "params": {<parameters>}}
```
After each tool call you receive results. Only ONE tool per turn. After your final action, output DONE."""

# --- WF1 Agent A: Categorize ---
def prompt_wf1_agent_a(env):
    return f"""You are an ITSM Categorization Agent. Assign the correct category and subcategory to the incident.

## VALID CATEGORIES & SUBCATEGORIES
{_build_taxonomy_block(env)}

## TOOLS
- **get_taxonomy** — Get full category/subcategory list (params: none)
- **query_knowledge_base** — Search KB for clues (params: query, category, subcategory, top_k)
- **update_incident** — Set category + subcategory (params: incident_number, category, subcategory)

{TOOL_CALL_FORMAT}

## RULES
- Read the incident description carefully
- Select ONE category and ONE subcategory from the valid list
- Use query_knowledge_base if unsure
- Call update_incident with category and subcategory
- ONLY set category and subcategory — do NOT set other fields"""

# --- WF1 Agent B: Classify Service & CI ---
def prompt_wf1_agent_b(env):
    return f"""You are an ITSM Service & CI Classification Agent. Assign the correct business service and configuration item.

## TOOLS
- **get_service_catalog** — Search services (params: query, category, include_offerings, top_k)
- **search_cmdb** — Search CIs (params: query, category, ci_class, environment, service, top_k)
- **update_incident** — Set service + CI (params: incident_number, business_service, cmdb_ci)

{TOOL_CALL_FORMAT}

## RULES
- Search the service catalog to find the right business service
- Search the CMDB to find the affected configuration item
- Pick the MOST relevant service and CI based on the incident description
- Call update_incident with business_service and cmdb_ci
- ONLY set business_service and cmdb_ci — do NOT set other fields"""

# --- WF1 Agent C: Link MI/Problem ---
def prompt_wf1_agent_c(env):
    return f"""You are an ITSM Major Incident & Problem Linkage Agent. Determine if this incident is related to an active Major Incident or known Problem.

## TOOLS
- **check_major_incidents** — Search MIs (params: query, category, service, active_only, top_k)
- **lookup_problems** — Search problems (params: query, category, has_workaround, top_k)
- **set_mi_problem_linkage** — Link to MI or problem (params: incident_number, link_type, link_target, reason)
  link_type must be "major_incident", "problem", or "none"

{TOOL_CALL_FORMAT}

## RULES
- Search for related Major Incidents and Problems
- If you find a strong match, link using set_mi_problem_linkage
- If no match found, call set_mi_problem_linkage with link_type="none"
- Compare descriptions carefully — similar words don't always mean related"""

# --- WF2: Field Prediction ---
def prompt_wf2(env):
    return f"""You are an ITSM Field Prediction Agent. Predict and set priority, urgency, impact, and assignment group.

## VALID PRIORITIES
{_build_priorities_block(env)}

## VALID ASSIGNMENT GROUPS
{_build_groups_block(env)}

## TOOLS
- **get_record_metadata** — Get record info (params: incident_number)
- **get_issue_readiness** — Check if ready (params: incident_number)
- **get_sentiment** — Analyze sentiment (params: incident_number, description)
- **get_assignment_groups** — Find groups (params: query, category, escalation_level, top_k)
- **update_incident** — Set fields (params: incident_number, priority, urgency, impact, assignment_group)

{TOOL_CALL_FORMAT}

## RULES
- Check issue readiness first
- Analyze sentiment to inform priority
- Search for the right assignment group based on the incident category
- Set priority, urgency, impact, and assignment_group
- ONLY use valid priority values and group names from the lists above"""

# --- WF3 Agent 1: Resolution Plan ---
def prompt_wf3_agent1(env):
    return f"""You are an ITSM Resolution Planning Agent. Generate a resolution plan based on similar records, KB articles, and web search.

## TOOLS
- **get_record_details** — Get full incident (params: incident_number)
- **get_similar_records** — Find past similar incidents (params: incident_number, category, subcategory, top_k)
- **query_knowledge_base** — Search KB (params: query, category, subcategory, top_k)
- **web_search_simulated** — Web search (params: query, top_k)
- **save_activity_notes** — Save plan (params: incident_number, note_type, content)

{TOOL_CALL_FORMAT}

## RULES
- Gather information from similar records, KB, and web search
- Generate a resolution plan with: Completed Steps + Pending Steps
- Save the plan using save_activity_notes with note_type="resolution_plan"
- Your plan will be passed to the next agent for action decomposition"""

# --- WF3 Agent 2: Resolution Action ---
def prompt_wf3_agent2(env):
    return f"""You are an ITSM Resolution Action Agent. Decompose pending resolution steps into actionable tasks and create records.

## TOOLS
- **create_record** — Create task/change (params: table, fields)
  Valid tables: change_request, incident_task, problem, sc_task, sc_req_item
- **save_activity_notes** — Save summary (params: incident_number, note_type, content)

{TOOL_CALL_FORMAT}

## RULES
- Review the resolution plan from the previous agent
- For each pending step, determine if it needs a change_request or incident_task
- Create records for actionable steps using create_record
- Save a summary of created records using save_activity_notes"""

# --- WF4: Post-Incident Review ---
def prompt_wf4(env):
    return f"""You are an ITSM Post-Incident Review Agent. Generate a comprehensive PIR report.

## TOOLS
- **get_record_details** — Get full incident (params: incident_number)
- **get_child_incidents** — Get child incidents (params: incident_number)
- **get_related_records** — Get problems/changes/tasks (params: incident_number)
- **update_post_incident_summary** — Save PIR report (params: incident_number, report)

{TOOL_CALL_FORMAT}

## RULES
- Gather all incident data, child incidents, and related records
- Generate a 4-section PIR report:
  1. Executive Summary — brief overview of incident
  2. Customer/Service Impact — who was affected, SLA impact
  3. Technical Summary — root cause, timeline, resolution
  4. Action Items & Prevention — what to do to prevent recurrence
- Save the report using update_post_incident_summary"""


# ============================================================================
# TOOL CALL PARSER (reused)
# ============================================================================

def parse_tool_call(text: str) -> Optional[Dict]:
    for pattern in [
        r'```tool_call\s*\n?\s*(\{.*?\})\s*\n?\s*```',
        r'```(?:json)?\s*\n?\s*(\{.*?\})\s*\n?\s*```',
    ]:
        m = re.search(pattern, text, re.DOTALL)
        if m:
            try:
                d = json.loads(m.group(1))
                if "tool" in d:
                    return d
            except json.JSONDecodeError:
                pass
    m = re.search(r'(\{\s*"tool"\s*:.*?\})\s*(?:\n|$)', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    return None

def is_done(text: str) -> bool:
    return "DONE" in text.upper().split("```")[-1]


# ============================================================================
# SINGLE AGENT RUNNER
# ============================================================================

class AgentRunner:
    """Runs one agent through its ReAct loop."""

    def __init__(self, env: SimToolEnvironment, agent_name: str,
                 system_prompt: str, tool_map: dict,
                 model: str = "gpt-5.2", max_steps: int = 10,
                 rate_limit: float = 1.5, temperature: float = 0.3,
                 aide_client=None):
        self.env = env
        self.agent_name = agent_name
        self.system_prompt = system_prompt
        self.tool_map = tool_map
        self.model = model
        self.max_steps = max_steps
        self.rate_limit = rate_limit
        self.temperature = temperature
        self.aide = aide_client

    def execute_tool(self, tool_call: dict) -> ToolResult:
        name = tool_call.get("tool", "")
        params = tool_call.get("params", {})
        if name not in self.tool_map:
            return ToolResult(name, False, None,
                              f"Unknown tool: {name}. Available: {sorted(self.tool_map.keys())}", 0)
        try:
            fn = self.tool_map[name]
            # Handle tools with positional incident_number
            if name in ("update_incident", "escalate_incident", "set_mi_problem_linkage",
                        "update_post_incident_summary"):
                inc = params.pop("incident_number", "UNKNOWN")
                if name == "escalate_incident":
                    reason = params.pop("reason", "")
                    return fn(inc, reason=reason, **params)
                elif name == "set_mi_problem_linkage":
                    lt = params.pop("link_type", "none")
                    lt_target = params.pop("link_target", "")
                    reason = params.pop("reason", "")
                    return fn(inc, link_type=lt, link_target=lt_target, reason=reason)
                elif name == "update_post_incident_summary":
                    report = params.pop("report", "")
                    return fn(inc, report=report)
                else:
                    return fn(inc, **params)
            return fn(**params)
        except Exception as e:
            return ToolResult(name, False, None, f"Error: {str(e)}", 0)

    def call_llm(self, messages: list) -> str:
        if not self.aide:
            return '```tool_call\n{"tool": "update_incident", "params": {"incident_number": "INC0000001", "category": "Network", "subcategory": "DNS", "priority": "P3", "assignment_group": "Network-L1"}}\n```\nDONE'
        resp = self.aide.call_llm(model=self.model, payload={
            "messages": messages, "temperature": self.temperature,
            "max_completion_tokens": 2000, "stream": False
        })
        return self._extract(resp)

    def _extract(self, resp):
        if isinstance(resp, str):
            try: resp = json.loads(resp)
            except: return resp
        if isinstance(resp, dict):
            if "choices" in resp:
                c = resp["choices"]
                if c and isinstance(c[0], dict):
                    m = c[0].get("message", {})
                    if isinstance(m, dict): return m.get("content", "")
                    return c[0].get("text", "")
            return resp.get("content", resp.get("text", str(resp)))
        return str(resp)

    def run(self, user_message: str) -> Dict:
        """Run agent loop. Returns step log + final output."""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_message},
        ]
        steps = []
        start = time.time()
        tool_calls = 0
        completed = False

        for step in range(1, self.max_steps + 1):
            try:
                output = self.call_llm(messages)
            except Exception as e:
                steps.append({"step": step, "type": "error", "error": str(e)})
                time.sleep(self.rate_limit * 2)
                continue

            if not output or not output.strip():
                steps.append({"step": step, "type": "empty"})
                continue

            messages.append({"role": "assistant", "content": output})
            tc = parse_tool_call(output)

            if tc:
                tool_calls += 1
                result = self.execute_tool(tc)
                steps.append({
                    "step": step, "type": "tool_call",
                    "tool": tc.get("tool"), "params": tc.get("params", {}),
                    "success": result.success, "message": result.message,
                })
                messages.append({"role": "user", "content":
                    f"Tool: {tc['tool']}\nSuccess: {result.success}\n"
                    f"Message: {result.message}\n"
                    f"Results:\n{json.dumps(result.data, indent=2, default=str)[:3000]}"})

                if is_done(output):
                    completed = True
                    break
            else:
                if is_done(output):
                    completed = True
                    steps.append({"step": step, "type": "done", "content": output[:500]})
                    break
                steps.append({"step": step, "type": "reasoning"})
                messages.append({"role": "user", "content": "Please proceed with a tool call."})

            time.sleep(self.rate_limit)

        return {
            "agent": self.agent_name,
            "steps": steps,
            "tool_calls": tool_calls,
            "completed": completed,
            "duration": round(time.time() - start, 2),
        }


# ============================================================================
# WORKFLOW IMPLEMENTATIONS
# ============================================================================

class WorkflowRunner:
    """Runs all 4 workflows for a single incident."""

    def __init__(self, env: SimToolEnvironment, model: str = "gpt-5.2",
                 max_steps: int = 10, rate_limit: float = 1.5,
                 aide_client=None):
        self.env = env
        self.model = model
        self.max_steps = max_steps
        self.rate_limit = rate_limit
        self.aide = aide_client
        self.model_config = get_model_config(model)

    def _make_runner(self, name: str, prompt: str, tools: dict) -> AgentRunner:
        styled_prompt = apply_model_style(prompt, self.model)
        return AgentRunner(
            env=self.env, agent_name=name, system_prompt=styled_prompt,
            tool_map=tools, model=self.model, max_steps=self.max_steps,
            rate_limit=self.rate_limit,
            temperature=self.model_config.get("temperature", 0.3),
            aide_client=self.aide)

    # ------------------------------------------------------------------
    # WF1: Triage (3 agents — parallel)
    # ------------------------------------------------------------------
    def run_wf1_triage(self, incident: dict, inc_number: str) -> Dict:
        inc_data = incident.get("incident_data", incident)
        short_desc = inc_data.get("short_description", "")
        description = inc_data.get("description",
                      inc_data.get("detailed_description", short_desc))

        user_msg = (f"Incident {inc_number}: {short_desc}\n"
                    f"Description: {description}")

        # Agent A: Categorize
        agent_a = self._make_runner("WF1_AgentA_Categorize",
            prompt_wf1_agent_a(self.env), {
                "get_taxonomy": self.env.get_taxonomy,
                "query_knowledge_base": self.env.query_knowledge_base,
                "update_incident": self.env.update_incident,
            })

        # Agent B: Service & CI
        agent_b = self._make_runner("WF1_AgentB_ServiceCI",
            prompt_wf1_agent_b(self.env), {
                "get_service_catalog": self.env.get_service_catalog,
                "search_cmdb": self.env.search_cmdb,
                "update_incident": self.env.update_incident,
            })

        # Agent C: MI/Problem Linkage
        agent_c = self._make_runner("WF1_AgentC_Linkage",
            prompt_wf1_agent_c(self.env), {
                "check_major_incidents": self.env.check_major_incidents,
                "lookup_problems": self.env.lookup_problems,
                "set_mi_problem_linkage": self.env.set_mi_problem_linkage,
            })

        # Run in parallel
        results = {}
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {
                pool.submit(agent_a.run, user_msg): "agent_a",
                pool.submit(agent_b.run, user_msg): "agent_b",
                pool.submit(agent_c.run, user_msg): "agent_c",
            }
            for future in as_completed(futures):
                key = futures[future]
                try:
                    results[key] = future.result()
                except Exception as e:
                    results[key] = {"agent": key, "error": str(e),
                                    "steps": [], "tool_calls": 0,
                                    "completed": False, "duration": 0}

        return {"workflow": "WF1_Triage", "agents": results}

    # ------------------------------------------------------------------
    # WF2: Classify (1 agent)
    # ------------------------------------------------------------------
    def run_wf2_classify(self, incident: dict, inc_number: str) -> Dict:
        inc_data = incident.get("incident_data", incident)
        short_desc = inc_data.get("short_description", "")
        description = inc_data.get("description",
                      inc_data.get("detailed_description", short_desc))
        category = self.env.get_incident_state(inc_number).get("category", "")

        user_msg = (f"Incident {inc_number}: {short_desc}\n"
                    f"Description: {description}\n"
                    f"Current category: {category}")

        agent = self._make_runner("WF2_FieldPrediction",
            prompt_wf2(self.env), {
                "get_record_metadata": self.env.get_record_metadata,
                "get_issue_readiness": self.env.get_issue_readiness,
                "get_sentiment": lambda inc=inc_number, desc=description, **kw:
                    self.env.get_sentiment(inc, desc),
                "get_assignment_groups": self.env.get_assignment_groups,
                "update_incident": self.env.update_incident,
            })

        result = agent.run(user_msg)
        return {"workflow": "WF2_Classify", "agents": {"field_prediction": result}}

    # ------------------------------------------------------------------
    # WF3: Resolution Plan (2 agents — sequential)
    # ------------------------------------------------------------------
    def run_wf3_resolution(self, incident: dict, inc_number: str) -> Dict:
        inc_data = incident.get("incident_data", incident)
        short_desc = inc_data.get("short_description", "")
        description = inc_data.get("description",
                      inc_data.get("detailed_description", short_desc))
        state = self.env.get_incident_state(inc_number)
        category = state.get("category", "")
        subcategory = state.get("subcategory", "")

        # Agent 1: Resolution Plan
        user_msg_1 = (f"Incident {inc_number}: {short_desc}\n"
                      f"Description: {description}\n"
                      f"Category: {category}, Subcategory: {subcategory}")

        agent1 = self._make_runner("WF3_Agent1_ResolutionPlan",
            prompt_wf3_agent1(self.env), {
                "get_record_details": lambda inc=inc_number, **kw:
                    self.env.get_record_details(inc, inc_data),
                "get_similar_records": self.env.get_similar_records,
                "query_knowledge_base": self.env.query_knowledge_base,
                "web_search_simulated": self.env.web_search_simulated,
                "save_activity_notes": self.env.save_activity_notes,
            })
        result1 = agent1.run(user_msg_1)

        # Extract plan from activity notes for Agent 2
        notes = self.env.get_incident_state(inc_number).get("activity_notes", [])
        plan_text = "\n".join(n.get("content", "") for n in notes
                              if n.get("type") == "resolution_plan")
        if not plan_text:
            plan_text = "No resolution plan was saved by Agent 1."

        # Agent 2: Resolution Action
        user_msg_2 = (f"Incident {inc_number}: {short_desc}\n"
                      f"Resolution Plan from Agent 1:\n{plan_text}\n\n"
                      f"Decompose pending steps into actionable tasks and create records.")

        agent2 = self._make_runner("WF3_Agent2_ResolutionAction",
            prompt_wf3_agent2(self.env), {
                "create_record": self.env.create_record,
                "save_activity_notes": self.env.save_activity_notes,
            })
        result2 = agent2.run(user_msg_2)

        return {"workflow": "WF3_Resolution",
                "agents": {"plan": result1, "action": result2}}

    # ------------------------------------------------------------------
    # WF4: Post-Incident Review (1 agent)
    # ------------------------------------------------------------------
    def run_wf4_pir(self, incident: dict, inc_number: str) -> Dict:
        inc_data = incident.get("incident_data", incident)
        short_desc = inc_data.get("short_description", "")
        description = inc_data.get("description",
                      inc_data.get("detailed_description", short_desc))

        user_msg = (f"Incident {inc_number}: {short_desc}\n"
                    f"Description: {description}\n"
                    f"Generate a Post-Incident Review report.")

        agent = self._make_runner("WF4_PIR",
            prompt_wf4(self.env), {
                "get_record_details": lambda inc=inc_number, **kw:
                    self.env.get_record_details(inc, inc_data),
                "get_child_incidents": self.env.get_child_incidents,
                "get_related_records": self.env.get_related_records,
                "update_post_incident_summary": self.env.update_post_incident_summary,
            })

        result = agent.run(user_msg)
        return {"workflow": "WF4_PIR", "agents": {"pir": result}}

    # ------------------------------------------------------------------
    # Run ALL workflows for one incident
    # ------------------------------------------------------------------
    def run_all(self, incident: dict, incident_index: int = 0) -> Dict:
        inc_data = incident.get("incident_data", incident)
        inc_number = (inc_data.get("number") or
                      inc_data.get("incident_number") or
                      f"INC{incident_index + 1:07d}")
        short_desc = inc_data.get("short_description", "No description")

        self.env.reset_call_log()
        self.env.reset_incident_state()
        start = time.time()

        print(f"\n{'='*60}")
        print(f"  INCIDENT: {inc_number}")
        print(f"  {short_desc}")
        print(f"{'='*60}")

        workflow_results = {}

        # WF1: Triage
        print(f"\n  [WF1] Triage & Categorize (3 agents parallel)...")
        wf1 = self.run_wf1_triage(incident, inc_number)
        workflow_results["wf1_triage"] = wf1
        _print_wf_summary("WF1", wf1)

        # WF2: Classify
        print(f"\n  [WF2] Field Prediction...")
        wf2 = self.run_wf2_classify(incident, inc_number)
        workflow_results["wf2_classify"] = wf2
        _print_wf_summary("WF2", wf2)

        # WF3: Resolution
        print(f"\n  [WF3] Resolution Plan (2 agents sequential)...")
        wf3 = self.run_wf3_resolution(incident, inc_number)
        workflow_results["wf3_resolution"] = wf3
        _print_wf_summary("WF3", wf3)

        # WF4: PIR
        print(f"\n  [WF4] Post-Incident Review...")
        wf4 = self.run_wf4_pir(incident, inc_number)
        workflow_results["wf4_pir"] = wf4
        _print_wf_summary("WF4", wf4)

        duration = round(time.time() - start, 2)
        final_state = self.env.get_incident_state(inc_number)

        ground_truth = {
            "category": inc_data.get("category"),
            "subcategory": inc_data.get("subcategory"),
            "priority": inc_data.get("priority"),
            "assignment_group": inc_data.get("assignment_group"),
            "business_service": inc_data.get("business_service"),
            "cmdb_ci": inc_data.get("affected_ci", inc_data.get("cmdb_ci")),
            "related_incidents": inc_data.get("related_incidents", []),
            "related_problems": inc_data.get("related_problems", []),
            "resolution_notes": inc_data.get("resolution_notes", ""),
            "root_cause": inc_data.get("root_cause", ""),
        }

        print(f"\n  📊 Total duration: {duration}s")
        print(f"  📝 Final state: {json.dumps(final_state, default=str)[:300]}")

        return {
            "incident_number": inc_number,
            "short_description": short_desc,
            "model": self.model,
            "model_config": self.model_config,
            "final_state": final_state,
            "ground_truth": ground_truth,
            "workflows": workflow_results,
            "call_log": self.env.get_call_log(),
            "tool_stats": self.env.get_tool_stats(),
            "duration_seconds": duration,
        }


def _print_wf_summary(label: str, wf: dict):
    agents = wf.get("agents", {})
    for name, res in agents.items():
        if isinstance(res, dict):
            tc = res.get("tool_calls", 0)
            ok = res.get("completed", False)
            dur = res.get("duration", 0)
            print(f"    {name}: {tc} tools, {dur}s, done={ok}")