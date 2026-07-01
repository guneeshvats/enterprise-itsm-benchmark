#!/usr/bin/env python3
"""
agent_loop.py — Phase 2: Agentic Incident Management Loop
============================================================
Runs an LLM agent through incident triage & resolution using simulated
ITSM tools. Uses ReAct-style prompting over AIDE's call_llm API.

Flow per incident:
  1. Agent receives incident description
  2. Agent reasons about what to investigate
  3. Agent calls tools (search_cmdb, query_kb, etc.)
  4. Agent receives tool results, reasons again
  5. Agent calls update_incident with final triage decisions
  6. Loop ends — evaluation compares agent state vs ground truth

Usage:
    python agent_loop.py [--model gpt-5.2] [--max-steps 15] [--incidents 10]
"""

import json
import os
import re
import time
import argparse
from datetime import datetime
from typing import Any, Dict, List, Optional

# AIDE import — only available on AIDE platform
try:
    from aide import AIDE
    AIDE_AVAILABLE = True
except ImportError:
    AIDE_AVAILABLE = False
    print("[WARNING] AIDE not available — running in dry-run mode")

# Local imports
import sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "environment")
if ENV_DIR not in sys.path:
    sys.path.insert(0, ENV_DIR)

from sim_tools import SimToolEnvironment, ToolResult


# ============================================================================
# SYSTEM PROMPT
# ============================================================================

SYSTEM_PROMPT_TEMPLATE = """You are an expert IT Service Management (ITSM) agent. Your job is to triage and resolve incidents by investigating the environment using available tools, then updating the incident with correct values.

## VALID CATEGORIES & SUBCATEGORIES
You MUST use one of these exact category/subcategory combinations when updating an incident:

{taxonomy_block}

## VALID PRIORITIES
{priorities_block}

## VALID ASSIGNMENT GROUPS
{groups_block}

## YOUR WORKFLOW
1. Read the incident description carefully
2. Investigate using the tools available to you
3. Based on your findings, update the incident with the correct triage values

## AVAILABLE TOOLS
You call tools by outputting a JSON block in this exact format:

```tool_call
{
  "tool": "<tool_name>",
  "params": { <parameters> }
}
```

After each tool call, you will receive the results. Analyze them and decide your next action.

### Tool Descriptions:

**search_cmdb** — Search for Configuration Items
  params: query (str), category (str), ci_class (str), environment (str), service (str), top_k (int)

**query_knowledge_base** — Search KB articles for troubleshooting info
  params: query (str), category (str), subcategory (str), top_k (int)

**check_major_incidents** — Check for active/related Major Incidents
  params: query (str), category (str), service (str), active_only (bool), top_k (int)

**lookup_problems** — Find known Problem records
  params: query (str), category (str), has_workaround (bool), top_k (int)

**get_assignment_groups** — Find groups to route the incident to
  params: query (str), category (str), escalation_level (str), top_k (int)

**get_service_catalog** — Look up business services
  params: query (str), category (str), include_offerings (bool), top_k (int)

**update_incident** — Set incident fields (THIS IS YOUR FINAL ACTION)
  params: incident_number (str, required), plus any of: category, subcategory, priority, urgency, impact, assignment_group, cmdb_ci, business_service, short_description, work_notes, state

**escalate_incident** — Escalate to higher-level group
  params: incident_number (str, required), reason (str, required), target_group (str), priority_override (str)

## RULES
- Think step by step before each tool call
- Use 2-6 tool calls to investigate before updating (don't guess blindly)
- Your FINAL action must be update_incident with at least: category, subcategory, priority, assignment_group
- ONLY use categories and subcategories from the VALID list above
- If you find a related Major Incident, consider escalation
- Only call ONE tool at a time
- After update_incident, output "DONE" to signal completion

## EXAMPLE

Thinking: The incident describes email delivery failures. Let me check the KB for known email issues.

```tool_call
{
  "tool": "query_knowledge_base",
  "params": {"query": "email delivery failure", "category": "Email", "top_k": 5}
}
```

[Results returned]

Thinking: Found relevant KB articles about SMTP relay issues. Now let me find the right assignment group.

```tool_call
{
  "tool": "get_assignment_groups",
  "params": {"category": "Email", "top_k": 5}
}
```

[Results returned]

Thinking: Based on my investigation, I can now triage this incident.

```tool_call
{
  "tool": "update_incident",
  "params": {
    "incident_number": "INC0000001",
    "category": "Email",
    "subcategory": "Delivery",
    "priority": "P3",
    "assignment_group": "Email-Admin",
    "cmdb_ci": "MAIL-DC1-SMTP-01",
    "business_service": "Email Service",
    "work_notes": "Investigated KB articles. SMTP relay misconfiguration causing delivery failures. Assigned to Email-Admin team."
  }
}
```

DONE
"""


def build_system_prompt(env: SimToolEnvironment) -> str:
    """Build system prompt with taxonomy, priorities, and groups from the environment."""
    taxonomy = env._taxonomy
    priority_matrix = env._priority_matrix
    groups = env._groups

    # Build taxonomy block
    tax_lines = []
    for cat in sorted(taxonomy.keys()):
        subcats = taxonomy[cat]["subcategories"]
        tax_lines.append(f"- **{cat}**: {', '.join(subcats)}")
    taxonomy_block = "\n".join(tax_lines)

    # Build priorities block
    available = priority_matrix.get("available_priorities",
                priority_matrix.get("observed_priorities", []))
    priorities_block = ", ".join(sorted(available))

    # Build groups block (real groups only, truncate if too many)
    real_groups = [g["name"] for g in groups if g.get("is_real", True)]
    if not real_groups:
        real_groups = [g["name"] for g in groups[:40]]
    groups_block = ", ".join(sorted(real_groups)[:50])

    return (SYSTEM_PROMPT_TEMPLATE
            .replace("{taxonomy_block}", taxonomy_block)
            .replace("{priorities_block}", priorities_block)
            .replace("{groups_block}", groups_block))


# ============================================================================
# TOOL CALL PARSER
# ============================================================================

def parse_tool_call(agent_output: str) -> Optional[Dict]:
    """
    Extract tool call JSON from agent output.
    Looks for ```tool_call ... ``` blocks.
    """
    # Pattern 1: ```tool_call\n{...}\n```
    match = re.search(r'```tool_call\s*\n?\s*(\{.*?\})\s*\n?\s*```',
                      agent_output, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Pattern 2: ```json\n{...}\n``` with "tool" key
    match = re.search(r'```(?:json)?\s*\n?\s*(\{.*?\})\s*\n?\s*```',
                      agent_output, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(1))
            if "tool" in data:
                return data
        except json.JSONDecodeError:
            pass

    # Pattern 3: Bare JSON with "tool" key (no code blocks)
    match = re.search(r'(\{\s*"tool"\s*:.*?\})\s*(?:\n|$)',
                      agent_output, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    return None


def is_done(agent_output: str) -> bool:
    """Check if the agent has signaled completion."""
    return "DONE" in agent_output.upper().split("```")[-1]


# ============================================================================
# AGENT RUNNER
# ============================================================================

class AgentRunner:
    """
    Runs the ReAct agent loop for a single incident.
    """

    def __init__(self, env: SimToolEnvironment, model: str = "gpt-5.2",
                 max_steps: int = 15, rate_limit_delay: float = 1.5,
                 temperature: float = 0.3, aide_client=None):
        self.env = env
        self.model = model
        self.max_steps = max_steps
        self.rate_limit_delay = rate_limit_delay
        self.temperature = temperature
        self.aide = aide_client

        # Map tool names to environment methods
        self._tool_map = {
            "search_cmdb": self.env.search_cmdb,
            "query_knowledge_base": self.env.query_knowledge_base,
            "check_major_incidents": self.env.check_major_incidents,
            "lookup_problems": self.env.lookup_problems,
            "get_assignment_groups": self.env.get_assignment_groups,
            "get_service_catalog": self.env.get_service_catalog,
            "update_incident": self.env.update_incident,
            "escalate_incident": self.env.escalate_incident,
        }

    def execute_tool(self, tool_call: Dict) -> ToolResult:
        """Execute a parsed tool call against the environment."""
        tool_name = tool_call.get("tool", "")
        params = tool_call.get("params", {})

        if tool_name not in self._tool_map:
            return ToolResult(tool_name, False, None,
                              f"Unknown tool: {tool_name}. "
                              f"Available: {sorted(self._tool_map.keys())}", 0)

        try:
            fn = self._tool_map[tool_name]
            # update_incident and escalate_incident have positional args
            if tool_name == "update_incident":
                inc_num = params.pop("incident_number", "UNKNOWN")
                return fn(inc_num, **params)
            elif tool_name == "escalate_incident":
                inc_num = params.pop("incident_number", "UNKNOWN")
                reason = params.pop("reason", "")
                return fn(inc_num, reason=reason, **params)
            else:
                return fn(**params)
        except Exception as e:
            return ToolResult(tool_name, False, None,
                              f"Tool execution error: {str(e)}", 0)

    def call_llm(self, messages: List[Dict]) -> str:
        """Call AIDE LLM and return content string."""
        if not self.aide:
            return '```tool_call\n{"tool": "update_incident", "params": {"incident_number": "INC0000001", "category": "Network", "priority": "P3", "assignment_group": "Network-L1"}}\n```\nDONE'

        response = self.aide.call_llm(
            model=self.model,
            payload={
                "messages": messages,
                "temperature": self.temperature,
                "max_completion_tokens": 2000,
                "stream": False
            }
        )

        # Extract content (handle various response formats)
        return self._extract_content(response)

    def _extract_content(self, response: Any) -> str:
        """Extract text content from AIDE response."""
        if isinstance(response, str):
            try:
                response = json.loads(response)
            except json.JSONDecodeError:
                return response

        if isinstance(response, dict):
            if "choices" in response:
                choices = response.get("choices", [])
                if choices and isinstance(choices[0], dict):
                    msg = choices[0].get("message", {})
                    if isinstance(msg, dict):
                        return msg.get("content", "")
                    return choices[0].get("text", "")
            if "content" in response:
                return response["content"]
            if "text" in response:
                return response["text"]

        return str(response)

    def run(self, incident: Dict, incident_index: int = 0) -> Dict:
        """
        Run the full agent loop for one incident.

        Args:
            incident: The incident dict (from synthetic_incidents.json)
            incident_index: Index in the dataset (for auto-numbering)

        Returns:
            Dict with run results
        """
        inc_data = incident.get("incident_data", incident)
        inc_number = (inc_data.get("number") or
                      inc_data.get("incident_number") or
                      f"INC{incident_index + 1:07d}")
        short_desc = inc_data.get("short_description", "No description")
        description = inc_data.get("description",
                      inc_data.get("detailed_description", short_desc))

        # Reset environment state for this incident
        self.env.reset_call_log()

        # Build system prompt with taxonomy
        system_prompt = build_system_prompt(self.env)

        # Build initial user message
        user_message = f"""## Incident to Triage

**Incident Number:** {inc_number}
**Short Description:** {short_desc}
**Detailed Description:** {description}

Please investigate this incident using the available tools, then update it with the correct triage values (category, subcategory, priority, assignment_group, and any other relevant fields)."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

        steps = []
        start_time = time.time()
        completed = False
        tool_call_count = 0

        print(f"\n{'='*60}")
        print(f"  INCIDENT: {inc_number}")
        print(f"  {short_desc}")
        print(f"{'='*60}")

        for step_num in range(1, self.max_steps + 1):
            print(f"\n  [Step {step_num}/{self.max_steps}] Calling LLM...")

            try:
                agent_output = self.call_llm(messages)
            except Exception as e:
                print(f"  ❌ LLM call failed: {e}")
                steps.append({
                    "step": step_num,
                    "type": "error",
                    "error": str(e),
                })
                time.sleep(self.rate_limit_delay * 2)
                continue

            if not agent_output or not agent_output.strip():
                print(f"  ⚠️  Empty response")
                steps.append({"step": step_num, "type": "empty_response"})
                continue

            # Log the agent's thinking (first 200 chars)
            thinking_preview = agent_output[:200].replace("\n", " ")
            print(f"  💭 {thinking_preview}...")

            # Append agent response to conversation
            messages.append({"role": "assistant", "content": agent_output})

            # Parse tool call
            tool_call = parse_tool_call(agent_output)

            if tool_call:
                tool_name = tool_call.get("tool", "unknown")
                tool_params = tool_call.get("params", {})
                print(f"  🔧 Tool: {tool_name}({json.dumps(tool_params, default=str)[:100]})")

                # Execute tool
                result = self.execute_tool(tool_call)
                tool_call_count += 1

                print(f"  📋 Result: {result.message}")

                # Log step
                steps.append({
                    "step": step_num,
                    "type": "tool_call",
                    "tool": tool_name,
                    "params": tool_params,
                    "success": result.success,
                    "result_count": result.result_count,
                    "message": result.message,
                })

                # Feed result back to agent
                result_text = (f"Tool: {tool_name}\n"
                               f"Success: {result.success}\n"
                               f"Message: {result.message}\n"
                               f"Results:\n{json.dumps(result.data, indent=2, default=str)[:3000]}")

                messages.append({"role": "user", "content": result_text})

                # Check if this was the terminal action
                if tool_name == "update_incident" and result.success:
                    if is_done(agent_output):
                        completed = True
                        print(f"  ✅ Agent completed triage")
                        break
                    # Even without DONE, if update was successful, check next response
                    # Agent might say DONE in next turn

            else:
                # No tool call found — check if agent said DONE (maybe after update)
                if is_done(agent_output):
                    completed = True
                    print(f"  ✅ Agent signaled DONE")
                    break
                else:
                    steps.append({
                        "step": step_num,
                        "type": "reasoning",
                        "content_preview": agent_output[:300],
                    })
                    # Nudge the agent to take action
                    messages.append({
                        "role": "user",
                        "content": "Please proceed with a tool call. Use the ```tool_call format to call a tool."
                    })

            # Rate limiting
            time.sleep(self.rate_limit_delay)

        duration = round(time.time() - start_time, 2)
        final_state = self.env.get_incident_state(inc_number)

        if not completed:
            print(f"  ⚠️  Max steps reached without completion")

        print(f"\n  📊 Result: {tool_call_count} tool calls, "
              f"{duration}s, completed={completed}")
        if final_state:
            print(f"  📝 Final state: {json.dumps(final_state, default=str)[:200]}")

        return {
            "incident_number": inc_number,
            "short_description": short_desc,
            "final_state": final_state,
            "ground_truth": {
                "category": inc_data.get("category"),
                "subcategory": inc_data.get("subcategory"),
                "priority": inc_data.get("priority"),
                "assignment_group": inc_data.get("assignment_group"),
                "business_service": inc_data.get("business_service"),
            },
            "steps": steps,
            "tool_calls": tool_call_count,
            "completed": completed,
            "duration_seconds": duration,
            "call_log": self.env.get_call_log(),
        }


# ============================================================================
# BATCH RUNNER
# ============================================================================

def load_incidents(path: str, limit: int = None) -> List[Dict]:
    """Load incidents from synthetic_incidents.json."""
    with open(path, "r") as f:
        data = json.load(f)

    records = data.get("records", data.get("incidents", []))
    if isinstance(data, list):
        records = data

    if limit:
        records = records[:limit]

    print(f"[INFO] Loaded {len(records)} incidents")
    return records


def run_benchmark(incidents: List[Dict], env: SimToolEnvironment,
                  model: str, max_steps: int, rate_limit_delay: float,
                  aide_client=None) -> List[Dict]:
    """Run the agent on all incidents and collect results."""
    runner = AgentRunner(
        env=env,
        model=model,
        max_steps=max_steps,
        rate_limit_delay=rate_limit_delay,
        aide_client=aide_client,
    )

    results = []
    for i, incident in enumerate(incidents):
        print(f"\n{'#'*60}")
        print(f"  INCIDENT {i+1}/{len(incidents)}")
        print(f"{'#'*60}")

        result = runner.run(incident, incident_index=i)
        results.append(result)

    return results


def save_results(results: List[Dict], output_path: str):
    """Save benchmark results."""
    summary = {
        "run_date": datetime.now().isoformat(),
        "total_incidents": len(results),
        "completed": sum(1 for r in results if r["completed"]),
        "avg_tool_calls": round(
            sum(r["tool_calls"] for r in results) / max(len(results), 1), 1),
        "avg_duration_seconds": round(
            sum(r["duration_seconds"] for r in results) / max(len(results), 1), 1),
        "results": results,
    }

    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\n[SAVED] {output_path} ({os.path.getsize(output_path) / 1024:.1f} KB)")
    print(f"  Completed: {summary['completed']}/{summary['total_incidents']}")
    print(f"  Avg tool calls: {summary['avg_tool_calls']}")
    print(f"  Avg duration: {summary['avg_duration_seconds']}s")


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Run agentic ITSM benchmark")
    parser.add_argument("--model", default="gpt-5.2",
                        help="LLM model name (default: gpt-5.2)")
    parser.add_argument("--max-steps", type=int, default=15,
                        help="Max agent steps per incident (default: 15)")
    parser.add_argument("--incidents", type=int, default=None,
                        help="Number of incidents to process (default: all)")
    parser.add_argument("--rate-limit", type=float, default=1.5,
                        help="Delay between API calls in seconds (default: 1.5)")
    parser.add_argument("--sim-data", default=None,
                        help="Path to sim_data.json")
    parser.add_argument("--incident-data", default=None,
                        help="Path to synthetic_incidents.json")
    parser.add_argument("--output", default=None,
                        help="Output path for results JSON")
    parser.add_argument("--no-embeddings", action="store_true",
                        help="Use fuzzy matching instead of embeddings")
    args = parser.parse_args()

    # Resolve paths
    base_dir = os.path.dirname(SCRIPT_DIR)
    data_dir = os.path.join(base_dir, "data")

    sim_data_path = args.sim_data or os.path.join(data_dir, "sim_data.json")
    incident_path = args.incident_data or os.path.join(data_dir, "synthetic_incidents.json")
    output_path = args.output or os.path.join(
        base_dir, "outputs", "agent_results",
        f"run_{args.model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print("=" * 60)
    print("AGENTIC ITSM BENCHMARK")
    print("=" * 60)
    print(f"  Model:       {args.model}")
    print(f"  Max steps:   {args.max_steps}")
    print(f"  Rate limit:  {args.rate_limit}s")
    print(f"  Sim data:    {sim_data_path}")
    print(f"  Incidents:   {incident_path}")
    print(f"  Output:      {output_path}")
    print(f"  Embeddings:  {not args.no_embeddings}")
    print("=" * 60)

    # Load environment
    print("\n[PHASE] Loading simulated environment...")
    env = SimToolEnvironment(sim_data_path,
                             use_embeddings=not args.no_embeddings)

    # Load incidents
    print("\n[PHASE] Loading incidents...")
    incidents = load_incidents(incident_path, args.incidents)

    # Init AIDE client
    aide_client = None
    if AIDE_AVAILABLE:
        aide_client = AIDE()
        print(f"[INFO] AIDE client initialized — model: {args.model}")
    else:
        print("[WARNING] AIDE not available — running dry-run mode")

    # Run benchmark
    print("\n[PHASE] Running agent loop...")
    results = run_benchmark(
        incidents=incidents,
        env=env,
        model=args.model,
        max_steps=args.max_steps,
        rate_limit_delay=args.rate_limit,
        aide_client=aide_client,
    )

    # Save results
    print("\n[PHASE] Saving results...")
    save_results(results, output_path)

    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()