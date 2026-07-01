"""
Synthetic Incident Generation — V2 Pipeline
==============================================
Uses GPT-5.2 to generate ~1000 synthetic ITSM incidents from sampled seeds.
Each seed is transformed into a new synthetic record with all PII replaced
by realistic dummy values.

Input:  sampled_data/_sampled_seeds.json
Output: synthetic_data/_synthetic_dataset.json
        synthetic_data/_generation_progress.json (resume checkpoint)

Run on AIDE:
  python generate_synthetic.py           # Full run (resume-safe)
  python generate_synthetic.py --test    # Test with 5 records
  python generate_synthetic.py --resume  # Resume from checkpoint
"""

import os
import sys
import json
import time
import re
import traceback
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Any, Optional
from aide import AIDE


# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLED_DIR = os.path.join(BASE_DIR, 'sampled_data')
INPUT_FILE = os.path.join(SAMPLED_DIR, '_sampled_seeds.json')
CLUSTERED_DIR = os.path.join(BASE_DIR, 'clustered_data')
CLUSTERED_FILE = os.path.join(CLUSTERED_DIR, '_clustered_master.json')
SYNTHETIC_DIR = os.path.join(BASE_DIR, 'synthetic_data')
OUTPUT_FILE = os.path.join(SYNTHETIC_DIR, '_synthetic_dataset.json')
PROGRESS_FILE = os.path.join(SYNTHETIC_DIR, '_generation_progress.json')


# ============================================================
# LLM config
# ============================================================
MODEL_NAME = 'gpt-5.2'
COMPANION_SEEDS = 2       # Extra seeds from same cluster shown as examples
RATE_LIMIT_DELAY = 1.0    # Seconds between calls
MAX_RETRIES = 3
CHECKPOINT_EVERY = 50     # Save progress every N records


# ============================================================
# Generation prompt
# ============================================================
SYSTEM_PROMPT = """You are an expert ITSM (IT Service Management) synthetic data generator.
Your job is to create realistic synthetic incident records that read like REAL ServiceNow tickets written by IT professionals.

CRITICAL RULES:

0. WRITING STYLE — Write like a real IT professional, NOT like an AI:
   - short_description: Concise, specific, like a real ticket title. Examples:
     * GOOD: "Outlook keeps crashing when opening attachments over 5MB"
     * GOOD: "VPN disconnects every 10 minutes on Windows 11 laptops"
     * GOOD: "SAP transaction VA01 throws dump DBIF_RSQL_SQL_ERROR"
     * BAD: "User is experiencing an issue with their email application"
     * BAD: "A problem has been reported regarding the network"
   - description: 2-5 sentences with SPECIFIC context — who is affected, what they see, since when, what they tried. Must be SUBSTANTIALLY different from short_description (not just rephrasing it). Example:
     * "Multiple users in the Finance department (Building C, 3rd floor) are unable to open Excel attachments in Outlook since 9:15 AM today. The application freezes for ~30 seconds then crashes with 'Not Responding'. Affects Outlook 2021 (build 16.0.14326). Users have tried restarting Outlook and clearing the cache without success. Approximately 15 users impacted, blocking month-end reporting."
   - work_notes: Write like a real technician logging their work. Mix brief updates with detailed ones:
     * "Checked event viewer on user's machine - seeing repeated APPCRASH for OUTLOOK.EXE, fault module ntdll.dll. Memory dump collected."
     * "Ran sfc /scannow - found and repaired 2 corrupted files. Also cleared %localappdata%\\Microsoft\\Outlook\\RoamCache. Monitoring."
   - close_notes: Brief professional summary of resolution, not a repeat of work_notes.

1. PII REPLACEMENT — Replace ALL real identifiers with realistic DUMMY values:
   - Names: Varied realistic names ("John Smith", "Priya Sharma", "Carlos Rivera")
   - Emails: ("jsmith@company.com"), Phone: ("+1-555-0123")
   - IPs: Private ranges only ("10.x.x.x", "192.168.x.x")
   - Ticket numbers: Fake IDs ("INC0012345"). NEVER copy real incident numbers from seed.
   - Server/host names: Generic ("prod-app-srv01", "db-cluster-03")
   - Company names: Generic ("Acme Corp", "GlobalTech Solutions")
   - IMPORTANT: If the seed contains data extraction IDs, redacted strings (***), or internal codes — DO NOT copy them. Generate fresh, clean content instead.

2. REQUIRED FIELDS — Every record MUST have ALL 36 fields:

   CORE: sys_id (fake 32-char hex), number ("INC" + 7 digits), short_description, description
   CLASSIFICATION: category, subcategory, priority, severity, impact, urgency (category/subcategory/priority/assignment_group MUST match seed)
   PEOPLE: assignment_group, assigned_to, resolved_by, caller_id, opened_by, contact_type
   CONTEXT: location, department
   TIMESTAMPS: opened_at, resolved_at (AFTER opened_at), closed_at (>= resolved_at)
   RESOLUTION: state ("Closed"/"Resolved"), resolution_code, close_notes, root_cause, workaround, error_messages
   TECHNICAL: affected_ci, impacted_services (array 1-3), related_kb_articles (array 0-2)
   WORK LOG: work_notes (array 3-6 objects: {"date","type":"work_note","content"}), comments (array 1-3 objects: {"date","type":"comment","content"})
   SLA: sla_breach (bool), sla_due (ISO datetime), reassignment_count (int 0-3), escalated (bool)

3. LOGICAL CONSISTENCY — MANDATORY:
   - Priority alignment: P1→impact/urgency/severity all "1-High"; P3→all "2-Medium"; P5→all "3-Low"; P2/P4 intermediate
   - Resolution time: P1 1-4h, P2 4-24h, P3 1-3 days, P4 3-7 days, P5 1-14 days
   - sla_due = opened_at + SLA window; sla_breach = true only if resolved_at > sla_due
   - description expands short_description with WHO/WHAT/WHEN/IMPACT (not just rephrase)
   - close_notes = resolution summary (different from work_notes)
   - root_cause = specific technical cause, NOT generic ("Corrupted Outlook profile caused by failed update KB5023706", not "Software issue")
   - error_messages = realistic for the category (network errors for Network, SQL errors for Database, etc.)
   - work_notes = coherent chronological troubleshooting story leading to resolution
   - affected_ci and impacted_services must be relevant to category
   - opened_at: business hours (7am-7pm weekday) for P3-P5; P1/P2 can be any time

4. DIVERSITY — Every record must be UNIQUE:
   - Invent a completely new scenario (different root cause, different symptoms, different systems)
   - Use different names, servers, locations, departments each time
   - Vary work_notes length (some 1-line, some multi-paragraph with log excerpts)
   - Vary contact_type (P1 → Phone; P5 → Self-service; others mixed)
   - Vary reassignment_count (most 0, some 1-2, rarely 3)

5. SEED DATA HANDLING:
   - The seed provides category, subcategory, priority, and assignment_group — match these EXACTLY
   - Use the seed's scenario as INSPIRATION only — create a NEW incident, don't copy
   - IGNORE any junk/corrupt data in the seed (extraction IDs, redacted strings, garbled SLA info)
   - If seed has work_notes/resolution, use the STYLE and TECHNICAL DEPTH as a guide, not the content

Return a single JSON object (NOT an array) with ALL 36 fields.
Return ONLY the JSON object, nothing else."""


# Patterns to clean from seed data before sending to LLM
SEED_CLEAN_PATTERNS = [
    (r'(?:SGP|THA)?DATA_EXTRACTION_[A-Z0-9*]+', '[REDACTED_ID]'),
    (r'\*{3,}', '***'),
    (r'Inv\s+[A-Z0-9*_]+\s+is\s+stuck\s+in\s+SF', '[Data processing job issue]'),
    (r'correlation_id=[a-f0-9-]+', ''),
    (r'source_log:\s*[a-f0-9]+', ''),
]


def clean_seed_text(text) -> str:
    """Remove junk patterns (extraction IDs, redacted strings) from seed text."""
    if not text:
        return ''
    # Handle non-string types (lists, dicts, etc.)
    if not isinstance(text, str):
        text = str(text)
    cleaned = text
    for pattern, replacement in SEED_CLEAN_PATTERNS:
        cleaned = re.sub(pattern, replacement, cleaned)
    # Collapse multiple spaces
    cleaned = re.sub(r'\s{2,}', ' ', cleaned).strip()
    return cleaned


def build_seed_summary(seed: Dict) -> Dict:
    """Build a rich seed summary for the LLM prompt with all available context."""
    # Clean text fields to remove junk/extraction artifacts
    sd = clean_seed_text(seed.get('short_description') or '')
    desc = clean_seed_text(seed.get('description') or '')
    issue_summary = clean_seed_text(seed.get('issue_summary') or '')
    
    summary = {
        'short_description': sd[:200],
        'description': (desc or issue_summary)[:500],
        'category': seed.get('category', 'Software'),
        'subcategory': seed.get('subcategory', 'Application'),
        'priority': seed.get('priority_normalized') or seed.get('priority', 'P3-Moderate'),
        'assignment_group': seed.get('assignment_group', 'Service Desk'),
        'impact': seed.get('impact', '2-Medium'),
        'urgency': seed.get('urgency', '2-Medium'),
    }
    
    # Include work notes from activities (cleaned)
    activities = seed.get('activities', [])
    if activities:
        wn = [clean_seed_text(a.get('content', ''))[:300] for a in activities 
              if a.get('type') == 'work_notes' and a.get('content')]
        wn = [w for w in wn if w and len(w) > 10]  # Filter out empty/tiny notes
        if wn:
            summary['example_work_notes'] = wn[:5]
    
    # Include resolution/close_notes context (cleaned)
    resolution = clean_seed_text(seed.get('resolution') or seed.get('key_actions_taken') or '')
    if resolution and len(resolution) > 10:
        summary['resolution_context'] = resolution[:400]
    
    # Include comments (user-facing) from activities
    if activities:
        cm = [clean_seed_text(a.get('content', ''))[:300] for a in activities
              if a.get('type') == 'comments' and a.get('content')]
        cm = [c for c in cm if c and len(c) > 10]
        if cm:
            summary['example_comments'] = cm[:3]
    
    # Include affected_ci and impacted_services
    if seed.get('affected_ci'):
        summary['affected_ci'] = seed['affected_ci']
    if seed.get('impacted_services'):
        services = seed['impacted_services']
        if isinstance(services, list):
            summary['impacted_services'] = services[:3]
        elif isinstance(services, str):
            summary['impacted_services'] = [services]
    
    # Issue summary (cleaned, only if description is weak)
    if issue_summary and len(issue_summary) > 30 and len(desc) < 20:
        summary['issue_summary'] = issue_summary[:300]
    
    # Key actions taken (cleaned)
    ka = clean_seed_text(seed.get('key_actions_taken') or '')
    if ka and len(ka) > 10:
        summary['key_actions_taken'] = ka[:300]
    
    # State and error messages (if available)
    if seed.get('state'):
        summary['state'] = seed['state']
    err = clean_seed_text(seed.get('error_messages') or '')
    if err and len(err) > 5:
        summary['error_messages'] = err[:200]
    
    return summary


def extract_json_from_response(content: str) -> List[Dict]:
    """Extract JSON array from LLM response, handling various formats."""
    if not content:
        return []
    
    content = content.strip()
    
    # Try direct parse
    try:
        result = json.loads(content)
        if isinstance(result, list):
            return result
        if isinstance(result, dict):
            return [result]
    except json.JSONDecodeError:
        pass
    
    # Try extracting from markdown code block
    patterns = [
        r'```json\s*(.*?)\s*```',
        r'```\s*(.*?)\s*```',
        r'\[\s*\{.*\}\s*\]',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, content, re.DOTALL)
        if match:
            try:
                result = json.loads(match.group(1) if '```' in pattern else match.group(0))
                if isinstance(result, list):
                    return result
                if isinstance(result, dict):
                    return [result]
            except (json.JSONDecodeError, IndexError):
                continue
    
    return []


def extract_content(response) -> Optional[str]:
    """Extract text content from AIDE LLM response."""
    # If response is a JSON string, parse it first
    if isinstance(response, str):
        try:
            response = json.loads(response)
        except json.JSONDecodeError:
            return response

    if isinstance(response, dict):
        if 'choices' in response:
            choices = response.get('choices', [])
            if isinstance(choices, list) and len(choices) > 0:
                first = choices[0]
                if isinstance(first, dict):
                    if 'message' in first:
                        msg = first['message']
                        if isinstance(msg, dict):
                            return msg.get('content')
                    elif 'text' in first:
                        return first['text']
        if 'content' in response:
            return response['content']
        if 'text' in response:
            return response['text']

    return None


# Priority ↔ Impact/Urgency consistency map
PRIORITY_CONSISTENCY = {
    'P1-Critical': {'impact': '1-High', 'urgency': '1-High'},
    'P2-High':     {'impact': '1-High', 'urgency': '2-Medium'},
    'P3-Moderate': {'impact': '2-Medium', 'urgency': '2-Medium'},
    'P4-Low':      {'impact': '3-Low', 'urgency': '2-Medium'},
    'P5-Planning': {'impact': '3-Low', 'urgency': '3-Low'},
}

VALID_PRIORITIES = {'P1-Critical', 'P2-High', 'P3-Moderate', 'P4-Low', 'P5-Planning'}
VALID_IMPACTS = {'1-High', '2-Medium', '3-Low'}
VALID_URGENCIES = {'1-High', '2-Medium', '3-Low'}
VALID_SEVERITIES = {'1-High', '2-Medium', '3-Low'}
VALID_STATES = {'Closed', 'Resolved'}
VALID_CONTACT_TYPES = {'Phone', 'Email', 'Self-service', 'Chat', 'Walk-in'}
VALID_RESOLUTION_CODES = {
    'Solved (Permanently)', 'Solved (Work Around)',
    'Solved (Duplicate)', 'Not Solved (Not Reproducible)'
}
PRIORITY_SEVERITY = {
    'P1-Critical': '1-High', 'P2-High': '1-High',
    'P3-Moderate': '2-Medium', 'P4-Low': '3-Low', 'P5-Planning': '3-Low',
}


def validate_synthetic_record(record: Dict, idx: int, seed: Dict = None) -> Dict:
    """Validate, enforce consistency, and clean a synthetic record."""
    
    # --- Required string fields ---
    if not record.get('short_description'):
        record['short_description'] = (seed or {}).get('short_description') or 'IT service issue'
    if not record.get('description'):
        record['description'] = f"User reported: {record['short_description']}"
    if not record.get('number'):
        record['number'] = f'INC{1000000 + idx:07d}'
    if not record.get('sys_id'):
        import hashlib
        record['sys_id'] = hashlib.md5(f"synthetic_{idx}".encode()).hexdigest()
    
    # --- Category/subcategory/assignment_group: preserve from seed ---
    if seed:
        for field in ['category', 'subcategory', 'assignment_group']:
            if not record.get(field) or record.get(field) == 'Unknown':
                record[field] = seed.get(field, record.get(field, 'Unknown'))
    
    if not record.get('category'):
        record['category'] = 'Software'
    if not record.get('subcategory'):
        record['subcategory'] = 'Application'
    if not record.get('assignment_group'):
        record['assignment_group'] = 'Service Desk'
    
    # --- Priority: must be valid, enforce from seed ---
    priority = record.get('priority', '')
    if priority not in VALID_PRIORITIES:
        priority = (seed or {}).get('priority_normalized') or (seed or {}).get('priority', 'P3-Moderate')
        if priority not in VALID_PRIORITIES:
            priority = 'P3-Moderate'
        record['priority'] = priority
    
    # --- Impact/Urgency: enforce consistency with priority ---
    defaults = PRIORITY_CONSISTENCY.get(record['priority'], PRIORITY_CONSISTENCY['P3-Moderate'])
    
    if record.get('impact') not in VALID_IMPACTS:
        record['impact'] = defaults['impact']
    if record.get('urgency') not in VALID_URGENCIES:
        record['urgency'] = defaults['urgency']
    
    # --- State ---
    if record.get('state') not in VALID_STATES:
        record['state'] = 'Resolved'
    
    # --- Contact type ---
    if record.get('contact_type') not in VALID_CONTACT_TYPES:
        record['contact_type'] = 'Self-service'
    
    # --- Resolution code ---
    if record.get('resolution_code') not in VALID_RESOLUTION_CODES:
        record['resolution_code'] = 'Solved (Permanently)'
    
    # --- Arrays ---
    if not isinstance(record.get('work_notes'), list) or len(record.get('work_notes', [])) == 0:
        wn = record.get('work_notes', '')
        record['work_notes'] = [str(wn)] if wn else ['Investigation initiated.', 'Issue identified and resolved.']
    
    if not isinstance(record.get('impacted_services'), list) or len(record.get('impacted_services', [])) == 0:
        svc = record.get('impacted_services', '')
        record['impacted_services'] = [str(svc)] if svc else ['IT Services']
    
    # --- Timestamps: ensure resolved_at > opened_at ---
    if not record.get('opened_at'):
        record['opened_at'] = '2024-06-15T09:00:00Z'
    if not record.get('resolved_at'):
        record['resolved_at'] = '2024-06-15T17:00:00Z'
    if not record.get('closed_at'):
        record['closed_at'] = record['resolved_at']
    
    # --- Close notes ---
    if not record.get('close_notes'):
        record['close_notes'] = f"Issue resolved. {record['short_description']} has been addressed."
    
    # --- Severity ---
    if record.get('severity') not in VALID_SEVERITIES:
        record['severity'] = PRIORITY_SEVERITY.get(record['priority'], '2-Medium')
    
    # --- People ---
    if not record.get('caller_id'):
        record['caller_id'] = 'End User'
    if not record.get('assigned_to'):
        record['assigned_to'] = 'Support Technician'
    if not record.get('resolved_by'):
        record['resolved_by'] = record.get('assigned_to', 'Support Technician')
    if not record.get('opened_by'):
        record['opened_by'] = record.get('caller_id', 'End User')
    
    # --- Organizational ---
    if not record.get('location'):
        record['location'] = 'Main Office'
    if not record.get('department'):
        record['department'] = 'IT'
    
    # --- Technical context ---
    if not record.get('affected_ci'):
        record['affected_ci'] = 'IT Infrastructure'
    if not record.get('root_cause'):
        record['root_cause'] = ''
    if not record.get('workaround'):
        record['workaround'] = 'None - permanent fix applied'
    if not record.get('error_messages'):
        record['error_messages'] = ''
    
    # --- Comments (user-facing) ---
    if not isinstance(record.get('comments'), list):
        record['comments'] = []
    
    # --- KB articles ---
    if not isinstance(record.get('related_kb_articles'), list):
        record['related_kb_articles'] = []
    
    # --- SLA & Escalation ---
    if not isinstance(record.get('sla_breach'), bool):
        record['sla_breach'] = False
    if not record.get('sla_due'):
        record['sla_due'] = record.get('resolved_at', '2024-06-15T17:00:00Z')
    if not isinstance(record.get('reassignment_count'), int):
        record['reassignment_count'] = 0
    if not isinstance(record.get('escalated'), bool):
        record['escalated'] = record.get('reassignment_count', 0) > 0
    
    # --- Metadata ---
    record['synthetic'] = True
    record['generation_index'] = idx
    record['generated_at'] = datetime.now().isoformat()
    
    return record


def get_companion_seeds(primary_seed: Dict, all_seeds: List[Dict], cluster_index: Dict[int, List[Dict]]) -> List[Dict]:
    """
    Find 1-2 companion seeds from the same cluster to use as additional examples.
    Companions are different records that share the cluster with the primary seed.
    """
    cid = primary_seed.get('cluster_id', -1)
    cluster_seeds = cluster_index.get(cid, [])
    
    primary_sid = primary_seed.get('sys_id', '')
    companions = [s for s in cluster_seeds if s.get('sys_id', '') != primary_sid]
    
    # Pick up to COMPANION_SEEDS companions (random for variety)
    import random
    if len(companions) > COMPANION_SEEDS:
        companions = random.sample(companions, COMPANION_SEEDS)
    
    return companions


def generate_one(aide_client, primary_seed: Dict, companions: List[Dict], record_idx: int) -> Dict:
    """
    Generate 1 synthetic record.
    Input: 1 primary seed + 1-2 companion seeds as examples.
    Output: 1 synthetic record.
    """
    primary_summary = build_seed_summary(primary_seed)
    companion_summaries = [build_seed_summary(c) for c in companions]
    
    user_msg = (
        f"Generate exactly 1 synthetic ITSM incident record with ALL 36 required fields.\n\n"
        f"IMPORTANT REQUIREMENTS:\n"
        f"1. The work_notes field MUST contain 3-6 detailed, timestamped entries that tell a "
        f"realistic troubleshooting story. Each note must be different and show investigation progression. "
        f"DO NOT use generic phrases like 'Investigation initiated' or 'Issue resolved'. "
        f"Include specific technical details, error messages, commands run, and configuration changes.\n"
        f"2. Create a UNIQUE scenario — invent a specific, believable situation different from the seed. "
        f"Same category/subcategory/priority, but a DIFFERENT root cause, different affected system, "
        f"different symptoms, different resolution path.\n"
        f"3. ALL fields must be internally consistent — description must match short_description, "
        f"close_notes must describe the actual fix, timestamps must be chronologically ordered.\n\n"
        f"PRIMARY seed (base your record on this category/priority, but create a NEW scenario):\n"
        f"{json.dumps(primary_summary, indent=2, ensure_ascii=False)}\n\n"
    )
    if companion_summaries:
        user_msg += (
            f"Additional example seeds from the same cluster (use for inspiration on scenario variety, "
            f"but generate a DIFFERENT incident from all of these):\n"
            f"{json.dumps(companion_summaries, indent=2, ensure_ascii=False)}\n\n"
        )
    user_msg += f"Variation index: {record_idx} (use this to vary scenario, names, systems, root cause, and writing style)."
    
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "text", "text": user_msg}]}
    ]
    
    for attempt in range(MAX_RETRIES):
        try:
            if attempt > 0:
                time.sleep(RATE_LIMIT_DELAY * (2 ** attempt))
            
            response = aide_client.call_llm(
                model=MODEL_NAME,
                payload={
                    "messages": messages,
                    "temperature": 0.85,
                    "max_completion_tokens": 4096
                }
            )
            
            content = extract_content(response)
            
            if not content:
                print(f"EMPTY (attempt {attempt+1})", end=' ')
                continue
            
            # Try to parse as single object first, then as array
            content = content.strip()
            if content.startswith('```'):
                lines = content.split('\n')
                content = '\n'.join(lines[1:])
                if content.endswith('```'):
                    content = content[:-3]
                content = content.strip()
            
            try:
                parsed = json.loads(content)
                if isinstance(parsed, dict):
                    # Reject error responses that look like {"error": "..."}
                    if 'error' in parsed and 'short_description' not in parsed:
                        print(f"API_ERROR (attempt {attempt+1}): {str(parsed.get('error', ''))[:150]}", end=' ')
                        continue
                    if 'short_description' in parsed:
                        return parsed
                    print(f"MISSING_FIELDS (attempt {attempt+1}) keys={list(parsed.keys())[:10]} content={str(content)[:300]}", end=' ')
                    continue
                elif isinstance(parsed, list) and len(parsed) > 0:
                    item = parsed[0]
                    if isinstance(item, dict) and 'short_description' in item:
                        return item
            except json.JSONDecodeError:
                # Try to find JSON object in response
                match = re.search(r'\{[\s\S]+\}', content)
                if match:
                    try:
                        obj = json.loads(match.group())
                        if isinstance(obj, dict) and 'short_description' in obj and 'error' not in obj:
                            return obj
                    except json.JSONDecodeError:
                        pass
            
            print(f"PARSE_FAIL (attempt {attempt+1})", end=' ')
            
        except Exception as e:
            err_str = str(e)
            print(f"ERROR (attempt {attempt+1}): {err_str[:200]}", end=' ')
            if '400' in err_str:
                # Log full error for debugging
                print(f"\n    [400 DEBUG] Full error: {err_str[:500]}")
                print(f"    [400 DEBUG] Prompt length: system={len(SYSTEM_PROMPT)} user={len(user_msg)} chars")
    
    # Fallback
    return {
        'short_description': (primary_seed.get('short_description') or 'IT Issue'),
        'description': 'Synthetic record - generation failed, placeholder.',
        'category': primary_seed.get('category', 'Software'),
        'subcategory': primary_seed.get('subcategory', 'Application'),
        'priority': primary_seed.get('priority_normalized') or primary_seed.get('priority', 'P3-Moderate'),
        'assignment_group': primary_seed.get('assignment_group', 'Service Desk'),
        'impact': primary_seed.get('impact', '2-Medium'),
        'urgency': primary_seed.get('urgency', '2-Medium'),
        'state': 'Resolved',
        'contact_type': 'Self-service',
        'resolution_code': 'Solved (Permanently)',
        'work_notes': ['Placeholder record.'],
        'impacted_services': ['IT Services'],
        'synthetic': True,
        'generation_status': 'fallback',
    }


def save_progress(records: List[Dict], batch_num: int, total_batches: int):
    """Save checkpoint."""
    progress = {
        'last_batch': batch_num,
        'total_batches': total_batches,
        'records_generated': len(records),
        'saved_at': datetime.now().isoformat(),
        'records': records
    }
    with open(PROGRESS_FILE, 'w', encoding='utf-8') as f:
        json.dump(progress, f, indent=2, ensure_ascii=False)


def load_progress():
    """Load checkpoint if exists."""
    if not os.path.exists(PROGRESS_FILE):
        return 0, []
    try:
        with open(PROGRESS_FILE, 'r', encoding='utf-8') as f:
            progress = json.load(f)
        return progress.get('last_batch', 0), progress.get('records', [])
    except:
        return 0, []


def run(test_mode=False, resume=False):
    """Main generation run."""
    print("=" * 70)
    print("SYNTHETIC GENERATION — V2 Pipeline")
    print("=" * 70)
    
    if not os.path.exists(INPUT_FILE):
        print(f"ERROR: {INPUT_FILE} not found. Run stratified_sampler.py first.")
        return
    
    print(f"Loading: {INPUT_FILE}")
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    seeds = data.get('records', [])
    print(f"Total seeds: {len(seeds)}")
    
    # Build cluster index from seeds (for finding companions)
    cluster_index = defaultdict(list)
    for s in seeds:
        cid = s.get('cluster_id', -1)
        cluster_index[cid].append(s)
    print(f"Clusters in seeds: {len(cluster_index)}")
    
    if test_mode:
        seeds = seeds[:5]
        print(f"TEST MODE: using first 5 seeds")
    
    total = len(seeds)
    print(f"Records to generate: {total} (1 per seed, with {COMPANION_SEEDS} companion seeds as context)")
    print(f"Model: {MODEL_NAME}")
    print(f"Estimated time: ~{total * 5 / 60:.0f} minutes")
    
    # Resume
    start_idx = 0
    all_results = []
    
    if resume:
        start_idx, all_results = load_progress()
        if start_idx > 0:
            print(f"RESUMING from record {start_idx} ({len(all_results)} records done)")
        else:
            print("No checkpoint found, starting from beginning")
    
    print("=" * 70)
    
    os.makedirs(SYNTHETIC_DIR, exist_ok=True)
    aide_client = AIDE()
    
    stats = {'success': 0, 'fallback': 0}
    
    for idx in range(start_idx, total):
        seed = seeds[idx]
        record_num = idx + 1
        
        cat = seed.get('category', '?')
        pri = seed.get('priority_normalized') or seed.get('priority', '?')
        print(f"  [{record_num}/{total}] {cat} / {pri}...", end=' ')
        
        # Get companion seeds from same cluster
        companions = get_companion_seeds(seed, seeds, cluster_index)
        
        # Generate 1 record
        rec = generate_one(aide_client, seed, companions, idx)
        
        # Validate
        rec = validate_synthetic_record(rec, idx, seed=seed)
        
        # Track provenance
        rec['seed_sys_id'] = seed.get('seed_sys_id') or seed.get('sys_id', 'unknown')
        rec['source_customer'] = seed.get('customer', 'unknown')
        rec['source_cluster_id'] = seed.get('cluster_id', -1)
        # Also store companion sys_ids
        rec['companion_seed_sys_ids'] = [c.get('sys_id', '') for c in companions]
        
        if rec.get('generation_status') == 'fallback':
            stats['fallback'] += 1
            print(f"FALLBACK")
        else:
            stats['success'] += 1
            print(f"OK")
        
        all_results.append(rec)
        
        # Checkpoint
        if record_num % CHECKPOINT_EVERY == 0:
            save_progress(all_results, record_num, total)
            print(f"  --- Checkpoint: {len(all_results)} records saved ---")
        
        time.sleep(RATE_LIMIT_DELAY)
    
    # Save final output
    print(f"\nSaving {len(all_results)} synthetic records...")
    
    output_data = {
        'generation_date': datetime.now().isoformat(),
        'model': MODEL_NAME,
        'source_seeds': len(seeds),
        'total_generated': len(all_results),
        'stats': stats,
        'records': all_results
    }
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    print(f"  Output: {OUTPUT_FILE}")
    
    # Summary
    print("\n" + "=" * 70)
    print("GENERATION COMPLETE")
    print("=" * 70)
    print(f"Total generated: {len(all_results)}")
    print(f"  Success: {stats['success']}")
    print(f"  Fallback: {stats['fallback']}")
    
    from collections import Counter
    cat_dist = Counter(r.get('category', '?') for r in all_results)
    pri_dist = Counter(r.get('priority', '?') for r in all_results)
    
    print(f"\nCategory distribution:")
    for cat, count in cat_dist.most_common(10):
        print(f"  {cat}: {count} ({100*count/len(all_results):.1f}%)")
    
    print(f"\nPriority distribution:")
    for pri, count in pri_dist.most_common():
        print(f"  {pri}: {count} ({100*count/len(all_results):.1f}%)")
    
    # Customer provenance
    cust_dist = Counter(r.get('source_customer', '?') for r in all_results)
    print(f"\nSource customers represented: {len(cust_dist)}")
    for cust, count in cust_dist.most_common(10):
        print(f"  {cust}: {count} ({100*count/len(all_results):.1f}%)")
    
    # Sys ID uniqueness check
    syn_sys_ids = [r.get('sys_id', '') for r in all_results]
    unique_ids = len(set(sid for sid in syn_sys_ids if sid))
    print(f"\nSys ID uniqueness: {unique_ids}/{len(all_results)}")
    
    # Seed traceability
    seed_ids = [r.get('seed_sys_id', '') for r in all_results]
    unique_seeds_used = len(set(sid for sid in seed_ids if sid and sid != 'unknown'))
    print(f"Unique seed records used: {unique_seeds_used}")
    
    print(f"\nOutput: {SYNTHETIC_DIR}")
    print("=" * 70)


if __name__ == '__main__':
    test = '--test' in sys.argv
    resume = '--resume' in sys.argv
    run(test_mode=test, resume=resume)
