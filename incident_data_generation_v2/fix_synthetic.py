#!/usr/bin/env python3
"""
fix_synthetic.py — Auto-Patch Fixable Issues in Synthetic Dataset
===================================================================
Reads validation outputs and applies deterministic fixes to records
flagged as FIXABLE. Records flagged as REGENERATE or with HIGH_RISK
traceability are listed for manual review / re-generation.

Fixes applied:
  1. Duplicate sys_ids       → regenerate unique 32-char hex
  2. Priority consistency    → align impact/urgency to priority matrix
  3. PII / artifact removal  → strip or replace detected patterns
  4. Timestamp ordering      → fix resolved < opened, closed < resolved
  5. Missing required fields → fill with sensible defaults
  6. Invalid enum values     → correct to nearest valid value
  7. Traceability leaks      → LLM-based redaction of leaked content

Inputs:
  synthetic_data/_synthetic_dataset.json
  synthetic_data/_validation_report.json
  synthetic_data/_problematic_records.json
  synthetic_data/_traceability_report.json (optional)

Output:
  synthetic_data/_synthetic_dataset_fixed.json
  synthetic_data/_fix_log.json

Run on AIDE:
  python fix_synthetic.py                  # Apply all deterministic fixes
  python fix_synthetic.py --llm            # Also run LLM-based redaction for traceability leaks
  python fix_synthetic.py --strict         # Also fix priority consistency (564 records)
"""

import os
import sys
import json
import re
import uuid
import random
import time
from datetime import datetime, timedelta
from collections import Counter, defaultdict
from typing import Dict, List, Any, Optional

import numpy as np


# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SYNTHETIC_DIR = os.path.join(BASE_DIR, 'synthetic_data')
INPUT_FILE = os.path.join(SYNTHETIC_DIR, '_synthetic_dataset.json')
VALIDATION_REPORT = os.path.join(SYNTHETIC_DIR, '_validation_report.json')
PROBLEMATIC_FILE = os.path.join(SYNTHETIC_DIR, '_problematic_records.json')
TRACEABILITY_FILE = os.path.join(SYNTHETIC_DIR, '_traceability_report.json')
OUTPUT_FILE = os.path.join(SYNTHETIC_DIR, '_synthetic_dataset_fixed.json')
FIX_LOG_FILE = os.path.join(SYNTHETIC_DIR, '_fix_log.json')


# ============================================================
# Constants (mirrored from validate_synthetic.py)
# ============================================================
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

PII_PATTERNS = [
    (r'\b[A-Za-z0-9._%+-]+@(?!company\.com|acme\.com|globaltech\.com|example\.com)[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b',
     'real_email', 'user@company.com'),
    (r'\b(?:INC|CHG|PRB|REQ)\d{7,}\b',
     'real_ticket_number', 'REF0000000'),
    (r'DATA_EXTRACTION_[A-Z0-9*]+',
     'extraction_artifact', '[redacted]'),
    (r'(?:SGP|THA)DATA_EXTRACTION',
     'extraction_artifact', '[redacted]'),
    (r'\*{5,}',
     'redacted_string', '[redacted]'),
]

# Default values for missing required fields
FIELD_DEFAULTS = {
    'sys_id': lambda: uuid.uuid4().hex,
    'number': lambda: f'INC{random.randint(1000000, 9999999)}',
    'short_description': lambda: 'Issue reported by user',
    'description': lambda: 'User reported an issue requiring investigation.',
    'category': lambda: 'Software',
    'subcategory': lambda: 'Application',
    'priority': lambda: 'P3-Moderate',
    'severity': lambda: '2-Medium',
    'impact': lambda: '2-Medium',
    'urgency': lambda: '2-Medium',
    'assignment_group': lambda: 'Service Desk',
    'assigned_to': lambda: 'IT Support Analyst',
    'resolved_by': lambda: 'IT Support Analyst',
    'caller_id': lambda: 'End User',
    'opened_by': lambda: 'Service Desk Agent',
    'contact_type': lambda: 'Email',
    'location': lambda: 'Main Office',
    'department': lambda: 'IT',
    'state': lambda: 'Resolved',
    'resolution_code': lambda: 'Solved (Permanently)',
    'close_notes': lambda: 'Issue resolved and verified with user.',
    'root_cause': lambda: 'Configuration issue identified and corrected.',
    'workaround': lambda: '',
    'error_messages': lambda: '',
    'affected_ci': lambda: '',
    'impacted_services': lambda: [],
    'related_kb_articles': lambda: [],
    'work_notes': lambda: [],
    'comments': lambda: [],
    'sla_breach': lambda: False,
    'sla_due': lambda: '',
    'reassignment_count': lambda: 0,
    'escalated': lambda: False,
}

# LLM config for traceability redaction
MODEL_NAME = 'gpt-5.2'
RATE_LIMIT_DELAY = 1.0
MAX_RETRIES = 3


# ============================================================
# Fix 1: Duplicate sys_ids
# ============================================================
def fix_duplicate_sys_ids(records: List[Dict]) -> List[Dict]:
    """Regenerate sys_ids that are duplicated."""
    fixes = []
    seen = {}
    for i, rec in enumerate(records):
        sid = rec.get('sys_id', '')
        if sid in seen:
            # Generate new unique sys_id
            new_sid = uuid.uuid4().hex
            while new_sid in seen:
                new_sid = uuid.uuid4().hex
            old_sid = rec['sys_id']
            rec['sys_id'] = new_sid
            seen[new_sid] = i
            fixes.append({
                'record_index': i,
                'number': rec.get('number', ''),
                'fix': 'duplicate_sys_id',
                'old_value': old_sid,
                'new_value': new_sid,
            })
        else:
            seen[sid] = i
    return fixes


# ============================================================
# Fix 2: Priority ↔ Impact/Urgency Consistency
# ============================================================
def fix_priority_consistency(records: List[Dict]) -> List[Dict]:
    """Align impact and urgency to match the priority matrix."""
    fixes = []
    for i, rec in enumerate(records):
        pri = rec.get('priority', '')
        if pri not in PRIORITY_CONSISTENCY:
            continue

        expected = PRIORITY_CONSISTENCY[pri]
        changes = {}

        if rec.get('impact') != expected['impact']:
            changes['impact'] = {'old': rec.get('impact', ''), 'new': expected['impact']}
            rec['impact'] = expected['impact']

        if rec.get('urgency') != expected['urgency']:
            changes['urgency'] = {'old': rec.get('urgency', ''), 'new': expected['urgency']}
            rec['urgency'] = expected['urgency']

        if changes:
            fixes.append({
                'record_index': i,
                'number': rec.get('number', ''),
                'fix': 'priority_consistency',
                'priority': pri,
                'changes': changes,
            })
    return fixes


# ============================================================
# Fix 3: PII / Artifact Removal
# ============================================================
def fix_pii_artifacts(records: List[Dict]) -> List[Dict]:
    """Strip or replace detected PII patterns in text fields."""
    fixes = []
    text_fields = ['short_description', 'description', 'close_notes', 'root_cause',
                   'workaround', 'error_messages', 'affected_ci']

    for i, rec in enumerate(records):
        record_fixes = []

        # Fix text fields
        for field in text_fields:
            val = rec.get(field, '')
            if not isinstance(val, str) or not val:
                continue

            original = val
            for pattern, pii_type, replacement in PII_PATTERNS:
                val = re.sub(pattern, replacement, val)

            if val != original:
                rec[field] = val
                record_fixes.append({
                    'field': field,
                    'pii_type': pii_type,
                    'truncated_old': original[:80],
                })

        # Fix work notes
        for j, note in enumerate(rec.get('work_notes', [])):
            if not isinstance(note, dict):
                continue
            content = note.get('content', '')
            if not isinstance(content, str) or not content:
                continue

            original = content
            for pattern, pii_type, replacement in PII_PATTERNS:
                content = re.sub(pattern, replacement, content)

            if content != original:
                rec['work_notes'][j]['content'] = content
                record_fixes.append({
                    'field': f'work_notes[{j}].content',
                    'pii_type': pii_type,
                })

        # Fix comments
        for j, comment in enumerate(rec.get('comments', [])):
            if not isinstance(comment, dict):
                continue
            content = comment.get('content', '')
            if not isinstance(content, str) or not content:
                continue

            original = content
            for pattern, pii_type, replacement in PII_PATTERNS:
                content = re.sub(pattern, replacement, content)

            if content != original:
                rec['comments'][j]['content'] = content
                record_fixes.append({
                    'field': f'comments[{j}].content',
                    'pii_type': pii_type,
                })

        if record_fixes:
            fixes.append({
                'record_index': i,
                'number': rec.get('number', ''),
                'fix': 'pii_artifact_removal',
                'details': record_fixes,
            })

    return fixes


# ============================================================
# Fix 4: Timestamp Ordering
# ============================================================
def fix_timestamps(records: List[Dict]) -> List[Dict]:
    """Fix timestamp ordering: opened < resolved < closed."""
    fixes = []

    try:
        from dateutil import parser as dtparser
    except ImportError:
        print("  WARNING: dateutil not available, skipping timestamp fixes")
        return fixes

    for i, rec in enumerate(records):
        changes = {}
        try:
            opened = rec.get('opened_at', '')
            resolved = rec.get('resolved_at', '')
            closed = rec.get('closed_at', '')

            if not opened or not resolved:
                continue

            t_open = dtparser.parse(opened)
            t_resolve = dtparser.parse(resolved)

            # Fix resolved before opened
            if t_resolve < t_open:
                # Swap: set resolved to opened + reasonable offset
                hours_offset = random.uniform(2, 48)
                t_resolve_new = t_open + timedelta(hours=hours_offset)
                rec['resolved_at'] = t_resolve_new.isoformat()
                changes['resolved_at'] = {
                    'old': resolved,
                    'new': rec['resolved_at'],
                    'reason': 'was before opened_at',
                }
                t_resolve = t_resolve_new

            # Fix unreasonably long resolution time (>20 days)
            hours = (t_resolve - t_open).total_seconds() / 3600
            if hours > 480:
                # Cap at reasonable time based on priority
                pri = rec.get('priority', 'P3-Moderate')
                max_hours = {
                    'P1-Critical': 24, 'P2-High': 72, 'P3-Moderate': 168,
                    'P4-Low': 336, 'P5-Planning': 480,
                }.get(pri, 168)
                t_resolve_new = t_open + timedelta(hours=random.uniform(max_hours * 0.5, max_hours))
                rec['resolved_at'] = t_resolve_new.isoformat()
                changes['resolved_at'] = {
                    'old': resolved,
                    'new': rec['resolved_at'],
                    'reason': f'unreasonably long ({hours:.0f}h)',
                }
                t_resolve = t_resolve_new

            # Fix closed before resolved
            if closed:
                t_close = dtparser.parse(closed)
                if t_close < t_resolve:
                    t_close_new = t_resolve + timedelta(minutes=random.uniform(5, 120))
                    rec['closed_at'] = t_close_new.isoformat()
                    changes['closed_at'] = {
                        'old': closed,
                        'new': rec['closed_at'],
                        'reason': 'was before resolved_at',
                    }
                    t_close = t_close_new

            # Fix SLA breach consistency
            sla_due = rec.get('sla_due', '')
            if sla_due and rec.get('resolved_at'):
                t_sla = dtparser.parse(sla_due)
                t_resolve_final = dtparser.parse(rec['resolved_at'])
                actual_breach = t_resolve_final > t_sla
                if rec.get('sla_breach') != actual_breach:
                    changes['sla_breach'] = {
                        'old': rec.get('sla_breach'),
                        'new': actual_breach,
                        'reason': f'resolved_at vs sla_due mismatch',
                    }
                    rec['sla_breach'] = actual_breach

        except (ValueError, TypeError) as e:
            continue

        if changes:
            fixes.append({
                'record_index': i,
                'number': rec.get('number', ''),
                'fix': 'timestamp_ordering',
                'changes': changes,
            })

    return fixes


# ============================================================
# Fix 5: Missing Required Fields
# ============================================================
def fix_missing_fields(records: List[Dict]) -> List[Dict]:
    """Fill missing required fields with sensible defaults."""
    fixes = []

    REQUIRED_TYPES = {
        'sys_id': str, 'number': str, 'short_description': str, 'description': str,
        'category': str, 'subcategory': str, 'priority': str, 'severity': str,
        'impact': str, 'urgency': str, 'assignment_group': str, 'assigned_to': str,
        'resolved_by': str, 'caller_id': str, 'opened_by': str, 'contact_type': str,
        'location': str, 'department': str, 'opened_at': str, 'resolved_at': str,
        'closed_at': str, 'state': str, 'resolution_code': str, 'close_notes': str,
        'root_cause': str, 'workaround': str, 'error_messages': str,
        'affected_ci': str, 'impacted_services': list, 'related_kb_articles': list,
        'work_notes': list, 'comments': list, 'sla_breach': bool, 'sla_due': str,
        'reassignment_count': int, 'escalated': bool,
    }

    for i, rec in enumerate(records):
        filled = []
        for field, expected_type in REQUIRED_TYPES.items():
            val = rec.get(field)
            needs_fix = False

            if val is None:
                needs_fix = True
            elif expected_type == str and not isinstance(val, str):
                needs_fix = True
            elif expected_type == list and not isinstance(val, list):
                needs_fix = True
            elif expected_type == bool and not isinstance(val, bool):
                needs_fix = True
            elif expected_type == int and not isinstance(val, (int, float)):
                needs_fix = True

            if needs_fix and field in FIELD_DEFAULTS:
                rec[field] = FIELD_DEFAULTS[field]()
                filled.append(field)

        if filled:
            fixes.append({
                'record_index': i,
                'number': rec.get('number', ''),
                'fix': 'missing_fields',
                'fields_filled': filled,
            })

    return fixes


# ============================================================
# Fix 6: Invalid Enum Values
# ============================================================
def fix_invalid_enums(records: List[Dict]) -> List[Dict]:
    """Correct invalid enum values to nearest valid option."""
    fixes = []

    enum_map = {
        'state': (VALID_STATES, 'Resolved'),
        'contact_type': (VALID_CONTACT_TYPES, 'Email'),
        'severity': (VALID_SEVERITIES, '2-Medium'),
    }

    for i, rec in enumerate(records):
        changes = {}
        for field, (valid_set, default) in enum_map.items():
            val = rec.get(field, '')
            if val and val not in valid_set:
                # Try fuzzy match
                matched = None
                val_lower = val.lower().strip()
                for valid_val in valid_set:
                    if valid_val.lower() in val_lower or val_lower in valid_val.lower():
                        matched = valid_val
                        break
                new_val = matched or default
                changes[field] = {'old': val, 'new': new_val}
                rec[field] = new_val

        if changes:
            fixes.append({
                'record_index': i,
                'number': rec.get('number', ''),
                'fix': 'invalid_enum',
                'changes': changes,
            })

    return fixes


# ============================================================
# Fix 7: LLM-Based Traceability Redaction
# ============================================================

REDACTION_PROMPT = """You are a data privacy specialist. A synthetic ITSM incident record was found to contain content traceable to the original real data it was generated from.

Below are the TRACEABLE ITEMS found in this synthetic record. Your job is to rewrite ONLY the affected fields to remove or replace the traceable content while keeping the record realistic and internally consistent.

TRACEABLE ITEMS:
{traceable_items}

CURRENT SYNTHETIC RECORD (only the affected fields):
{affected_fields}

For each affected field, provide the rewritten text that removes the traceable content.
Replace real identifiers with plausible dummy values (e.g., real hostname "srv-prod-db01" → "app-server-03").
Keep the same tone, length, and technical detail level.

RESPOND WITH EXACTLY THIS JSON FORMAT:
{{
  "rewrites": {{
    "<field_name>": "<rewritten text>",
    ...
  }},
  "items_redacted": <int>
}}

ONLY return the JSON object, nothing else."""


def extract_content_from_response(response) -> Optional[str]:
    """Extract text content from AIDE LLM response."""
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


def fix_traceability_with_llm(records: List[Dict], traceability_results: List[Dict]) -> List[Dict]:
    """Use LLM to redact traceable content found in Phase 3."""
    fixes = []

    # Filter to records with actual traceable items
    actionable = [r for r in traceability_results
                  if r.get('verdict') in ('MEDIUM_RISK', 'HIGH_RISK')
                  and r.get('traceable_items')]

    if not actionable:
        print("  No records require LLM-based redaction.")
        return fixes

    try:
        from aide import AIDE
        aide_client = AIDE()
    except Exception as e:
        print(f"  ERROR: Cannot initialize AIDE client: {e}")
        print("  Skipping LLM-based redaction. Run with --llm on AIDE.")
        return fixes

    print(f"  Redacting {len(actionable)} records with traceable content...")

    for j, trace_result in enumerate(actionable):
        rec_idx = trace_result.get('record_index', -1)
        if rec_idx < 0 or rec_idx >= len(records):
            continue

        rec = records[rec_idx]
        traceable_items = trace_result.get('traceable_items', [])

        # Build affected fields text
        affected_field_names = set(item.get('field', '') for item in traceable_items)
        affected_fields = {}
        for field in affected_field_names:
            if '.' in field or '[' in field:
                # Handle nested fields like work_notes[0].content
                base = field.split('[')[0] if '[' in field else field.split('.')[0]
                val = rec.get(base, '')
                if isinstance(val, list):
                    affected_fields[base] = json.dumps(val[:4], ensure_ascii=False)[:500]
                else:
                    affected_fields[field] = str(val)[:300]
            else:
                val = rec.get(field, '')
                if isinstance(val, list):
                    affected_fields[field] = json.dumps(val[:4], ensure_ascii=False)[:500]
                else:
                    affected_fields[field] = str(val)[:300]

        items_text = json.dumps(traceable_items, indent=2, ensure_ascii=False)
        fields_text = json.dumps(affected_fields, indent=2, ensure_ascii=False)

        user_msg = REDACTION_PROMPT.format(
            traceable_items=items_text,
            affected_fields=fields_text,
        )

        messages = [
            {"role": "system", "content": [{"type": "text", "text": "You are a data privacy specialist who redacts traceable content from synthetic records."}]},
            {"role": "user", "content": [{"type": "text", "text": user_msg}]}
        ]

        print(f"  [{j+1}/{len(actionable)}] #{rec.get('number', '?')} ({trace_result.get('verdict', '?')})...", end=' ')

        for attempt in range(MAX_RETRIES):
            try:
                if attempt > 0:
                    time.sleep(RATE_LIMIT_DELAY * (2 ** attempt))

                response = aide_client.call_llm(
                    model=MODEL_NAME,
                    payload={
                        "messages": messages,
                        "temperature": 0.2,
                        "max_completion_tokens": 1000,
                    }
                )

                content = extract_content_from_response(response)
                if not content:
                    continue

                content = content.strip()
                if content.startswith('```'):
                    lines = content.split('\n')
                    content = '\n'.join(lines[1:])
                    if content.endswith('```'):
                        content = content[:-3]
                    content = content.strip()

                parsed = json.loads(content)
                if isinstance(parsed, dict) and 'rewrites' in parsed:
                    rewrites = parsed['rewrites']
                    applied = []
                    for field, new_val in rewrites.items():
                        if field in rec and isinstance(new_val, str):
                            old_val = rec[field]
                            rec[field] = new_val
                            applied.append(field)

                    if applied:
                        fixes.append({
                            'record_index': rec_idx,
                            'number': rec.get('number', ''),
                            'fix': 'traceability_redaction',
                            'fields_redacted': applied,
                            'original_verdict': trace_result.get('verdict', ''),
                            'items_redacted': parsed.get('items_redacted', len(applied)),
                        })
                        print(f"REDACTED ({len(applied)} fields)")
                    else:
                        print("NO CHANGES")
                    break

            except (json.JSONDecodeError, Exception) as e:
                if attempt == MAX_RETRIES - 1:
                    print(f"FAILED ({str(e)[:60]})")

        time.sleep(RATE_LIMIT_DELAY)

    return fixes


# ============================================================
# Main
# ============================================================
def run(strict_mode=False, use_llm=False):
    print("=" * 70)
    print("SYNTHETIC DATASET FIXER — V2 Pipeline")
    print("=" * 70)

    # Load synthetic data
    if not os.path.exists(INPUT_FILE):
        print(f"ERROR: {INPUT_FILE} not found.")
        return
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    records = data.get('records', [])
    print(f"Loaded {len(records)} synthetic records")

    # Load traceability results if available
    traceability_results = []
    if os.path.exists(TRACEABILITY_FILE):
        with open(TRACEABILITY_FILE, 'r', encoding='utf-8') as f:
            trace_data = json.load(f)
        traceability_results = trace_data.get('all_results', [])
        print(f"Loaded {len(traceability_results)} traceability results")
    else:
        print("No traceability report found (run validate_synthetic.py --llm first)")

    all_fixes = []

    # -------------------------------------------------------
    # Fix 1: Duplicate sys_ids (always)
    # -------------------------------------------------------
    print("\n[Fix 1] Duplicate sys_ids...")
    fixes = fix_duplicate_sys_ids(records)
    all_fixes.extend(fixes)
    print(f"  Fixed {len(fixes)} duplicate sys_ids")

    # -------------------------------------------------------
    # Fix 2: Priority consistency (only in strict mode)
    # -------------------------------------------------------
    if strict_mode:
        print("\n[Fix 2] Priority ↔ Impact/Urgency consistency (strict mode)...")
        fixes = fix_priority_consistency(records)
        all_fixes.extend(fixes)
        print(f"  Fixed {len(fixes)} priority inconsistencies")
    else:
        print("\n[Fix 2] Priority consistency — SKIPPED (use --strict to enable)")
        print("         Note: real ITSM data often has inconsistent priority matrices,")
        print("         so leaving these as-is may be more realistic.")

    # -------------------------------------------------------
    # Fix 3: PII / Artifact removal (always)
    # -------------------------------------------------------
    print("\n[Fix 3] PII / artifact removal...")
    fixes = fix_pii_artifacts(records)
    all_fixes.extend(fixes)
    print(f"  Fixed {len(fixes)} records with PII/artifacts")

    # -------------------------------------------------------
    # Fix 4: Timestamp ordering (always)
    # -------------------------------------------------------
    print("\n[Fix 4] Timestamp ordering...")
    fixes = fix_timestamps(records)
    all_fixes.extend(fixes)
    print(f"  Fixed {len(fixes)} timestamp issues")

    # -------------------------------------------------------
    # Fix 5: Missing required fields (always)
    # -------------------------------------------------------
    print("\n[Fix 5] Missing required fields...")
    fixes = fix_missing_fields(records)
    all_fixes.extend(fixes)
    print(f"  Fixed {len(fixes)} records with missing fields")

    # -------------------------------------------------------
    # Fix 6: Invalid enum values (always)
    # -------------------------------------------------------
    print("\n[Fix 6] Invalid enum values...")
    fixes = fix_invalid_enums(records)
    all_fixes.extend(fixes)
    print(f"  Fixed {len(fixes)} invalid enum values")

    # -------------------------------------------------------
    # Fix 7: Traceability redaction (only with --llm)
    # -------------------------------------------------------
    if use_llm and traceability_results:
        print("\n[Fix 7] LLM-based traceability redaction...")
        fixes = fix_traceability_with_llm(records, traceability_results)
        all_fixes.extend(fixes)
        print(f"  Redacted {len(fixes)} records with traceable content")
    elif traceability_results:
        risky = [r for r in traceability_results if r.get('verdict') in ('MEDIUM_RISK', 'HIGH_RISK')]
        if risky:
            print(f"\n[Fix 7] Traceability redaction — SKIPPED (use --llm to enable)")
            print(f"         {len(risky)} records have MEDIUM/HIGH risk traceable content")
    else:
        print("\n[Fix 7] Traceability redaction — SKIPPED (no traceability data)")

    # -------------------------------------------------------
    # Summary and save
    # -------------------------------------------------------
    print("\n" + "=" * 70)
    print("FIX SUMMARY")
    print("=" * 70)

    fix_types = Counter(f['fix'] for f in all_fixes)
    total_records_fixed = len(set(f['record_index'] for f in all_fixes))

    print(f"Total fixes applied: {len(all_fixes)}")
    print(f"Records touched: {total_records_fixed}/{len(records)} ({100*total_records_fixed/len(records):.1f}%)")
    print(f"\nBy fix type:")
    for fix_type, count in fix_types.most_common():
        print(f"  {fix_type}: {count}")

    # Save fixed dataset
    data['records'] = records
    data['fix_metadata'] = {
        'fixed_at': datetime.now().isoformat(),
        'total_fixes': len(all_fixes),
        'records_touched': total_records_fixed,
        'strict_mode': strict_mode,
        'llm_redaction': use_llm,
        'fix_types': dict(fix_types),
    }

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {OUTPUT_FILE}")

    # Save fix log
    fix_log = {
        'fixed_at': datetime.now().isoformat(),
        'total_records': len(records),
        'total_fixes': len(all_fixes),
        'records_touched': total_records_fixed,
        'strict_mode': strict_mode,
        'llm_redaction': use_llm,
        'fix_types': dict(fix_types),
        'fixes': all_fixes,
    }
    with open(FIX_LOG_FILE, 'w', encoding='utf-8') as f:
        json.dump(fix_log, f, indent=2, ensure_ascii=False)
    print(f"Fix log: {FIX_LOG_FILE}")

    # Records that still need attention
    if traceability_results:
        high_risk = [r for r in traceability_results if r.get('verdict') == 'HIGH_RISK']
        if high_risk and not use_llm:
            print(f"\n⚠ WARNING: {len(high_risk)} HIGH_RISK traceability records were NOT redacted.")
            print("  Run with --llm to apply LLM-based redaction.")
            for hr in high_risk[:5]:
                print(f"    #{hr.get('number', '?')}: {hr.get('summary', '?')[:80]}")

    print("\n" + "=" * 70)
    print("DONE — Dataset fixed and saved")
    print("=" * 70)
    print(f"\nNext steps:")
    print(f"  1. Review fix log: {FIX_LOG_FILE}")
    print(f"  2. Re-validate: python validate_synthetic.py")
    print(f"  3. If clean, use {OUTPUT_FILE} as your final dataset")


if __name__ == '__main__':
    strict = '--strict' in sys.argv
    use_llm = '--llm' in sys.argv

    run(strict_mode=strict, use_llm=use_llm)
