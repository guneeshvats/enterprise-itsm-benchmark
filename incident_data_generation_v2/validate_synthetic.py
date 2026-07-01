#!/usr/bin/env python3
"""
validate_synthetic.py — Comprehensive Synthetic Dataset Validation
====================================================================
Three-phase validation:
  Phase 1: Rule-based checks (fast, deterministic, all records)
  Phase 2: LLM-as-a-judge scoring (slower, sampled subset)
  Phase 3: Seed-cross-reference PII traceability (LLM compares synthetic
           records against their original seed + companion seeds to detect
           any leaked identifiers, codes, hostnames, error strings, etc.
           that could trace back to the real customer)

Records below threshold are labeled as "problematic" with specific issues,
tiered into "fixable" (minor, can be patched) vs "regenerate" (fundamental
quality failure requiring full re-generation).

Outputs:
  synthetic_data/_validation_report.json       — full report with per-record scores
  synthetic_data/_problematic_records.json      — records needing fixes/regeneration
  synthetic_data/_validation_summary.json       — aggregate statistics
  synthetic_data/_traceability_report.json      — seed cross-ref PII results
  synthetic_data/visualizations/val_*.png       — validation visualizations

Run on AIDE:
  python validate_synthetic.py                 # Rule-based only (fast)
  python validate_synthetic.py --llm           # Rule-based + LLM judge + traceability
  python validate_synthetic.py --llm --sample 50  # LLM judge on N records
"""

import os
import sys
import json
import re
import time
import math
import traceback
from datetime import datetime
from collections import Counter, defaultdict
from typing import Dict, List, Any, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SYNTHETIC_DIR = os.path.join(BASE_DIR, 'synthetic_data')
INPUT_FILE = os.path.join(SYNTHETIC_DIR, '_synthetic_dataset.json')
SAMPLED_DIR = os.path.join(BASE_DIR, 'sampled_data')
SEEDS_FILE = os.path.join(SAMPLED_DIR, '_sampled_seeds.json')
REPORT_FILE = os.path.join(SYNTHETIC_DIR, '_validation_report.json')
PROBLEMATIC_FILE = os.path.join(SYNTHETIC_DIR, '_problematic_records.json')
SUMMARY_FILE = os.path.join(SYNTHETIC_DIR, '_validation_summary.json')
TRACEABILITY_FILE = os.path.join(SYNTHETIC_DIR, '_traceability_report.json')
VIZ_DIR = os.path.join(SYNTHETIC_DIR, 'visualizations')


# ============================================================
# Validation thresholds
# ============================================================
# Rule-based score thresholds (out of 100)
THRESHOLD_PASS = 75          # >= 75: PASS
THRESHOLD_FIXABLE = 50       # 50-74: FIXABLE (minor issues, can patch)
                              # < 50: REGENERATE (fundamental quality failure)

# LLM judge thresholds (out of 10)
LLM_THRESHOLD_PASS = 7.0
LLM_THRESHOLD_FIXABLE = 5.0

# LLM config
MODEL_NAME = 'gpt-5.2'
LLM_SAMPLE_SIZE = 50         # Default number of records to judge with LLM
RATE_LIMIT_DELAY = 1.0
MAX_RETRIES = 3


# ============================================================
# Required fields with expected types
# ============================================================
REQUIRED_FIELDS = {
    # CORE
    'sys_id': str,
    'number': str,
    'short_description': str,
    'description': str,
    # CLASSIFICATION
    'category': str,
    'subcategory': str,
    'priority': str,
    'severity': str,
    'impact': str,
    'urgency': str,
    # PEOPLE
    'assignment_group': str,
    'assigned_to': str,
    'resolved_by': str,
    'caller_id': str,
    'opened_by': str,
    'contact_type': str,
    # CONTEXT
    'location': str,
    'department': str,
    # TIMESTAMPS
    'opened_at': str,
    'resolved_at': str,
    'closed_at': str,
    # RESOLUTION
    'state': str,
    'resolution_code': str,
    'close_notes': str,
    'root_cause': str,
    'workaround': str,
    'error_messages': str,
    # TECHNICAL
    'affected_ci': str,
    'impacted_services': list,
    'related_kb_articles': list,
    # WORK LOG
    'work_notes': list,
    'comments': list,
    # SLA
    'sla_breach': bool,
    'sla_due': str,
    'reassignment_count': int,
    'escalated': bool,
}

VALID_PRIORITIES = {'P1-Critical', 'P2-High', 'P3-Moderate', 'P4-Low', 'P5-Planning'}
VALID_IMPACTS = {'1-High', '2-Medium', '3-Low'}
VALID_URGENCIES = {'1-High', '2-Medium', '3-Low'}
VALID_SEVERITIES = {'1-High', '2-Medium', '3-Low'}
VALID_STATES = {'Closed', 'Resolved'}
VALID_CONTACT_TYPES = {'Phone', 'Email', 'Self-service', 'Chat', 'Walk-in'}

# Priority → expected impact/urgency
PRIORITY_CONSISTENCY = {
    'P1-Critical': {'impact': '1-High', 'urgency': '1-High'},
    'P2-High':     {'impact': '1-High', 'urgency': '2-Medium'},
    'P3-Moderate': {'impact': '2-Medium', 'urgency': '2-Medium'},
    'P4-Low':      {'impact': '3-Low', 'urgency': '2-Medium'},
    'P5-Planning': {'impact': '3-Low', 'urgency': '3-Low'},
}

# PII patterns to detect leaked real data
PII_PATTERNS = [
    (r'\b[A-Za-z0-9._%+-]+@(?!company\.com|acme\.com|globaltech\.com|example\.com)[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b', 'real_email'),
    (r'\b(?:INC|CHG|PRB|REQ)\d{7,}\b', 'real_ticket_number'),
    (r'DATA_EXTRACTION_[A-Z0-9*]+', 'extraction_artifact'),
    (r'(?:SGP|THA)DATA_EXTRACTION', 'extraction_artifact'),
    (r'\*{5,}', 'redacted_string'),
]

# Patterns that suggest AI-generated generic text
AI_GENERIC_PATTERNS = [
    r'(?i)^user is experiencing an issue',
    r'(?i)^a problem has been reported',
    r'(?i)^the user reports? that',
    r'(?i)^this incident involves',
    r'(?i)investigation initiated',
    r'(?i)issue has been resolved successfully',
    r'(?i)ticket created for tracking',
]


# ============================================================
# Phase 1: Rule-Based Validation
# ============================================================

def validate_record_rules(record: Dict, idx: int) -> Dict:
    """
    Run all rule-based checks on a single record.
    Returns a validation result dict with score, issues, and tier.
    """
    issues = []          # (severity, check_name, message)
    score = 100          # Start at 100, deduct for issues
    checks_passed = 0
    checks_total = 0

    # -----------------------------------------------------------
    # CHECK 1: Field Presence (20 points max deduction)
    # -----------------------------------------------------------
    checks_total += 1
    missing_fields = []
    for field, expected_type in REQUIRED_FIELDS.items():
        val = record.get(field)
        if val is None:
            missing_fields.append(field)
        elif expected_type == str and not isinstance(val, str):
            missing_fields.append(f"{field}(wrong_type:{type(val).__name__})")
        elif expected_type == list and not isinstance(val, list):
            missing_fields.append(f"{field}(wrong_type:{type(val).__name__})")
        elif expected_type == bool and not isinstance(val, bool):
            missing_fields.append(f"{field}(wrong_type:{type(val).__name__})")
        elif expected_type == int and not isinstance(val, (int, float)):
            missing_fields.append(f"{field}(wrong_type:{type(val).__name__})")

    if missing_fields:
        deduction = min(20, len(missing_fields) * 2)
        score -= deduction
        issues.append(('major' if len(missing_fields) > 3 else 'minor',
                       'field_presence',
                       f"Missing/wrong-type fields ({len(missing_fields)}): {', '.join(missing_fields[:10])}"))
    else:
        checks_passed += 1

    # -----------------------------------------------------------
    # CHECK 2: Field Content Quality (25 points max deduction)
    # -----------------------------------------------------------
    checks_total += 1
    content_issues = []

    sd = record.get('short_description', '') or ''
    desc = record.get('description', '') or ''

    # short_description quality
    if len(sd) < 10:
        content_issues.append('short_description too short (<10 chars)')
        score -= 8
    elif len(sd) < 20:
        content_issues.append('short_description quite short (<20 chars)')
        score -= 3

    # description quality
    if len(desc) < 30:
        content_issues.append('description too short (<30 chars)')
        score -= 10
    elif len(desc) < 80:
        content_issues.append('description quite short (<80 chars)')
        score -= 4

    # description should be substantially different from short_description
    if sd and desc:
        from difflib import SequenceMatcher
        similarity = SequenceMatcher(None, sd.lower(), desc.lower()).ratio()
        if similarity > 0.8:
            content_issues.append(f'description too similar to short_description (similarity={similarity:.2f})')
            score -= 7

    # close_notes quality
    cn = record.get('close_notes', '') or ''
    if len(cn) < 10:
        content_issues.append('close_notes too short')
        score -= 3

    # root_cause quality
    rc = record.get('root_cause', '') or ''
    if len(rc) < 10:
        content_issues.append('root_cause too short')
        score -= 3
    elif rc.lower() in ('software issue', 'hardware issue', 'network issue', 'unknown', 'n/a'):
        content_issues.append(f'root_cause is generic: "{rc}"')
        score -= 5

    if content_issues:
        issues.append(('major' if score < 75 else 'minor', 'content_quality', '; '.join(content_issues)))
    else:
        checks_passed += 1

    # -----------------------------------------------------------
    # CHECK 3: Work Notes Quality (15 points max deduction)
    # -----------------------------------------------------------
    checks_total += 1
    wn = record.get('work_notes', [])
    wn_issues = []

    if not isinstance(wn, list):
        wn_issues.append('work_notes is not a list')
        score -= 10
        wn = []
    elif len(wn) < 2:
        wn_issues.append(f'too few work_notes ({len(wn)}, expected 3-6)')
        score -= 8
    elif len(wn) < 3:
        wn_issues.append(f'only {len(wn)} work_notes (expected 3-6)')
        score -= 3

    # Check work note structure
    for i, note in enumerate(wn[:6]):
        if not isinstance(note, dict):
            wn_issues.append(f'work_note[{i}] is not a dict')
            score -= 2
            continue
        if not note.get('content'):
            wn_issues.append(f'work_note[{i}] has no content')
            score -= 2
        elif len(note.get('content', '')) < 15:
            wn_issues.append(f'work_note[{i}] content too short')
            score -= 1
        if not note.get('date'):
            wn_issues.append(f'work_note[{i}] has no date')
            score -= 1

    # Check for duplicate work notes
    wn_contents = [n.get('content', '').strip().lower() for n in wn if isinstance(n, dict)]
    if len(set(wn_contents)) < len(wn_contents) * 0.7:
        wn_issues.append('work_notes contain near-duplicates')
        score -= 5

    # Check for AI-generic patterns in work notes
    for note in wn[:6]:
        if isinstance(note, dict):
            content = note.get('content', '')
            for pattern in AI_GENERIC_PATTERNS:
                if re.search(pattern, content):
                    wn_issues.append(f'work_note has generic AI pattern: "{content[:50]}..."')
                    score -= 2
                    break

    if wn_issues:
        issues.append(('major' if len(wn) < 2 else 'minor', 'work_notes_quality', '; '.join(wn_issues[:5])))
    else:
        checks_passed += 1

    # -----------------------------------------------------------
    # CHECK 4: Classification Validity (10 points max deduction)
    # -----------------------------------------------------------
    checks_total += 1
    class_issues = []

    pri = record.get('priority', '')
    if pri not in VALID_PRIORITIES:
        class_issues.append(f'invalid priority: "{pri}"')
        score -= 5

    imp = record.get('impact', '')
    if imp not in VALID_IMPACTS:
        class_issues.append(f'invalid impact: "{imp}"')
        score -= 2

    urg = record.get('urgency', '')
    if urg not in VALID_URGENCIES:
        class_issues.append(f'invalid urgency: "{urg}"')
        score -= 2

    sev = record.get('severity', '')
    if sev not in VALID_SEVERITIES:
        class_issues.append(f'invalid severity: "{sev}"')
        score -= 1

    state = record.get('state', '')
    if state not in VALID_STATES:
        class_issues.append(f'invalid state: "{state}"')
        score -= 2

    ct = record.get('contact_type', '')
    if ct not in VALID_CONTACT_TYPES:
        class_issues.append(f'invalid contact_type: "{ct}"')
        score -= 1

    if class_issues:
        issues.append(('minor', 'classification_validity', '; '.join(class_issues)))
    else:
        checks_passed += 1

    # -----------------------------------------------------------
    # CHECK 5: Priority ↔ Impact/Urgency Consistency (10 points)
    # -----------------------------------------------------------
    checks_total += 1
    consistency_issues = []

    if pri in PRIORITY_CONSISTENCY:
        expected = PRIORITY_CONSISTENCY[pri]
        if imp != expected['impact']:
            consistency_issues.append(f'{pri} expects impact={expected["impact"]}, got {imp}')
            score -= 5
        if urg != expected['urgency']:
            consistency_issues.append(f'{pri} expects urgency={expected["urgency"]}, got {urg}')
            score -= 5

    if consistency_issues:
        issues.append(('minor', 'priority_consistency', '; '.join(consistency_issues)))
    else:
        checks_passed += 1

    # -----------------------------------------------------------
    # CHECK 6: Timestamp Ordering (10 points max deduction)
    # -----------------------------------------------------------
    checks_total += 1
    ts_issues = []

    try:
        from dateutil import parser as dtparser
        opened = record.get('opened_at', '')
        resolved = record.get('resolved_at', '')
        closed = record.get('closed_at', '')

        if opened and resolved:
            t_open = dtparser.parse(opened)
            t_resolve = dtparser.parse(resolved)
            if t_resolve < t_open:
                ts_issues.append(f'resolved_at ({resolved}) before opened_at ({opened})')
                score -= 8

            # Check resolution time is reasonable for priority
            hours = (t_resolve - t_open).total_seconds() / 3600
            if hours < 0:
                ts_issues.append('negative resolution time')
                score -= 5
            elif hours > 480:  # >20 days
                ts_issues.append(f'unreasonably long resolution time ({hours:.0f}h)')
                score -= 2

        if resolved and closed:
            t_resolve = dtparser.parse(resolved)
            t_close = dtparser.parse(closed)
            if t_close < t_resolve:
                ts_issues.append(f'closed_at ({closed}) before resolved_at ({resolved})')
                score -= 3

        # SLA consistency
        sla_due = record.get('sla_due', '')
        sla_breach = record.get('sla_breach', False)
        if sla_due and resolved:
            t_sla = dtparser.parse(sla_due)
            t_resolve = dtparser.parse(resolved)
            actual_breach = t_resolve > t_sla
            if sla_breach != actual_breach:
                ts_issues.append(f'sla_breach={sla_breach} but resolved_at vs sla_due says {actual_breach}')
                score -= 3

    except (ValueError, TypeError) as e:
        ts_issues.append(f'timestamp parse error: {str(e)[:100]}')
        score -= 5

    if ts_issues:
        issues.append(('major' if any('before' in i for i in ts_issues) else 'minor',
                       'timestamp_ordering', '; '.join(ts_issues)))
    else:
        checks_passed += 1

    # -----------------------------------------------------------
    # CHECK 7: PII / Artifact Detection (10 points max deduction)
    # -----------------------------------------------------------
    checks_total += 1
    pii_issues = []

    # Check all text fields for PII patterns
    text_fields = ['short_description', 'description', 'close_notes', 'root_cause',
                   'workaround', 'error_messages', 'affected_ci']
    all_text = ' '.join(str(record.get(f, '')) for f in text_fields)

    # Also check work notes
    for note in record.get('work_notes', []):
        if isinstance(note, dict):
            all_text += ' ' + str(note.get('content', ''))

    for pattern, pii_type in PII_PATTERNS:
        matches = re.findall(pattern, all_text)
        if matches:
            pii_issues.append(f'{pii_type}: {matches[0][:60]}')
            score -= 5

    if pii_issues:
        issues.append(('major', 'pii_detection', '; '.join(pii_issues[:5])))
    else:
        checks_passed += 1

    # -----------------------------------------------------------
    # CHECK 8: Number/ID Format (5 points max deduction)
    # -----------------------------------------------------------
    checks_total += 1
    id_issues = []

    number = record.get('number', '')
    if not re.match(r'^INC\d{7}$', number):
        id_issues.append(f'invalid number format: "{number}" (expected INC + 7 digits)')
        score -= 3

    sys_id = record.get('sys_id', '')
    if not re.match(r'^[a-f0-9]{30,34}$', sys_id):
        id_issues.append(f'invalid sys_id format: "{sys_id[:20]}..." (expected 32-char hex)')
        score -= 2

    if id_issues:
        issues.append(('minor', 'id_format', '; '.join(id_issues)))
    else:
        checks_passed += 1

    # -----------------------------------------------------------
    # CHECK 9: Array Fields Structure (5 points max deduction)
    # -----------------------------------------------------------
    checks_total += 1
    array_issues = []

    services = record.get('impacted_services', [])
    if isinstance(services, list):
        if len(services) == 0:
            array_issues.append('impacted_services is empty')
            score -= 1
    else:
        array_issues.append(f'impacted_services is {type(services).__name__}, expected list')
        score -= 2

    comments = record.get('comments', [])
    if isinstance(comments, list):
        if len(comments) == 0:
            array_issues.append('comments is empty')
            score -= 1
        for i, c in enumerate(comments[:5]):
            if isinstance(c, dict) and not c.get('content'):
                array_issues.append(f'comment[{i}] has no content')
                score -= 1
    else:
        array_issues.append(f'comments is {type(comments).__name__}, expected list')
        score -= 2

    if array_issues:
        issues.append(('minor', 'array_structure', '; '.join(array_issues)))
    else:
        checks_passed += 1

    # -----------------------------------------------------------
    # Compute final score and tier
    # -----------------------------------------------------------
    score = max(0, min(100, score))

    if score >= THRESHOLD_PASS:
        tier = 'PASS'
    elif score >= THRESHOLD_FIXABLE:
        tier = 'FIXABLE'
    else:
        tier = 'REGENERATE'

    return {
        'record_index': idx,
        'number': record.get('number', ''),
        'category': record.get('category', ''),
        'priority': record.get('priority', ''),
        'rule_score': score,
        'tier': tier,
        'checks_passed': checks_passed,
        'checks_total': checks_total,
        'issues': issues,
        'issue_count': len(issues),
    }


def run_rule_based_validation(records: List[Dict]) -> List[Dict]:
    """Run rule-based validation on all records."""
    print("\n" + "=" * 60)
    print("PHASE 1: RULE-BASED VALIDATION")
    print("=" * 60)
    print(f"Validating {len(records)} records against 9 check categories...\n")

    results = []
    for i, rec in enumerate(records):
        result = validate_record_rules(rec, i)
        results.append(result)

        if (i + 1) % 100 == 0:
            print(f"  Validated {i + 1}/{len(records)}...")

    # Post-pass: check sys_id uniqueness across all records
    sys_ids = [r.get('sys_id', '') for r in records]
    seen = {}
    for i, sid in enumerate(sys_ids):
        if sid in seen:
            for dup_idx in [seen[sid], i]:
                res = results[dup_idx]
                res['rule_score'] = max(0, res['rule_score'] - 5)
                res['issues'].append(('minor', 'duplicate_sys_id', f'sys_id "{sid[:16]}..." shared with another record'))
                res['issue_count'] = len(res['issues'])
                if res['rule_score'] < THRESHOLD_PASS and res['tier'] == 'PASS':
                    res['tier'] = 'FIXABLE'
        else:
            seen[sid] = i

    dup_count = len(sys_ids) - len(set(sys_ids))
    if dup_count > 0:
        print(f"  Found {dup_count} duplicate sys_ids (flagged as FIXABLE)")

    # Summary
    scores = [r['rule_score'] for r in results]
    tiers = Counter(r['tier'] for r in results)
    issue_types = Counter()
    for r in results:
        for severity, check_name, _ in r['issues']:
            issue_types[check_name] += 1

    print(f"\n  Results:")
    print(f"    Average score: {np.mean(scores):.1f}/100")
    print(f"    Median score:  {np.median(scores):.0f}/100")
    print(f"    Min score:     {min(scores)}/100")
    print(f"    Max score:     {max(scores)}/100")
    print(f"\n  Tier distribution:")
    print(f"    PASS (>={THRESHOLD_PASS}):       {tiers.get('PASS', 0)} ({100*tiers.get('PASS',0)/len(records):.1f}%)")
    print(f"    FIXABLE ({THRESHOLD_FIXABLE}-{THRESHOLD_PASS-1}):    {tiers.get('FIXABLE', 0)} ({100*tiers.get('FIXABLE',0)/len(records):.1f}%)")
    print(f"    REGENERATE (<{THRESHOLD_FIXABLE}): {tiers.get('REGENERATE', 0)} ({100*tiers.get('REGENERATE',0)/len(records):.1f}%)")
    print(f"\n  Most common issues:")
    for issue_type, count in issue_types.most_common(10):
        print(f"    {issue_type}: {count} records ({100*count/len(records):.1f}%)")

    return results


# ============================================================
# Phase 2: LLM-as-a-Judge Validation
# ============================================================

LLM_JUDGE_PROMPT = """You are an expert quality judge for synthetic ITSM (IT Service Management) incident data.

You will evaluate a synthetic incident record across 8 dimensions on a scale of 1-10.

SCORING DIMENSIONS:
1. REALISM (weight: 2.0) — Does this read like a real ServiceNow ticket written by an IT professional?
   - 9-10: Indistinguishable from real, specific technical details, natural language
   - 7-8: Mostly realistic, minor tells it's synthetic
   - 5-6: Somewhat realistic but noticeably artificial
   - 3-4: Clearly AI-generated, generic, template-like
   - 1-2: Completely unrealistic or nonsensical

2. CONTENT_QUALITY (weight: 2.0) — Are the text fields (description, work_notes, close_notes) well-written?
   - 9-10: Professional, specific, detailed, varied vocabulary
   - 7-8: Good quality, mostly specific
   - 5-6: Adequate but somewhat generic
   - 3-4: Poor quality, very generic or repetitive
   - 1-2: Barely any meaningful content

3. CONSISTENCY (weight: 1.5) — Do all fields align logically with each other?
   - 10: Perfect alignment (priority↔impact, timestamps ordered, resolution matches issue)
   - 7-9: Minor inconsistencies only
   - 4-6: Some noticeable inconsistencies
   - 1-3: Major contradictions between fields

4. WORK_NOTES_QUALITY (weight: 1.5) — Do work notes tell a realistic troubleshooting story?
   - 9-10: Progressive investigation, specific commands/errors, varied writing style
   - 7-8: Good progression, mostly specific
   - 5-6: Generic troubleshooting steps
   - 3-4: Very template-like or repetitive
   - 1-2: No useful troubleshooting story

5. TECHNICAL_ACCURACY (weight: 1.0) — Are the technical details plausible and accurate?
   - 9-10: Technically precise, correct terminology, realistic error messages
   - 7-8: Mostly accurate
   - 5-6: Some technical inaccuracies
   - 3-4: Many inaccuracies
   - 1-2: Technically nonsensical

6. PII_SAFETY (weight: 1.5) — Is the record free from real PII?
   - 10: Completely clean, all identifiers are obviously dummy/generic
   - 7-9: Clean, some identifiers could be real but unlikely
   - 4-6: Possible PII detected
   - 1-3: Clear PII present

7. DIVERSITY (weight: 0.5) — Is this a unique scenario (not a copy of common templates)?
   - 9-10: Highly unique scenario with specific context
   - 7-8: Somewhat unique
   - 5-6: Common scenario but with some variation
   - 3-4: Very generic/common scenario
   - 1-2: Clearly template/copy

8. COMPLETENESS (weight: 1.0) — Are all fields meaningfully filled (not just present but useful)?
   - 10: Every field has meaningful, useful content
   - 7-9: Most fields are meaningful
   - 4-6: Several fields are placeholder-like
   - 1-3: Many fields are empty or meaningless

RESPOND WITH EXACTLY THIS JSON FORMAT:
{
  "scores": {
    "realism": <1-10>,
    "content_quality": <1-10>,
    "consistency": <1-10>,
    "work_notes_quality": <1-10>,
    "technical_accuracy": <1-10>,
    "pii_safety": <1-10>,
    "diversity": <1-10>,
    "completeness": <1-10>
  },
  "weighted_average": <float>,
  "top_issue": "<one-sentence description of the biggest quality issue, or 'None' if excellent>",
  "verdict": "<EXCELLENT|GOOD|ACCEPTABLE|POOR|FAIL>"
}

ONLY return the JSON object, nothing else."""


DIMENSION_WEIGHTS = {
    'realism': 2.0,
    'content_quality': 2.0,
    'consistency': 1.5,
    'work_notes_quality': 1.5,
    'technical_accuracy': 1.0,
    'pii_safety': 1.5,
    'diversity': 0.5,
    'completeness': 1.0,
}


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


def judge_record_with_llm(aide_client, record: Dict, idx: int) -> Optional[Dict]:
    """Use LLM to evaluate a single synthetic record."""
    # Build a compact representation for the judge
    compact = {
        'number': record.get('number', ''),
        'short_description': record.get('short_description', ''),
        'description': record.get('description', ''),
        'category': record.get('category', ''),
        'subcategory': record.get('subcategory', ''),
        'priority': record.get('priority', ''),
        'severity': record.get('severity', ''),
        'impact': record.get('impact', ''),
        'urgency': record.get('urgency', ''),
        'assignment_group': record.get('assignment_group', ''),
        'state': record.get('state', ''),
        'resolution_code': record.get('resolution_code', ''),
        'close_notes': record.get('close_notes', ''),
        'root_cause': record.get('root_cause', ''),
        'error_messages': record.get('error_messages', ''),
        'affected_ci': record.get('affected_ci', ''),
        'opened_at': record.get('opened_at', ''),
        'resolved_at': record.get('resolved_at', ''),
        'sla_breach': record.get('sla_breach', False),
        'work_notes_count': len(record.get('work_notes', [])),
        'work_notes_sample': [],
        'comments_count': len(record.get('comments', [])),
    }

    # Include work notes content (truncated)
    for note in record.get('work_notes', [])[:4]:
        if isinstance(note, dict):
            compact['work_notes_sample'].append({
                'date': note.get('date', ''),
                'content': (note.get('content', '') or '')[:200],
            })

    user_msg = f"Evaluate this synthetic ITSM incident record:\n\n{json.dumps(compact, indent=2, ensure_ascii=False)}"

    messages = [
        {"role": "system", "content": [{"type": "text", "text": LLM_JUDGE_PROMPT}]},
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
                    "temperature": 0.1,
                    "max_completion_tokens": 500,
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
            if isinstance(parsed, dict) and 'scores' in parsed:
                return parsed

        except (json.JSONDecodeError, Exception) as e:
            if attempt == MAX_RETRIES - 1:
                print(f"  LLM judge failed for record {idx}: {str(e)[:100]}")

    return None


def run_llm_judge(records: List[Dict], sample_size: int = 50) -> List[Dict]:
    """Run LLM-as-a-judge on a sample of records."""
    print("\n" + "=" * 60)
    print("PHASE 2: LLM-AS-A-JUDGE VALIDATION")
    print("=" * 60)

    try:
        from aide import AIDE
        aide_client = AIDE()
    except Exception as e:
        print(f"ERROR: Cannot initialize AIDE client: {e}")
        print("Skipping LLM judge phase.")
        return []

    # Sample records (stratified by rule-based tier if available)
    import random
    random.seed(42)
    sample_size = min(sample_size, len(records))
    sample_indices = random.sample(range(len(records)), sample_size)
    sample_indices.sort()

    print(f"Model: {MODEL_NAME}")
    print(f"Judging {sample_size} records (sampled from {len(records)})...")
    print(f"Scoring 8 dimensions with weights: {DIMENSION_WEIGHTS}")
    print(f"Estimated time: ~{sample_size * 3 / 60:.0f} minutes\n")

    results = []
    for i, rec_idx in enumerate(sample_indices):
        rec = records[rec_idx]
        print(f"  [{i+1}/{sample_size}] #{rec.get('number', '?')} ({rec.get('category', '?')}/{rec.get('priority', '?')})...", end=' ')

        judgment = judge_record_with_llm(aide_client, rec, rec_idx)

        if judgment:
            judgment['record_index'] = rec_idx
            judgment['number'] = rec.get('number', '')

            # Compute weighted average if not provided
            if 'scores' in judgment:
                total_weight = sum(DIMENSION_WEIGHTS.values())
                weighted_sum = sum(
                    judgment['scores'].get(dim, 5) * weight
                    for dim, weight in DIMENSION_WEIGHTS.items()
                )
                judgment['weighted_average'] = round(weighted_sum / total_weight, 2)

            results.append(judgment)
            verdict = judgment.get('verdict', '?')
            avg = judgment.get('weighted_average', 0)
            print(f"{verdict} ({avg:.1f}/10)")
        else:
            print("FAILED")

        time.sleep(RATE_LIMIT_DELAY)

    # Summary
    if results:
        avgs = [r['weighted_average'] for r in results if 'weighted_average' in r]
        verdicts = Counter(r.get('verdict', '?') for r in results)

        print(f"\n  LLM Judge Results ({len(results)} evaluated):")
        print(f"    Average score: {np.mean(avgs):.2f}/10")
        print(f"    Median score:  {np.median(avgs):.2f}/10")
        print(f"    Min: {min(avgs):.1f}, Max: {max(avgs):.1f}")
        print(f"\n  Verdict distribution:")
        for v in ['EXCELLENT', 'GOOD', 'ACCEPTABLE', 'POOR', 'FAIL']:
            print(f"    {v}: {verdicts.get(v, 0)} ({100*verdicts.get(v,0)/len(results):.1f}%)")

        # Per-dimension averages
        print(f"\n  Per-dimension averages:")
        for dim in DIMENSION_WEIGHTS:
            dim_scores = [r['scores'].get(dim, 0) for r in results if 'scores' in r]
            if dim_scores:
                print(f"    {dim}: {np.mean(dim_scores):.2f}/10 (weight={DIMENSION_WEIGHTS[dim]})")

    return results


# ============================================================
# Phase 3: Seed-Cross-Reference PII Traceability
# ============================================================

TRACEABILITY_PROMPT = """You are a data privacy auditor. Your job is to compare a SYNTHETIC incident record against the ORIGINAL SEED record(s) it was generated from, and detect ANY content that was copied or lightly modified from the seeds and could be used to trace the synthetic record back to the real customer.

Look for ALL of the following in the synthetic record:
- Real hostnames, server names, CI names, device names from the seeds
- Real error codes, error messages, or log snippets copied from seeds
- Real serial numbers, EIDs, MAC addresses, asset tags from seeds
- Real KB article IDs, change request numbers, or internal reference IDs
- Real team names, group names, or internal project names from seeds
- Real IP addresses, URLs, or internal domain names from seeds
- Real person names, employee IDs, or email addresses from seeds
- Any verbatim phrases (>8 words) copied from seed work notes, descriptions, or comments
- Any internal codes, labels, or identifiers that appear in both seed and synthetic

Be thorough. Even partial matches or slight modifications count (e.g., changing one digit in a serial number).

RESPOND WITH EXACTLY THIS JSON FORMAT:
{
  "traceable_items": [
    {
      "type": "<hostname|error_code|serial_number|kb_article|team_name|ip_address|person_name|verbatim_phrase|internal_code|other>",
      "found_in_synthetic": "<exact text found in synthetic record>",
      "found_in_seed": "<matching text from seed record>",
      "field": "<which synthetic field contains it>",
      "risk_level": "<high|medium|low>"
    }
  ],
  "total_traceable": <int>,
  "high_risk_count": <int>,
  "verdict": "<CLEAN|LOW_RISK|MEDIUM_RISK|HIGH_RISK>",
  "summary": "<one-sentence summary>"
}

If no traceable items found, return traceable_items as empty list with verdict CLEAN.
ONLY return the JSON object, nothing else."""


def load_seed_records() -> Dict[str, Dict]:
    """Load sampled seeds indexed by sys_id for cross-referencing."""
    if not os.path.exists(SEEDS_FILE):
        print(f"  WARNING: Seeds file not found at {SEEDS_FILE}")
        return {}

    with open(SEEDS_FILE, 'r', encoding='utf-8') as f:
        seeds_data = json.load(f)

    seeds = seeds_data if isinstance(seeds_data, list) else seeds_data.get('records', seeds_data.get('seeds', []))

    seed_index = {}
    for s in seeds:
        sid = s.get('sys_id', '')
        if sid:
            seed_index[sid] = s
    return seed_index


def build_seed_text_for_traceability(seed: Dict) -> str:
    """Extract all meaningful text from a seed record for comparison."""
    parts = []
    for field in ['short_description', 'description', 'close_notes', 'root_cause',
                  'workaround', 'error_messages', 'affected_ci', 'issue_summary',
                  'assigned_to', 'caller_id', 'opened_by', 'resolved_by',
                  'assignment_group', 'location', 'department']:
        val = seed.get(field, '')
        if val and isinstance(val, str) and len(val) > 2:
            parts.append(f"{field}: {val}")

    # Work notes
    for note in seed.get('work_notes', [])[:6]:
        if isinstance(note, dict):
            content = note.get('content', '')
            if content:
                parts.append(f"work_note: {content[:300]}")

    # Comments
    for comment in seed.get('comments', [])[:4]:
        if isinstance(comment, dict):
            content = comment.get('content', '')
            if content:
                parts.append(f"comment: {content[:200]}")

    # Impacted services, KB articles
    for field in ['impacted_services', 'related_kb_articles', 'key_actions_taken']:
        val = seed.get(field, [])
        if isinstance(val, list) and val:
            parts.append(f"{field}: {', '.join(str(v) for v in val[:5])}")
        elif isinstance(val, str) and val:
            parts.append(f"{field}: {val}")

    return '\n'.join(parts)


def build_synthetic_text_for_traceability(record: Dict) -> str:
    """Extract all text from a synthetic record for comparison."""
    parts = []
    for field in ['short_description', 'description', 'close_notes', 'root_cause',
                  'workaround', 'error_messages', 'affected_ci',
                  'assigned_to', 'caller_id', 'opened_by', 'resolved_by',
                  'assignment_group', 'location', 'department']:
        val = record.get(field, '')
        if val and isinstance(val, str) and len(val) > 2:
            parts.append(f"{field}: {val}")

    for note in record.get('work_notes', [])[:6]:
        if isinstance(note, dict):
            content = note.get('content', '')
            if content:
                parts.append(f"work_note: {content[:300]}")

    for comment in record.get('comments', [])[:4]:
        if isinstance(comment, dict):
            content = comment.get('content', '')
            if content:
                parts.append(f"comment: {content[:200]}")

    for field in ['impacted_services', 'related_kb_articles']:
        val = record.get(field, [])
        if isinstance(val, list) and val:
            parts.append(f"{field}: {', '.join(str(v) for v in val[:5])}")

    return '\n'.join(parts)


def check_traceability_with_llm(aide_client, record: Dict, seed_index: Dict,
                                 rec_idx: int) -> Optional[Dict]:
    """Use LLM to cross-reference synthetic record against its seed(s)."""
    # Gather seed + companion seeds
    seed_sys_id = record.get('seed_sys_id', '')
    companion_ids = record.get('companion_seed_sys_ids', [])
    if not isinstance(companion_ids, list):
        companion_ids = []

    all_seed_ids = [seed_sys_id] + companion_ids
    seed_texts = []
    for sid in all_seed_ids:
        if sid and sid in seed_index:
            seed_texts.append(f"--- SEED {sid[:12]}... (customer: {seed_index[sid].get('customer', 'unknown')}) ---\n"
                              + build_seed_text_for_traceability(seed_index[sid]))

    if not seed_texts:
        return None  # No seeds found, skip

    synthetic_text = build_synthetic_text_for_traceability(record)

    seeds_combined = '\n\n'.join(seed_texts)
    user_msg = (f"SYNTHETIC RECORD (#{record.get('number', '?')}):\n"
                f"{synthetic_text}\n\n"
                f"ORIGINAL SEED RECORD(S) IT WAS GENERATED FROM:\n"
                f"{seeds_combined}")

    # Truncate if too long
    if len(user_msg) > 12000:
        user_msg = user_msg[:12000] + "\n... [truncated]"

    messages = [
        {"role": "system", "content": [{"type": "text", "text": TRACEABILITY_PROMPT}]},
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
                    "temperature": 0.1,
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
            if isinstance(parsed, dict) and 'verdict' in parsed:
                parsed['record_index'] = rec_idx
                parsed['number'] = record.get('number', '')
                parsed['source_customer'] = record.get('source_customer', '')
                parsed['seed_sys_id'] = seed_sys_id
                parsed['seeds_checked'] = len(seed_texts)
                return parsed

        except (json.JSONDecodeError, Exception) as e:
            if attempt == MAX_RETRIES - 1:
                print(f"  Traceability check failed for record {rec_idx}: {str(e)[:100]}")

    return None


def run_traceability_check(records: List[Dict], sample_size: int = 50) -> List[Dict]:
    """Phase 3: Cross-reference synthetic records against seed records for PII leakage."""
    print("\n" + "=" * 60)
    print("PHASE 3: SEED-CROSS-REFERENCE PII TRACEABILITY")
    print("=" * 60)

    # Load seed records
    seed_index = load_seed_records()
    if not seed_index:
        print("Cannot run traceability check without seed records.")
        return []
    print(f"Loaded {len(seed_index)} seed records for cross-referencing")

    try:
        from aide import AIDE
        aide_client = AIDE()
    except Exception as e:
        print(f"ERROR: Cannot initialize AIDE client: {e}")
        return []

    # Sample records that have seed_sys_id
    import random
    random.seed(42)
    eligible = [i for i, r in enumerate(records) if r.get('seed_sys_id') in seed_index]
    sample_size = min(sample_size, len(eligible))
    sample_indices = sorted(random.sample(eligible, sample_size))

    print(f"Checking {sample_size} records against their original seeds...")
    print(f"Looking for: hostnames, error codes, serial numbers, KB IDs,")
    print(f"  team names, IPs, person names, verbatim phrases, internal codes")
    print(f"Estimated time: ~{sample_size * 4 / 60:.0f} minutes\n")

    results = []
    risk_counts = Counter()

    for i, rec_idx in enumerate(sample_indices):
        rec = records[rec_idx]
        cust = rec.get('source_customer', '?')
        print(f"  [{i+1}/{sample_size}] #{rec.get('number', '?')} (seed from {cust})...", end=' ')

        result = check_traceability_with_llm(aide_client, rec, seed_index, rec_idx)

        if result:
            results.append(result)
            verdict = result.get('verdict', '?')
            n_items = result.get('total_traceable', 0)
            risk_counts[verdict] += 1
            print(f"{verdict} ({n_items} traceable items)")
        else:
            print("SKIPPED")

        time.sleep(RATE_LIMIT_DELAY)

    # Summary
    if results:
        print(f"\n  Traceability Results ({len(results)} checked):")
        for v in ['CLEAN', 'LOW_RISK', 'MEDIUM_RISK', 'HIGH_RISK']:
            cnt = risk_counts.get(v, 0)
            print(f"    {v}: {cnt} ({100*cnt/len(results):.1f}%)")

        high_risk = [r for r in results if r.get('verdict') == 'HIGH_RISK']
        medium_risk = [r for r in results if r.get('verdict') == 'MEDIUM_RISK']
        if high_risk:
            print(f"\n  HIGH RISK records ({len(high_risk)}):")
            for hr in high_risk[:10]:
                print(f"    #{hr['number']} (customer={hr.get('source_customer','?')}): "
                      f"{hr.get('summary', '?')[:80]}")
        if medium_risk:
            print(f"\n  MEDIUM RISK records ({len(medium_risk)}):")
            for mr in medium_risk[:10]:
                print(f"    #{mr['number']}: {mr.get('summary', '?')[:80]}")

        # Aggregate traceable item types
        item_types = Counter()
        for r in results:
            for item in r.get('traceable_items', []):
                item_types[item.get('type', 'unknown')] += 1
        if item_types:
            print(f"\n  Traceable item types found:")
            for it, count in item_types.most_common():
                print(f"    {it}: {count}")

    return results


# ============================================================
# Problematic Record Identification
# ============================================================

def identify_problematic_records(records: List[Dict], rule_results: List[Dict],
                                  llm_results: List[Dict] = None) -> Dict:
    """
    Identify and classify problematic records.
    Returns a dict with fixable and regenerate lists.
    """
    print("\n" + "=" * 60)
    print("PROBLEMATIC RECORD IDENTIFICATION")
    print("=" * 60)

    # Build LLM index if available
    llm_index = {}
    if llm_results:
        for lr in llm_results:
            llm_index[lr.get('record_index', -1)] = lr

    fixable = []
    regenerate = []

    for rr in rule_results:
        idx = rr['record_index']
        tier = rr['tier']
        record = records[idx]

        if tier == 'PASS':
            # Check LLM score too if available
            llm = llm_index.get(idx)
            if llm and llm.get('weighted_average', 10) < LLM_THRESHOLD_FIXABLE:
                tier = 'FIXABLE'
            else:
                continue

        # Collect specific issues for repair instructions
        issue_details = []
        for severity, check_name, message in rr['issues']:
            issue_details.append({
                'check': check_name,
                'severity': severity,
                'message': message,
            })

        problem_record = {
            'record_index': idx,
            'number': record.get('number', ''),
            'category': record.get('category', ''),
            'priority': record.get('priority', ''),
            'rule_score': rr['rule_score'],
            'tier': tier,
            'issues': issue_details,
            'issue_summary': '; '.join(d['message'][:80] for d in issue_details[:5]),
        }

        # Add LLM judgment if available
        llm = llm_index.get(idx)
        if llm:
            problem_record['llm_score'] = llm.get('weighted_average', 0)
            problem_record['llm_verdict'] = llm.get('verdict', '?')
            problem_record['llm_top_issue'] = llm.get('top_issue', '')

        if tier == 'REGENERATE':
            regenerate.append(problem_record)
        else:
            fixable.append(problem_record)

    result = {
        'total_records': len(records),
        'total_pass': len(records) - len(fixable) - len(regenerate),
        'total_fixable': len(fixable),
        'total_regenerate': len(regenerate),
        'pass_rate': round(100 * (len(records) - len(fixable) - len(regenerate)) / len(records), 1),
        'fixable_records': fixable,
        'regenerate_records': regenerate,
    }

    print(f"\n  Total: {len(records)} records")
    print(f"    PASS:       {result['total_pass']} ({100*result['total_pass']/len(records):.1f}%)")
    print(f"    FIXABLE:    {len(fixable)} ({100*len(fixable)/len(records):.1f}%) — minor issues, can patch")
    print(f"    REGENERATE: {len(regenerate)} ({100*len(regenerate)/len(records):.1f}%) — need full re-generation")

    # Top issues in fixable records
    if fixable:
        fix_issue_types = Counter()
        for fr in fixable:
            for issue in fr['issues']:
                fix_issue_types[issue['check']] += 1
        print(f"\n  Most common fixable issues:")
        for it, count in fix_issue_types.most_common(5):
            print(f"    {it}: {count}")

    # Top issues in regenerate records
    if regenerate:
        regen_issue_types = Counter()
        for rr in regenerate:
            for issue in rr['issues']:
                regen_issue_types[issue['check']] += 1
        print(f"\n  Most common regeneration triggers:")
        for it, count in regen_issue_types.most_common(5):
            print(f"    {it}: {count}")

    return result


# ============================================================
# Validation Visualizations
# ============================================================

def plot_validation_results(rule_results: List[Dict], llm_results: List[Dict] = None,
                            traceability_results: List[Dict] = None):
    """Generate validation-specific visualizations."""
    os.makedirs(VIZ_DIR, exist_ok=True)
    print("\nGenerating validation visualizations...")

    # Plot V1: Rule-based score distribution
    scores = [r['rule_score'] for r in rule_results]
    tiers = [r['tier'] for r in rule_results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Histogram with tier coloring
    bins = list(range(0, 105, 5))
    ax1.hist(scores, bins=bins, color='#2196F3', edgecolor='white', alpha=0.85)
    ax1.axvline(THRESHOLD_PASS, color='green', linestyle='--', linewidth=2, label=f'PASS threshold ({THRESHOLD_PASS})')
    ax1.axvline(THRESHOLD_FIXABLE, color='orange', linestyle='--', linewidth=2, label=f'FIXABLE threshold ({THRESHOLD_FIXABLE})')
    ax1.axvline(np.mean(scores), color='red', linestyle=':', linewidth=2, label=f'Mean ({np.mean(scores):.1f})')
    ax1.set_xlabel('Rule-Based Score', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax1.set_title('Rule-Based Validation Score Distribution', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # Tier pie
    tier_counts = Counter(tiers)
    tier_labels = ['PASS', 'FIXABLE', 'REGENERATE']
    tier_values = [tier_counts.get(t, 0) for t in tier_labels]
    tier_colors = ['#4CAF50', '#FF9800', '#F44336']
    ax2.pie(tier_values, labels=[f'{l}\n({v})' for l, v in zip(tier_labels, tier_values)],
            autopct='%1.1f%%', colors=tier_colors,
            wedgeprops=dict(edgecolor='white', linewidth=2),
            textprops={'fontsize': 12, 'fontweight': 'bold'}, startangle=90)
    ax2.set_title('Record Quality Tiers', fontsize=13, fontweight='bold')

    fig.suptitle('Validation — Rule-Based Results', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    path = os.path.join(VIZ_DIR, 'val_01_rule_scores.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: val_01_rule_scores.png")

    # Plot V2: Issue type frequency
    issue_types = Counter()
    for r in rule_results:
        for _, check_name, _ in r['issues']:
            issue_types[check_name] += 1

    if issue_types:
        fig, ax = plt.subplots(figsize=(12, 6))
        labels = [k for k, _ in issue_types.most_common()]
        counts = [v for _, v in issue_types.most_common()]
        colors = ['#F44336' if c > len(rule_results) * 0.3 else '#FF9800' if c > len(rule_results) * 0.1 else '#4CAF50'
                  for c in counts]
        bars = ax.barh(range(len(labels)), counts, color=colors, edgecolor='white')
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=11)
        ax.set_xlabel('Number of Records with Issue', fontsize=12, fontweight='bold')
        ax.set_title('Validation — Issue Frequency by Check Type', fontsize=14, fontweight='bold', pad=15)
        for bar, count in zip(bars, counts):
            pct = 100 * count / len(rule_results)
            ax.text(bar.get_width() + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2,
                    f'{count} ({pct:.1f}%)', va='center', fontsize=10, fontweight='bold')
        ax.set_xlim(0, max(counts) * 1.25)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        fig.tight_layout()
        path = os.path.join(VIZ_DIR, 'val_02_issue_frequency.png')
        fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f"  Saved: val_02_issue_frequency.png")

    # Plot V3: Score by category
    cat_scores = defaultdict(list)
    for r in rule_results:
        cat_scores[r['category']].append(r['rule_score'])

    if cat_scores:
        fig, ax = plt.subplots(figsize=(14, 7))
        cats = sorted(cat_scores.keys(), key=lambda c: np.mean(cat_scores[c]))
        data = [cat_scores[c] for c in cats]
        bp = ax.boxplot(data, labels=cats, patch_artist=True, vert=False, widths=0.6)
        for patch in bp['boxes']:
            patch.set_facecolor('#2196F3')
            patch.set_alpha(0.6)
        ax.axvline(THRESHOLD_PASS, color='green', linestyle='--', alpha=0.5, label=f'PASS ({THRESHOLD_PASS})')
        ax.set_xlabel('Rule-Based Score', fontsize=12, fontweight='bold')
        ax.set_title('Validation — Score Distribution by Category', fontsize=14, fontweight='bold', pad=15)
        ax.legend(fontsize=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        fig.tight_layout()
        path = os.path.join(VIZ_DIR, 'val_03_score_by_category.png')
        fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f"  Saved: val_03_score_by_category.png")

    # Plot V4: LLM judge results (if available)
    if llm_results:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        # Dimension radar-like bar chart
        dim_avgs = {}
        for dim in DIMENSION_WEIGHTS:
            dim_scores = [r['scores'].get(dim, 0) for r in llm_results if 'scores' in r]
            if dim_scores:
                dim_avgs[dim] = np.mean(dim_scores)

        if dim_avgs:
            dims = list(dim_avgs.keys())
            avgs = [dim_avgs[d] for d in dims]
            weights = [DIMENSION_WEIGHTS[d] for d in dims]
            colors = ['#4CAF50' if a >= 7 else '#FF9800' if a >= 5 else '#F44336' for a in avgs]

            bars = ax1.barh(range(len(dims)), avgs, color=colors, edgecolor='white')
            ax1.set_yticks(range(len(dims)))
            ax1.set_yticklabels([f'{d} (w={weights[i]})' for i, d in enumerate(dims)], fontsize=10)
            ax1.set_xlabel('Average Score', fontsize=12, fontweight='bold')
            ax1.set_title('LLM Judge — Per-Dimension Scores', fontsize=13, fontweight='bold')
            ax1.set_xlim(0, 10.5)
            ax1.axvline(7, color='green', linestyle='--', alpha=0.5)
            for bar, avg in zip(bars, avgs):
                ax1.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                         f'{avg:.2f}', va='center', fontsize=10, fontweight='bold')
            ax1.spines['top'].set_visible(False)
            ax1.spines['right'].set_visible(False)

        # Verdict distribution
        verdicts = Counter(r.get('verdict', '?') for r in llm_results)
        v_labels = ['EXCELLENT', 'GOOD', 'ACCEPTABLE', 'POOR', 'FAIL']
        v_values = [verdicts.get(v, 0) for v in v_labels]
        v_colors = ['#1B5E20', '#4CAF50', '#FF9800', '#FF5722', '#D32F2F']
        ax2.bar(v_labels, v_values, color=v_colors, edgecolor='white', linewidth=1.5)
        ax2.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax2.set_title('LLM Judge — Verdict Distribution', fontsize=13, fontweight='bold')
        for i, v in enumerate(v_values):
            if v > 0:
                ax2.text(i, v + 0.3, str(v), ha='center', fontsize=11, fontweight='bold')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)

        fig.suptitle('Validation — LLM-as-a-Judge Results', fontsize=14, fontweight='bold', y=1.02)
        fig.tight_layout()
        path = os.path.join(VIZ_DIR, 'val_04_llm_judge.png')
        fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f"  Saved: val_04_llm_judge.png")

    # Plot V5: Traceability results (if available)
    if traceability_results:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        # Verdict distribution
        trace_verdicts = Counter(r.get('verdict', '?') for r in traceability_results)
        v_labels = ['CLEAN', 'LOW_RISK', 'MEDIUM_RISK', 'HIGH_RISK']
        v_values = [trace_verdicts.get(v, 0) for v in v_labels]
        v_colors = ['#4CAF50', '#8BC34A', '#FF9800', '#F44336']
        ax1.bar(v_labels, v_values, color=v_colors, edgecolor='white', linewidth=1.5)
        ax1.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax1.set_title('Traceability Verdict Distribution', fontsize=13, fontweight='bold')
        for i, v in enumerate(v_values):
            if v > 0:
                pct = 100 * v / len(traceability_results)
                ax1.text(i, v + 0.3, f'{v} ({pct:.0f}%)', ha='center', fontsize=11, fontweight='bold')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)

        # Traceable item types
        item_types = Counter()
        for r in traceability_results:
            for item in r.get('traceable_items', []):
                item_types[item.get('type', 'unknown')] += 1

        if item_types:
            it_labels = [k for k, _ in item_types.most_common(10)]
            it_counts = [v for _, v in item_types.most_common(10)]
            it_colors = ['#F44336' if c > 5 else '#FF9800' if c > 2 else '#4CAF50' for c in it_counts]
            bars = ax2.barh(range(len(it_labels)), it_counts, color=it_colors, edgecolor='white')
            ax2.set_yticks(range(len(it_labels)))
            ax2.set_yticklabels(it_labels, fontsize=10)
            ax2.set_xlabel('Occurrences', fontsize=12, fontweight='bold')
            ax2.set_title('Traceable Item Types Found', fontsize=13, fontweight='bold')
            for bar, count in zip(bars, it_counts):
                ax2.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                         str(count), va='center', fontsize=10, fontweight='bold')
            ax2.spines['top'].set_visible(False)
            ax2.spines['right'].set_visible(False)
        else:
            ax2.text(0.5, 0.5, 'No traceable items found!\nAll records are CLEAN.',
                     transform=ax2.transAxes, ha='center', va='center',
                     fontsize=14, fontweight='bold', color='#4CAF50')
            ax2.axis('off')

        fig.suptitle('Validation — Seed-Cross-Reference Traceability', fontsize=14, fontweight='bold', y=1.02)
        fig.tight_layout()
        path = os.path.join(VIZ_DIR, 'val_05_traceability.png')
        fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f"  Saved: val_05_traceability.png")


# ============================================================
# Main
# ============================================================

def run(use_llm=False, llm_sample_size=50, input_file=None):
    print("=" * 70)
    print("SYNTHETIC DATASET VALIDATION — V2 Pipeline")
    print("=" * 70)

    target_file = input_file or INPUT_FILE
    if not os.path.exists(target_file):
        print(f"ERROR: {target_file} not found. Run generate_synthetic.py first.")
        return

    # Load data
    with open(target_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    records = data.get('records', [])
    print(f"Loaded {len(records)} synthetic records from {os.path.basename(target_file)}")
    print(f"Thresholds: PASS >= {THRESHOLD_PASS}, FIXABLE >= {THRESHOLD_FIXABLE}, REGENERATE < {THRESHOLD_FIXABLE}")

    # Phase 1: Rule-based
    rule_results = run_rule_based_validation(records)

    # Phase 2: LLM judge (optional)
    llm_results = []
    if use_llm:
        llm_results = run_llm_judge(records, sample_size=llm_sample_size)

    # Phase 3: Seed-cross-reference traceability (optional, requires --llm)
    traceability_results = []
    if use_llm:
        traceability_results = run_traceability_check(records, sample_size=llm_sample_size)

    # Identify problematic records
    problematic = identify_problematic_records(records, rule_results, llm_results)

    # Generate visualizations
    plot_validation_results(rule_results, llm_results, traceability_results)

    # Save outputs
    print("\nSaving outputs...")

    # Full validation report
    report = {
        'validation_date': datetime.now().isoformat(),
        'total_records': len(records),
        'thresholds': {
            'pass': THRESHOLD_PASS,
            'fixable': THRESHOLD_FIXABLE,
        },
        'rule_based_results': rule_results,
        'llm_results': llm_results if llm_results else None,
        'traceability_results': traceability_results if traceability_results else None,
    }
    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"  Report: {REPORT_FILE}")

    # Traceability report (separate for easy review)
    if traceability_results:
        trace_report = {
            'validation_date': datetime.now().isoformat(),
            'records_checked': len(traceability_results),
            'seeds_file': SEEDS_FILE,
            'verdicts': dict(Counter(r.get('verdict', '?') for r in traceability_results)),
            'high_risk_records': [r for r in traceability_results if r.get('verdict') == 'HIGH_RISK'],
            'medium_risk_records': [r for r in traceability_results if r.get('verdict') == 'MEDIUM_RISK'],
            'all_results': traceability_results,
        }
        with open(TRACEABILITY_FILE, 'w', encoding='utf-8') as f:
            json.dump(trace_report, f, indent=2, ensure_ascii=False)
        print(f"  Traceability: {TRACEABILITY_FILE}")

    # Problematic records
    with open(PROBLEMATIC_FILE, 'w', encoding='utf-8') as f:
        json.dump(problematic, f, indent=2, ensure_ascii=False)
    print(f"  Problematic: {PROBLEMATIC_FILE}")

    # Summary
    scores = [r['rule_score'] for r in rule_results]
    summary = {
        'validation_date': datetime.now().isoformat(),
        'total_records': len(records),
        'rule_based': {
            'average_score': round(np.mean(scores), 1),
            'median_score': round(float(np.median(scores)), 1),
            'min_score': min(scores),
            'max_score': max(scores),
            'pass_count': sum(1 for r in rule_results if r['tier'] == 'PASS'),
            'fixable_count': sum(1 for r in rule_results if r['tier'] == 'FIXABLE'),
            'regenerate_count': sum(1 for r in rule_results if r['tier'] == 'REGENERATE'),
            'pass_rate': round(100 * sum(1 for r in rule_results if r['tier'] == 'PASS') / len(records), 1),
        },
        'llm_judge': None,
        'traceability': None,
        'problematic': {
            'total_fixable': problematic['total_fixable'],
            'total_regenerate': problematic['total_regenerate'],
        },
    }

    if llm_results:
        avgs = [r['weighted_average'] for r in llm_results if 'weighted_average' in r]
        summary['llm_judge'] = {
            'records_evaluated': len(llm_results),
            'average_score': round(np.mean(avgs), 2) if avgs else 0,
            'median_score': round(float(np.median(avgs)), 2) if avgs else 0,
            'model': MODEL_NAME,
        }

    if traceability_results:
        trace_verdicts = Counter(r.get('verdict', '?') for r in traceability_results)
        summary['traceability'] = {
            'records_checked': len(traceability_results),
            'clean': trace_verdicts.get('CLEAN', 0),
            'low_risk': trace_verdicts.get('LOW_RISK', 0),
            'medium_risk': trace_verdicts.get('MEDIUM_RISK', 0),
            'high_risk': trace_verdicts.get('HIGH_RISK', 0),
            'clean_rate': round(100 * trace_verdicts.get('CLEAN', 0) / len(traceability_results), 1),
        }

    with open(SUMMARY_FILE, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  Summary: {SUMMARY_FILE}")

    # Final summary
    print("\n" + "=" * 70)
    print("VALIDATION COMPLETE")
    print("=" * 70)
    print(f"Rule-based: avg={np.mean(scores):.1f}/100, pass_rate={summary['rule_based']['pass_rate']}%")
    print(f"Problematic: {problematic['total_fixable']} fixable + {problematic['total_regenerate']} regenerate")
    if llm_results:
        avgs = [r['weighted_average'] for r in llm_results]
        print(f"LLM Judge: avg={np.mean(avgs):.2f}/10 ({len(llm_results)} records evaluated)")
    if traceability_results:
        trace_verdicts = Counter(r.get('verdict', '?') for r in traceability_results)
        clean_pct = 100 * trace_verdicts.get('CLEAN', 0) / len(traceability_results)
        high_risk = trace_verdicts.get('HIGH_RISK', 0)
        print(f"Traceability: {clean_pct:.0f}% clean, {high_risk} high-risk ({len(traceability_results)} checked)")
    print(f"Output: {SYNTHETIC_DIR}")
    print("=" * 70)


if __name__ == '__main__':
    use_llm = '--llm' in sys.argv
    sample_size = LLM_SAMPLE_SIZE
    input_file = None

    for i, arg in enumerate(sys.argv):
        if arg == '--sample' and i + 1 < len(sys.argv):
            try:
                sample_size = int(sys.argv[i + 1])
            except ValueError:
                pass
        if arg == '--input' and i + 1 < len(sys.argv):
            input_file = sys.argv[i + 1]

    run(use_llm=use_llm, llm_sample_size=sample_size, input_file=input_file)
