"""
Post-Extraction Validator — V2 Pipeline
=========================================
Validates extracted incident data BEFORE standardization.
Filters out low-quality records and produces a clean dataset.

Input:  extracted_data/_master_extracted.json
Output: extracted_data/_validated_extracted.json  (clean records only)
        extracted_data/_validation_report.json    (stats & issues)

Quality gates:
  1. Must have short_description OR issue_summary
  2. Must have priority
  3. Must not be a duplicate (by sys_id)
  4. Must have minimum content length
  5. Response must not be None/empty
"""

import os
import re
import json
import sys
from datetime import datetime
from collections import Counter, defaultdict
from typing import Dict, List, Any


# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXTRACTED_DIR = os.path.join(BASE_DIR, 'extracted_data')
MASTER_FILE = os.path.join(EXTRACTED_DIR, '_master_extracted.json')
VALIDATED_FILE = os.path.join(EXTRACTED_DIR, '_validated_extracted.json')
REPORT_FILE = os.path.join(EXTRACTED_DIR, '_validation_report.json')


# ============================================================
# Priority normalization map
# ============================================================
PRIORITY_MAP = {
    '1': 'P1-Critical',
    '2': 'P2-High',
    '3': 'P3-Moderate',
    '4': 'P4-Low',
    '5': 'P5-Planning',
    'p1': 'P1-Critical',
    'p2': 'P2-High',
    'p3': 'P3-Moderate',
    'p4': 'P4-Low',
    'p5': 'P5-Planning',
    '1 - critical': 'P1-Critical',
    '2 - high': 'P2-High',
    '3 - moderate': 'P3-Moderate',
    '3 - normal': 'P3-Moderate',
    '4 - low': 'P4-Low',
    '5 - planning': 'P5-Planning',
    'critical': 'P1-Critical',
    'high': 'P2-High',
    'moderate': 'P3-Moderate',
    'normal': 'P3-Moderate',
    'low': 'P4-Low',
    'planning': 'P5-Planning',
}


def normalize_priority(raw_priority: str) -> str:
    """Normalize priority string to standard format."""
    if not raw_priority:
        return None
    
    raw = raw_priority.strip().lower()
    
    # Direct lookup
    if raw in PRIORITY_MAP:
        return PRIORITY_MAP[raw]
    
    # Try extracting the number
    num_match = re.search(r'(\d)', raw)
    if num_match:
        num = num_match.group(1)
        if num in PRIORITY_MAP:
            return PRIORITY_MAP[num]
    
    # Try matching keywords
    for key, val in PRIORITY_MAP.items():
        if key in raw:
            return val
    
    return raw_priority.strip()  # Return as-is if can't normalize


def validate_record(record: Dict) -> Dict:
    """
    Validate a single extracted record.
    Returns dict with 'valid' bool, 'issues' list, and 'cleaned' record.
    """
    issues = []
    
    # --- Gate 1: Must have short_description or issue_summary ---
    has_short_desc = bool(record.get('short_description'))
    has_issue_summary = bool(record.get('issue_summary'))
    
    if not has_short_desc and not has_issue_summary:
        issues.append('missing_description')
    
    # --- Gate 2: Must have priority ---
    raw_priority = record.get('priority')
    if not raw_priority:
        issues.append('missing_priority')
    
    # --- Gate 3: Response must not be None ---
    if record.get('response_is_none', False):
        issues.append('null_response')
    
    # --- Gate 4: Minimum content length ---
    short_desc = record.get('short_description') or ''
    issue_summary = record.get('issue_summary') or ''
    combined_desc = short_desc + issue_summary
    if len(combined_desc) < 10:
        issues.append('too_short')
    
    # --- Gate 5: Must have some response content ---
    has_response_content = any([
        record.get('issue_summary'),
        record.get('key_actions_taken'),
        record.get('resolution'),
    ])
    if not has_response_content:
        issues.append('no_response_content')
    
    # --- Normalize priority ---
    normalized_priority = normalize_priority(raw_priority) if raw_priority else None
    
    # --- Build cleaned record ---
    cleaned = dict(record)
    cleaned['priority_normalized'] = normalized_priority
    cleaned['validation_issues'] = issues
    cleaned['is_valid'] = len(issues) == 0
    
    return {
        'valid': len(issues) == 0,
        'issues': issues,
        'cleaned': cleaned
    }


def run_validation():
    """Run validation on all extracted records."""
    print("=" * 70)
    print("POST-EXTRACTION VALIDATION — V2 Pipeline")
    print("=" * 70)
    
    # Load master file
    if not os.path.exists(MASTER_FILE):
        print(f"ERROR: {MASTER_FILE} not found. Run rule_based_extractor.py first.")
        return
    
    print(f"Loading: {MASTER_FILE}")
    with open(MASTER_FILE, 'r', encoding='utf-8') as f:
        master = json.load(f)
    
    records = master.get('records', [])
    print(f"Total input records: {len(records)}")
    print("=" * 70)
    
    # --- Dedup by sys_id ---
    seen_ids = set()
    deduped = []
    dup_count = 0
    for rec in records:
        sid = rec.get('sys_id')
        if sid and sid in seen_ids:
            dup_count += 1
            continue
        if sid:
            seen_ids.add(sid)
        deduped.append(rec)
    
    print(f"After dedup: {len(deduped)} records ({dup_count} duplicates removed)")
    
    # --- Validate each record ---
    valid_records = []
    invalid_records = []
    issue_counter = Counter()
    priority_dist = Counter()
    version_dist = Counter()
    customer_dist = Counter()
    quality_dist = Counter()
    
    for rec in deduped:
        result = validate_record(rec)
        
        if result['valid']:
            valid_records.append(result['cleaned'])
            p = result['cleaned'].get('priority_normalized', 'Unknown')
            priority_dist[p] += 1
        else:
            invalid_records.append(result['cleaned'])
            for issue in result['issues']:
                issue_counter[issue] += 1
        
        v = rec.get('skill_application_version', 'unknown')
        version_dist[v] += 1
        c = rec.get('customer', 'unknown')
        customer_dist[c] += 1
        q = rec.get('extraction_quality_score', 0)
        if q >= 7:
            quality_dist['high'] += 1
        elif q >= 4:
            quality_dist['medium'] += 1
        else:
            quality_dist['low'] += 1
    
    print(f"\nValidation results:")
    print(f"  Valid:   {len(valid_records)} ({100*len(valid_records)/len(deduped):.1f}%)")
    print(f"  Invalid: {len(invalid_records)} ({100*len(invalid_records)/len(deduped):.1f}%)")
    
    print(f"\nIssue breakdown:")
    for issue, count in issue_counter.most_common():
        print(f"  {issue}: {count}")
    
    print(f"\nPriority distribution (valid records):")
    for p in sorted(priority_dist.keys()):
        print(f"  {p}: {priority_dist[p]}")
    
    print(f"\nVersion distribution (all records):")
    for v in sorted(version_dist.keys()):
        print(f"  v{v}: {version_dist[v]}")
    
    print(f"\nTop 10 customers by record count:")
    for c, count in customer_dist.most_common(10):
        print(f"  {c}: {count}")
    
    # --- Field completeness ---
    field_names = [
        'short_description', 'description', 'priority', 'severity',
        'urgency', 'impact', 'state', 'incident_number',
        'issue_summary', 'key_actions_taken', 'resolution',
        'affected_ci', 'impacted_services', 'error_messages',
        'sla_info', 'breach_info', 'breached_slas', 'kb_articles',
        'notification',
    ]
    print(f"\nField completeness (valid records):")
    for field in field_names:
        filled = sum(1 for r in valid_records if r.get(field))
        pct = 100 * filled / len(valid_records) if valid_records else 0
        bar = '#' * int(pct / 5) + '.' * (20 - int(pct / 5))
        print(f"  {field:30s} {filled:5d}/{len(valid_records)} ({pct:5.1f}%) [{bar}]")
    
    # --- Save validated file ---
    validated_output = {
        'validation_date': datetime.now().isoformat(),
        'input_records': len(records),
        'after_dedup': len(deduped),
        'valid_records': len(valid_records),
        'invalid_records': len(invalid_records),
        'records': valid_records
    }
    
    with open(VALIDATED_FILE, 'w', encoding='utf-8') as f:
        json.dump(validated_output, f, indent=2, ensure_ascii=False)
    
    # --- Save validation report ---
    report = {
        'validation_date': datetime.now().isoformat(),
        'input_records': len(records),
        'after_dedup': len(deduped),
        'duplicates_removed': dup_count,
        'valid_records': len(valid_records),
        'invalid_records': len(invalid_records),
        'pass_rate': f"{100*len(valid_records)/len(deduped):.1f}%",
        'issue_counts': dict(issue_counter.most_common()),
        'priority_distribution': dict(priority_dist),
        'version_distribution': dict(version_dist),
        'quality_distribution': dict(quality_dist),
        'top_customers': dict(customer_dist.most_common(20)),
        'field_completeness': {
            field: {
                'count': sum(1 for r in valid_records if r.get(field)),
                'pct': round(100 * sum(1 for r in valid_records if r.get(field)) / len(valid_records), 1) if valid_records else 0
            }
            for field in field_names
        }
    }
    
    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'=' * 70}")
    print(f"Validated file: {VALIDATED_FILE}")
    print(f"Report file: {REPORT_FILE}")
    print(f"{'=' * 70}")
    
    return report


if __name__ == '__main__':
    run_validation()
