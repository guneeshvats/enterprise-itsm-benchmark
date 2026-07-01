"""
Quick scan: Check if category, subcategory, assignment_group exist in raw AIDE prompts.
Scans a sample of raw_incidents.json files and searches the prompt text.

Run on AIDE:
  python check_raw_fields.py
"""

import os
import json
import re
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, 'raw_data')

SEARCH_FIELDS = [
    # Classification
    'category', 'subcategory', 'sub_category', 'sub-category',
    'assignment_group', 'assignment group', 'assigned_group',
    # People
    'assigned_to', 'caller_id', 'contact_type', 'opened_by', 'resolved_by',
    # State & Resolution
    'state', 'resolution_code', 'close_notes', 'close_code', 'closure_code',
    # Timestamps
    'closed_at', 'opened_at', 'resolved_at', 'sys_created_on',
    # Identification
    'number', 'incident_number',
    # KB & Related
    'knowledge', 'KB', 'kb_article', 'knowledge_base', 'related_kb',
    'related_incident', 'parent_incident', 'problem_id', 'change_request',
    # Location & Org
    'location', 'department', 'company', 'business_unit',
    # Technical
    'configuration_item', 'cmdb_ci', 'business_service', 'service_offering',
    'error', 'error_message', 'root_cause', 'workaround',
    # Escalation & SLA
    'escalation', 'escalated', 'reassignment_count', 'reopen_count',
    'sla_breach', 'breach',
    # Severity
    'severity',
]


def scan_prompt_for_fields(prompt_text):
    """Search prompt text for known ITSM field names."""
    prompt_lower = prompt_text.lower()
    found = {}
    for field in SEARCH_FIELDS:
        if field.lower() in prompt_lower:
            # Try to extract the value after the field name
            pattern = rf'{re.escape(field)}\s*[:=]\s*(.+?)(?:\\n|\n|$)'
            match = re.search(pattern, prompt_text, re.IGNORECASE)
            if match:
                found[field] = match.group(1).strip()[:200]
            else:
                found[field] = '<present but value not parsed>'
    return found


def run():
    print("=" * 70)
    print("RAW DATA FIELD SCAN")
    print("=" * 70)

    if not os.path.exists(RAW_DIR):
        print(f"ERROR: {RAW_DIR} not found")
        return

    customers = sorted([d for d in os.listdir(RAW_DIR)
                        if os.path.isdir(os.path.join(RAW_DIR, d))])
    print(f"Customers found: {len(customers)}")

    field_presence = Counter()  # field -> number of customers where it appears
    field_examples = {}         # field -> first example value
    total_prompts_scanned = 0
    field_prompt_count = Counter()  # field -> number of prompts where found

    sample_customers = customers[:20]  # scan first 20 customers
    print(f"Scanning {len(sample_customers)} customers (up to 5 records each)...\n")

    for cust in sample_customers:
        raw_file = os.path.join(RAW_DIR, cust, 'raw_incidents.json')
        if not os.path.exists(raw_file):
            continue

        with open(raw_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        records = data.get('records', [])
        if not records:
            continue

        sample = records[:5]
        cust_fields_found = set()

        for rec in sample:
            prompt = str(rec.get('prompt', '') or '')
            response = str(rec.get('response', '') or '')
            combined = prompt + '\n' + response
            if not combined.strip():
                continue

            total_prompts_scanned += 1
            found = scan_prompt_for_fields(combined)

            for field, value in found.items():
                field_prompt_count[field] += 1
                cust_fields_found.add(field)
                if field not in field_examples:
                    field_examples[field] = {'customer': cust, 'value': value}

        for f in cust_fields_found:
            field_presence[f] += 1

    # Print results
    print(f"Total prompts scanned: {total_prompts_scanned}")
    print(f"\n{'Field':<25} {'Customers':<12} {'Prompts':<10} {'Example Value'}")
    print("-" * 90)

    for field in SEARCH_FIELDS:
        n_cust = field_presence.get(field, 0)
        n_prompt = field_prompt_count.get(field, 0)
        example = field_examples.get(field, {}).get('value', '-')[:60]
        marker = " <<<" if n_prompt > 0 else ""
        print(f"{field:<25} {n_cust:<12} {n_prompt:<10} {example}{marker}")

    # Print a raw prompt snippet for manual inspection
    print("\n" + "=" * 70)
    print("SAMPLE PROMPT SNIPPET (first 3000 chars of first record):")
    print("=" * 70)
    for cust in customers[:3]:
        raw_file = os.path.join(RAW_DIR, cust, 'raw_incidents.json')
        if not os.path.exists(raw_file):
            continue
        with open(raw_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        records = data.get('records', [])
        if records:
            prompt = str(records[0].get('prompt', ''))
            print(f"\n--- {cust} ---")
            print(prompt[:3000])
            print("...\n")
            break


if __name__ == '__main__':
    run()
