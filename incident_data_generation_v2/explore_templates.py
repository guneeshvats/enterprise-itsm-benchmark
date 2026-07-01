"""
Template Explorer for ITSM Incident Summarization Prompts
=========================================================
Purpose: Explore prompt/response templates across all skill_application_versions
         to understand structure for rule-based field extraction.

Run this on AIDE JupyterHub. It will:
1. Pick 1 representative customer per skill_application_version
2. Pull 2-3 sample records per version
3. Print FULL prompt and FULL response for each
4. Identify common template patterns and field injection points

Output: Printed to console (copy/screenshot for analysis)

NOTE: aide.read_customer_data() returns a pandas DataFrame, not a list of dicts.
"""

import json
import pandas as pd
from collections import defaultdict
from aide import AIDE

aide = AIDE()

# ============================================================
# Representative customers per version (1 per version, picked 
# for having enough rows to get good samples)
# ============================================================
VERSION_REPRESENTATIVES = {
    '6.0.5': 'ashcompanies',        # 1393 rows
    '6.1.3': 'leaguedata',          # 990 rows
    '8.0.0': 'nationalvisiondev',   # 8 rows
    '8.1.0': 'junipernetworks',     # 89 rows
    '8.2.0': 'carislifesciencesdev',# 195 rows
    '9.0.1': 'stagingtp',           # 69 rows
    '9.0.3': 'hnaprod',             # 1586 rows
    '10.0.0': 'nba',                # 17 rows
    '11.1.4': 'modernatxtest',      # 427 rows
    '11.2.0': 'kearney',            # 1384 rows
    '12.0.6': 'ltcg',               # 755 rows
    '12.1.1': 'cscglobal',          # 385 rows
}

TABLE = 'sys_generative_ai_log_ext_staging'

# Columns to pull (no masked_customer_name — that's a parameter, not a column)
COLUMNS = [
    'prompt', 'response', 'skill_config_id', 'skill_application_version',
    'sys_created_on'
]

print("=" * 100)
print("TEMPLATE EXPLORER — ITSM Incident Summarization")
print("=" * 100)
print(f"\nExploring {len(VERSION_REPRESENTATIVES)} skill_application_versions")
print(f"Columns: {COLUMNS}\n")

# ============================================================
# STEP 1: Pull samples for each version
# ============================================================
all_samples = {}  # version -> list of dicts
errors = []

for version, customer in VERSION_REPRESENTATIVES.items():
    print(f"\n{'='*80}")
    print(f"VERSION: {version} | CUSTOMER: {customer}")
    print(f"{'='*80}")
    
    try:
        # read_customer_data returns a pandas DataFrame
        df = aide.read_customer_data(
            masked_customer_name=customer,
            table_name=TABLE,
            limit=50,
            columns=COLUMNS
        )
        
        print(f"  Raw rows fetched: {len(df)}")
        print(f"  Columns returned: {list(df.columns)}")
        
        if len(df) == 0:
            print(f"  ⚠️ No data returned for {customer}")
            errors.append((version, customer, "Empty DataFrame"))
            continue
        
        # Show unique skill_config_id values for debugging
        if 'skill_config_id' in df.columns:
            unique_skills = df['skill_config_id'].unique()
            print(f"  Available skill_config_ids: {list(unique_skills)}")
            
            # Filter to Incident summarization
            df_inc = df[df['skill_config_id'] == 'Incident summarization']
            
            if len(df_inc) == 0:
                # Try case-insensitive
                df_inc = df[df['skill_config_id'].astype(str).str.lower().str.contains('incident')]
            
            if len(df_inc) == 0:
                print(f"  ⚠️ No Incident summarization rows found")
                errors.append((version, customer, "No incident rows"))
                continue
        else:
            print(f"  ⚠️ No skill_config_id column — using all rows")
            df_inc = df
        
        print(f"  Incident summarization rows: {len(df_inc)}")
        
        # Take up to 2 samples, convert to dicts
        samples = df_inc.head(2).to_dict('records')
        all_samples[version] = samples
        
        for i, record in enumerate(samples):
            prompt = str(record.get('prompt', '') or '')
            response = str(record.get('response', '') or '')
            
            print(f"\n{'─'*60}")
            print(f"  SAMPLE {i+1} of {len(samples)}")
            print(f"  Version: {record.get('skill_application_version', 'N/A')}")
            print(f"  Created: {record.get('sys_created_on', 'N/A')}")
            print(f"{'─'*60}")
            
            # Print FULL prompt
            print(f"\n  ┌── PROMPT (len={len(prompt)}) ──")
            # Print in chunks to avoid truncation
            chunk_size = 500
            for j in range(0, len(prompt), chunk_size):
                chunk = prompt[j:j+chunk_size]
                print(f"  │ {chunk}")
            print(f"  └── END PROMPT ──")
            
            # Print FULL response
            print(f"\n  ┌── RESPONSE (len={len(response)}) ──")
            for j in range(0, len(response), chunk_size):
                chunk = response[j:j+chunk_size]
                print(f"  │ {chunk}")
            print(f"  └── END RESPONSE ──")
            
            # Quick analysis
            print(f"\n  📊 Quick Analysis:")
            print(f"     Prompt length: {len(prompt)} chars")
            print(f"     Response length: {len(response)} chars")
            print(f"     Prompt first 100 chars: {prompt[:100]!r}")
            print(f"     Response first 100 chars: {response[:100]!r}")
            
            # Check for common field patterns in prompt
            field_keywords = [
                'short_description', 'description', 'category', 'subcategory',
                'priority', 'urgency', 'impact', 'assignment_group', 'state',
                'opened_by', 'assigned_to', 'resolved_by', 'close_notes',
                'resolution_notes', 'work_notes', 'comments', 'caller_id',
                'contact_type', 'location', 'business_service', 'cmdb_ci',
                'number', 'sys_id', 'opened_at', 'resolved_at', 'closed_at',
                'severity', 'escalation', 'reassignment_count', 'sla_due'
            ]
            found_in_prompt = [kw for kw in field_keywords if kw.lower() in prompt.lower()]
            found_in_response = [kw for kw in field_keywords if kw.lower() in response.lower()]
            
            print(f"     Fields found in PROMPT: {found_in_prompt}")
            print(f"     Fields found in RESPONSE: {found_in_response}")
            
    except Exception as e:
        print(f"  ❌ Error: {e}")
        import traceback
        traceback.print_exc()
        errors.append((version, customer, str(e)))

# ============================================================
# STEP 2: Summary
# ============================================================
print(f"\n\n{'='*100}")
print("SUMMARY")
print(f"{'='*100}")
print(f"\nVersions explored: {len(all_samples)}/{len(VERSION_REPRESENTATIVES)}")
print(f"Errors: {len(errors)}")

if errors:
    print(f"\n⚠️ Errors:")
    for v, c, e in errors:
        print(f"   {v} ({c}): {e}")

print(f"\n📋 Template Fingerprints (first 100 chars of prompt):")
for version, samples in sorted(all_samples.items()):
    if samples:
        fp = str(samples[0].get('prompt', ''))[:100]
        print(f"   {version}: {fp!r}")

print(f"\n📋 Response Fingerprints (first 100 chars of response):")
for version, samples in sorted(all_samples.items()):
    if samples:
        fp = str(samples[0].get('response', ''))[:100]
        print(f"   {version}: {fp!r}")

print(f"\n✅ Done. Review the output above to identify template patterns.")
print(f"   Share screenshots with me and I'll build the rule-based parser.")
