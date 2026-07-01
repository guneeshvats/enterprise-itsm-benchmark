"""
Rationalize KB References — KB & Relationships Pipeline (Step A1)
==================================================================
Uses GPT-5.2 to cluster incidents by shared root cause within each
category×subcategory group, then assigns shared KB article IDs to
each cluster. This replaces the random, independent KB IDs that were
generated during synthetic data creation.

Algorithm:
  1. Load all 1000 synthetic incidents
  2. Group by category × subcategory (~30-40 groups)
  3. For each group, send all incidents to GPT-5.2 asking it to cluster
     them by shared root cause pattern
  4. Assign shared KB IDs to each LLM-identified cluster
  5. Randomly assign 10-15% of incidents NO KB article (novel scenarios)
  6. Update related_kb_articles in all records
  7. Save updated dataset + KB→incident mapping

Input:  ../data_generation_v2/synthetic_data/_synthetic_dataset_fixed.json
Output: kb_data/_kb_incident_mapping.json
        ../data_generation_v2/synthetic_data/_synthetic_dataset_kb.json

Run on AIDE:
  python rationalize_kb_refs.py              # Full run
  python rationalize_kb_refs.py --test       # Test with 1 group
  python rationalize_kb_refs.py --input <path>  # Custom input file
"""

import os
import sys
import json
import time
import random
import hashlib
import traceback
from datetime import datetime
from collections import defaultdict, Counter
from typing import Dict, List, Any, Optional, Tuple


# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_GEN_DIR = os.path.join(os.path.dirname(BASE_DIR), 'incident_data_generation_v2')
SYNTHETIC_DIR = os.path.join(DATA_GEN_DIR, 'synthetic_data')
DEFAULT_INPUT = os.path.join(SYNTHETIC_DIR, '_synthetic_dataset_fixed.json')
KB_DATA_DIR = os.path.join(BASE_DIR, 'kb_data')
OUTPUT_DATASET = os.path.join(SYNTHETIC_DIR, '_synthetic_dataset_kb.json')
MAPPING_FILE = os.path.join(KB_DATA_DIR, '_kb_incident_mapping.json')
CLUSTERING_LOG = os.path.join(KB_DATA_DIR, '_root_cause_clusters.json')

# ============================================================
# LLM Config
# ============================================================
MODEL_NAME = 'gpt-5.2'
RATE_LIMIT_DELAY = 1.5
MAX_RETRIES = 3
NO_KB_FRACTION = 0.12  # 12% of incidents get no KB article

# ============================================================
# KB ID generation
# ============================================================
KB_ID_COUNTER = {'value': 100000}


def generate_kb_id() -> str:
    """Generate a unique KB article ID in ServiceNow format."""
    KB_ID_COUNTER['value'] += 1
    return f"KB{KB_ID_COUNTER['value']:07d}"


# ============================================================
# LLM helpers
# ============================================================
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


def parse_json_from_response(content: str) -> Optional[Any]:
    """Parse JSON from LLM response, handling code blocks."""
    if not content:
        return None
    content = content.strip()

    # Strip markdown code blocks
    if content.startswith('```'):
        lines = content.split('\n')
        # Remove first line (```json or ```)
        lines = lines[1:]
        # Remove last line if it's ```
        if lines and lines[-1].strip() == '```':
            lines = lines[:-1]
        content = '\n'.join(lines).strip()

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        # Try to find JSON object or array in the text
        import re
        # Try object
        match = re.search(r'\{[\s\S]*\}', content)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        # Try array
        match = re.search(r'\[[\s\S]*\]', content)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return None


# ============================================================
# Clustering prompt
# ============================================================
CLUSTERING_SYSTEM_PROMPT = """You are an expert ITSM analyst who groups incidents by shared root cause patterns.
You will receive a list of incidents (all from the same category/subcategory). 
Your job is to identify groups of incidents that share the SAME underlying root cause — meaning a single KB article could cover all incidents in the group.

Rules:
- Two incidents share a root cause if a single KB article's resolution would fix BOTH
- Be SPECIFIC about what the shared root cause is (not just "software issue")
- Incidents with truly unique root causes should be in their own singleton cluster
- Aim for clusters of 2-10 incidents. If a group would exceed 12, split it into more specific sub-groups
- Each incident must appear in EXACTLY one cluster"""

CLUSTERING_USER_PROMPT = """Here are {n} incidents in category "{category}" / subcategory "{subcategory}".
Group them by shared root cause pattern.

INCIDENTS:
{incidents_text}

RESPOND WITH EXACTLY THIS JSON FORMAT:
{{
  "clusters": [
    {{
      "cluster_name": "Brief name for the root cause pattern",
      "root_cause_description": "1-2 sentence description of the shared root cause",
      "incident_numbers": ["INC0012345", "INC0067890", ...]
    }},
    ...
  ]
}}

Every incident number from the input must appear in exactly one cluster. Return ONLY the JSON."""


def build_incident_summary_for_clustering(rec: Dict, idx: int) -> str:
    """Build a concise summary of an incident for clustering."""
    number = rec.get('number', f'IDX_{idx}')
    sd = rec.get('short_description', '')[:100]
    rc = rec.get('root_cause', '')[:150]
    cn = rec.get('close_notes', '')[:100]
    em = rec.get('error_messages', '')[:80]
    aci = rec.get('affected_ci', '')[:60]

    parts = [f"  {number}: {sd}"]
    if rc:
        parts.append(f"    root_cause: {rc}")
    if cn:
        parts.append(f"    close_notes: {cn}")
    if em:
        parts.append(f"    error_messages: {em}")
    if aci:
        parts.append(f"    affected_ci: {aci}")
    return '\n'.join(parts)


def cluster_group_with_llm(aide_client, category: str, subcategory: str,
                           group_records: List[Tuple[int, Dict]]) -> Optional[Dict]:
    """Send a category×subcategory group to LLM for root cause clustering."""

    # Build incidents text
    incident_summaries = []
    for global_idx, rec in group_records:
        summary = build_incident_summary_for_clustering(rec, global_idx)
        incident_summaries.append(summary)

    incidents_text = '\n\n'.join(incident_summaries)

    user_msg = CLUSTERING_USER_PROMPT.format(
        n=len(group_records),
        category=category,
        subcategory=subcategory,
        incidents_text=incidents_text,
    )

    # Check token budget — if group is very large, split into chunks
    # Rough estimate: ~100 tokens per incident summary
    if len(group_records) > 60:
        print(f"    Large group ({len(group_records)}), splitting into sub-batches...")
        return cluster_large_group(aide_client, category, subcategory, group_records)

    messages = [
        {"role": "system", "content": [{"type": "text", "text": CLUSTERING_SYSTEM_PROMPT}]},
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
                    "max_completion_tokens": 4000,
                }
            )

            content = extract_content_from_response(response)
            parsed = parse_json_from_response(content)

            if parsed and isinstance(parsed, dict) and 'clusters' in parsed:
                clusters = parsed['clusters']
                # Validate: every incident number appears exactly once
                all_numbers_in = set(rec.get('number', '') for _, rec in group_records)
                all_numbers_out = set()
                for cl in clusters:
                    for num in cl.get('incident_numbers', []):
                        all_numbers_out.add(num)

                missing = all_numbers_in - all_numbers_out
                if missing:
                    print(f"    WARNING: {len(missing)} incidents missing from clusters, adding as singletons")
                    for num in missing:
                        clusters.append({
                            'cluster_name': f'Unique: {num}',
                            'root_cause_description': 'Unique incident not grouped by LLM',
                            'incident_numbers': [num],
                        })

                return parsed

        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                print(f"    FAILED after {MAX_RETRIES} attempts: {str(e)[:80]}")
                traceback.print_exc()

    return None


def cluster_large_group(aide_client, category: str, subcategory: str,
                        group_records: List[Tuple[int, Dict]]) -> Optional[Dict]:
    """Handle groups with >60 incidents by splitting into sub-batches."""
    batch_size = 50
    all_clusters = []

    for start in range(0, len(group_records), batch_size):
        batch = group_records[start:start + batch_size]
        print(f"    Sub-batch {start // batch_size + 1}: {len(batch)} incidents...")
        result = cluster_group_with_llm.__wrapped__(aide_client, category, subcategory, batch) \
            if hasattr(cluster_group_with_llm, '__wrapped__') else None

        # Direct LLM call for sub-batch (avoid recursion)
        incident_summaries = []
        for global_idx, rec in batch:
            summary = build_incident_summary_for_clustering(rec, global_idx)
            incident_summaries.append(summary)

        incidents_text = '\n\n'.join(incident_summaries)
        user_msg = CLUSTERING_USER_PROMPT.format(
            n=len(batch), category=category, subcategory=subcategory,
            incidents_text=incidents_text,
        )

        messages = [
            {"role": "system", "content": [{"type": "text", "text": CLUSTERING_SYSTEM_PROMPT}]},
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
                        "max_completion_tokens": 4000,
                    }
                )
                content = extract_content_from_response(response)
                parsed = parse_json_from_response(content)
                if parsed and isinstance(parsed, dict) and 'clusters' in parsed:
                    all_clusters.extend(parsed['clusters'])
                    break
            except Exception as e:
                if attempt == MAX_RETRIES - 1:
                    print(f"    Sub-batch FAILED: {str(e)[:80]}")
                    # Add all as singletons
                    for _, rec in batch:
                        all_clusters.append({
                            'cluster_name': f"Unique: {rec.get('number', '?')}",
                            'root_cause_description': 'Failed to cluster',
                            'incident_numbers': [rec.get('number', '')],
                        })

        time.sleep(RATE_LIMIT_DELAY)

    return {'clusters': all_clusters}


# ============================================================
# KB Assignment
# ============================================================
def assign_kb_ids(all_clusters: Dict[str, List[Dict]], records: List[Dict],
                  no_kb_fraction: float = NO_KB_FRACTION) -> Tuple[Dict, List[Dict]]:
    """
    Assign KB IDs to clustered incidents.
    Returns:
      - kb_mapping: {kb_id: {cluster_name, root_cause, category, subcategory, incident_numbers}}
      - records: updated with new related_kb_articles
    """
    # Build number→index lookup
    num_to_idx = {}
    for i, rec in enumerate(records):
        num_to_idx[rec.get('number', '')] = i

    kb_mapping = {}
    incident_kb_assignments = {}  # number → [kb_ids]

    # Assign KB IDs per cluster
    for group_key, clusters in all_clusters.items():
        cat, subcat = group_key.split(' | ', 1) if ' | ' in group_key else (group_key, 'General')

        for cluster in clusters:
            incident_numbers = cluster.get('incident_numbers', [])
            cluster_name = cluster.get('cluster_name', 'Unknown')
            root_cause_desc = cluster.get('root_cause_description', '')

            if len(incident_numbers) == 0:
                continue

            # Each cluster gets 1 KB article (large clusters get 2)
            n_kbs = 2 if len(incident_numbers) >= 8 else 1
            kb_ids = [generate_kb_id() for _ in range(n_kbs)]

            for kb_id in kb_ids:
                kb_mapping[kb_id] = {
                    'kb_id': kb_id,
                    'cluster_name': cluster_name,
                    'root_cause_description': root_cause_desc,
                    'category': cat,
                    'subcategory': subcat,
                    'incident_numbers': incident_numbers,
                    'incident_count': len(incident_numbers),
                }

            for num in incident_numbers:
                if num not in incident_kb_assignments:
                    incident_kb_assignments[num] = []
                incident_kb_assignments[num].extend(kb_ids)

    # Determine which incidents get NO KB article (novel scenarios)
    all_incident_numbers = list(incident_kb_assignments.keys())
    n_no_kb = int(len(records) * no_kb_fraction)
    # Prefer singletons for no-KB assignment (they're already unique)
    singletons = [num for num, kbs in incident_kb_assignments.items()
                  if len(kbs) == 1]
    non_singletons = [num for num in all_incident_numbers if num not in singletons]

    # Take no-KB candidates: mostly singletons, some from small clusters
    random.shuffle(singletons)
    random.shuffle(non_singletons)
    no_kb_candidates = singletons[:int(n_no_kb * 0.7)] + non_singletons[:int(n_no_kb * 0.3)]
    no_kb_set = set(no_kb_candidates[:n_no_kb])

    print(f"\n  Assigning NO KB article to {len(no_kb_set)} incidents ({len(no_kb_set)/len(records)*100:.1f}%)")

    # Update records
    updated_count = 0
    for i, rec in enumerate(records):
        num = rec.get('number', '')
        if num in no_kb_set:
            rec['related_kb_articles'] = []
            updated_count += 1
        elif num in incident_kb_assignments:
            rec['related_kb_articles'] = incident_kb_assignments[num]
            updated_count += 1
        # else: keep existing (shouldn't happen if all incidents are clustered)

    print(f"  Updated related_kb_articles for {updated_count}/{len(records)} records")

    return kb_mapping, records


# ============================================================
# Main
# ============================================================
def run(input_file: str = None, test_mode: bool = False):
    print("=" * 70)
    print("KB REFERENCE RATIONALIZATION — Step A1")
    print("=" * 70)
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Load data
    input_path = input_file or DEFAULT_INPUT
    if not os.path.exists(input_path):
        # Try without _fixed suffix
        alt_path = os.path.join(SYNTHETIC_DIR, '_synthetic_dataset.json')
        if os.path.exists(alt_path):
            input_path = alt_path
        else:
            print(f"  ERROR: Input file not found: {input_path}")
            sys.exit(1)

    print(f"  Input: {input_path}")
    with open(input_path, 'r') as f:
        raw = json.load(f)

    # Handle both list and dict formats (fix_synthetic.py saves as {"records": [...]})
    if isinstance(raw, list):
        records = raw
    elif isinstance(raw, dict):
        records = raw.get('records', raw.get('data', []))
        if not isinstance(records, list):
            print(f"  ERROR: Cannot find record list. Top-level keys: {list(raw.keys())}")
            sys.exit(1)
    else:
        print(f"  ERROR: Unexpected JSON type: {type(raw)}")
        sys.exit(1)

    print(f"  Loaded {len(records)} records")

    # Group by category × subcategory
    groups = defaultdict(list)
    for i, rec in enumerate(records):
        cat = rec.get('category', 'Unknown')
        subcat = rec.get('subcategory', 'Unknown')
        key = f"{cat} | {subcat}"
        groups[key].append((i, rec))

    print(f"  Found {len(groups)} category×subcategory groups")
    for key, grp in sorted(groups.items(), key=lambda x: -len(x[1])):
        print(f"    {key}: {len(grp)} incidents")

    # Initialize AIDE client
    try:
        from aide import AIDE
        aide_client = AIDE()
        print("\n  AIDE client initialized")
    except Exception as e:
        print(f"\n  ERROR: Cannot initialize AIDE client: {e}")
        print("  This script must be run on AIDE. Exiting.")
        sys.exit(1)

    # Cluster each group
    os.makedirs(KB_DATA_DIR, exist_ok=True)
    all_clusters = {}  # group_key → list of cluster dicts
    total_groups = len(groups)

    if test_mode:
        # Only process the largest group
        test_key = max(groups.keys(), key=lambda k: len(groups[k]))
        groups = {test_key: groups[test_key]}
        print(f"\n  TEST MODE: Only processing '{test_key}' ({len(groups[test_key])} incidents)")

    print(f"\n{'='*60}")
    print("PHASE 1: LLM Root Cause Clustering")
    print(f"{'='*60}")

    for g_idx, (group_key, group_records) in enumerate(sorted(groups.items(), key=lambda x: -len(x[1]))):
        cat, subcat = group_key.split(' | ', 1)
        print(f"\n  [{g_idx+1}/{len(groups)}] {group_key} ({len(group_records)} incidents)...")

        result = cluster_group_with_llm(aide_client, cat, subcat, group_records)

        if result and 'clusters' in result:
            clusters = result['clusters']
            all_clusters[group_key] = clusters

            # Print summary
            sizes = [len(c.get('incident_numbers', [])) for c in clusters]
            print(f"    → {len(clusters)} clusters (sizes: {sorted(sizes, reverse=True)[:10]}{'...' if len(sizes) > 10 else ''})")
            for cl in clusters[:5]:
                print(f"      • {cl.get('cluster_name', '?')} ({len(cl.get('incident_numbers', []))} incidents)")
            if len(clusters) > 5:
                print(f"      ... and {len(clusters) - 5} more clusters")
        else:
            print(f"    → FAILED, treating all as singletons")
            all_clusters[group_key] = [
                {
                    'cluster_name': f"Singleton: {rec.get('number', '?')}",
                    'root_cause_description': rec.get('root_cause', 'Unknown'),
                    'incident_numbers': [rec.get('number', '')],
                }
                for _, rec in group_records
            ]

        time.sleep(RATE_LIMIT_DELAY)

    # Save clustering results
    clustering_output = {
        'timestamp': datetime.now().isoformat(),
        'total_records': len(records),
        'total_groups': len(all_clusters),
        'total_clusters': sum(len(cls) for cls in all_clusters.values()),
        'groups': {
            key: [
                {
                    'cluster_name': c.get('cluster_name', ''),
                    'root_cause_description': c.get('root_cause_description', ''),
                    'incident_numbers': c.get('incident_numbers', []),
                    'size': len(c.get('incident_numbers', [])),
                }
                for c in clusters
            ]
            for key, clusters in all_clusters.items()
        }
    }

    with open(CLUSTERING_LOG, 'w') as f:
        json.dump(clustering_output, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved clustering results: {CLUSTERING_LOG}")

    # Phase 2: Assign KB IDs
    print(f"\n{'='*60}")
    print("PHASE 2: KB ID Assignment")
    print(f"{'='*60}")

    kb_mapping, records = assign_kb_ids(all_clusters, records)

    # Statistics
    total_kbs = len(kb_mapping)
    kb_sizes = [m['incident_count'] for m in kb_mapping.values()]
    incidents_with_kb = sum(1 for r in records if r.get('related_kb_articles'))
    incidents_no_kb = len(records) - incidents_with_kb

    print(f"\n  KB Assignment Summary:")
    print(f"    Total unique KB articles: {total_kbs}")
    print(f"    KB article sizes: min={min(kb_sizes) if kb_sizes else 0}, "
          f"max={max(kb_sizes) if kb_sizes else 0}, "
          f"avg={sum(kb_sizes)/len(kb_sizes):.1f}" if kb_sizes else "")
    print(f"    Incidents with KB: {incidents_with_kb} ({incidents_with_kb/len(records)*100:.1f}%)")
    print(f"    Incidents without KB (novel): {incidents_no_kb} ({incidents_no_kb/len(records)*100:.1f}%)")

    # Save outputs
    mapping_output = {
        'timestamp': datetime.now().isoformat(),
        'total_kb_articles': total_kbs,
        'total_incidents': len(records),
        'incidents_with_kb': incidents_with_kb,
        'incidents_without_kb': incidents_no_kb,
        'no_kb_fraction': incidents_no_kb / len(records) if records else 0,
        'kb_articles': kb_mapping,
    }

    with open(MAPPING_FILE, 'w') as f:
        json.dump(mapping_output, f, indent=2, ensure_ascii=False)
    print(f"  Saved KB mapping: {MAPPING_FILE}")

    with open(OUTPUT_DATASET, 'w') as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"  Saved updated dataset: {OUTPUT_DATASET}")

    # Category-level summary
    print(f"\n  Per-category KB breakdown:")
    cat_kbs = defaultdict(int)
    for kb in kb_mapping.values():
        cat_kbs[kb['category']] += 1
    for cat, count in sorted(cat_kbs.items(), key=lambda x: -x[1]):
        print(f"    {cat}: {count} KB articles")

    print(f"\n  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    return kb_mapping, records


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Rationalize KB References (Step A1)')
    parser.add_argument('--input', type=str, help='Path to synthetic dataset JSON')
    parser.add_argument('--test', action='store_true', help='Test mode: process only 1 group')
    args = parser.parse_args()

    run(input_file=args.input, test_mode=args.test)
