"""
Build Ground Truth — KB & Relationships Pipeline (Step C1)
===========================================================
Compiles all outputs from Steps A1-A3 and B1 into unified ground truth
indices that benchmark evaluation scripts can consume.

Creates:
  1. KB retrieval ground truth: for each incident, the correct KB article(s)
     and the decoy KB articles that should NOT be returned
  2. Relationship ground truth: for each incident, the truly related incidents
     and the decoy (similar_but_different) incidents
  3. Unified ground truth combining both

Input:  kb_data/_kb_incident_mapping.json
        kb_data/_kb_articles_real.json
        kb_data/_kb_decoy_map.json
        relationship_data/_related_index.json
        relationship_data/_problem_groups.json
        ../data_generation_v2/synthetic_data/_synthetic_dataset_kb.json
Output: ground_truth/_ground_truth.json
        ground_truth/_kb_retrieval_gt.json
        ground_truth/_relationship_gt.json

Run:
  python build_ground_truth.py
"""

import os
import sys
import json
from datetime import datetime
from collections import defaultdict, Counter
from typing import Dict, List, Any


# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_GEN_DIR = os.path.join(os.path.dirname(BASE_DIR), 'incident_data_generation_v2')
SYNTHETIC_DIR = os.path.join(DATA_GEN_DIR, 'synthetic_data')

KB_DATA_DIR = os.path.join(BASE_DIR, 'kb_data')
REL_DATA_DIR = os.path.join(BASE_DIR, 'relationship_data')
GT_DIR = os.path.join(BASE_DIR, 'ground_truth')

MAPPING_FILE = os.path.join(KB_DATA_DIR, '_kb_incident_mapping.json')
REAL_ARTICLES_FILE = os.path.join(KB_DATA_DIR, '_kb_articles_real.json')
DECOY_MAP_FILE = os.path.join(KB_DATA_DIR, '_kb_decoy_map.json')
RELATED_INDEX_FILE = os.path.join(REL_DATA_DIR, '_related_index.json')
PROBLEM_GROUPS_FILE = os.path.join(REL_DATA_DIR, '_problem_groups.json')

DATASET_FILE = os.path.join(SYNTHETIC_DIR, '_synthetic_dataset_kb.json')

OUTPUT_GT = os.path.join(GT_DIR, '_ground_truth.json')
OUTPUT_KB_GT = os.path.join(GT_DIR, '_kb_retrieval_gt.json')
OUTPUT_REL_GT = os.path.join(GT_DIR, '_relationship_gt.json')


def load_json(path: str) -> Any:
    if not os.path.exists(path):
        print(f"  WARNING: File not found: {path}")
        return None
    with open(path, 'r') as f:
        return json.load(f)


def run():
    print("=" * 70)
    print("BUILD GROUND TRUTH — Step C1")
    print("=" * 70)
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    os.makedirs(GT_DIR, exist_ok=True)

    # Load all inputs
    print("\n  Loading inputs...")
    mapping_data = load_json(MAPPING_FILE)
    real_articles = load_json(REAL_ARTICLES_FILE)
    decoy_map_data = load_json(DECOY_MAP_FILE)
    related_index_data = load_json(RELATED_INDEX_FILE)
    problem_groups_data = load_json(PROBLEM_GROUPS_FILE)

    # Load dataset for incident list
    dataset_path = DATASET_FILE
    if not os.path.exists(dataset_path):
        for alt in [os.path.join(SYNTHETIC_DIR, '_synthetic_dataset_fixed.json'),
                    os.path.join(SYNTHETIC_DIR, '_synthetic_dataset.json')]:
            if os.path.exists(alt):
                dataset_path = alt
                break

    raw = load_json(dataset_path) or []
    records = raw.get('records', raw) if isinstance(raw, dict) else raw
    print(f"  Records: {len(records)}")

    # ──────────────────────────────────────────────
    # Part 1: KB Retrieval Ground Truth
    # ──────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("Part 1: KB Retrieval Ground Truth")
    print(f"{'='*60}")

    kb_gt = {}
    kb_articles = mapping_data.get('kb_articles', {}) if mapping_data else {}
    decoy_map = decoy_map_data.get('mapping', {}) if decoy_map_data else {}

    # Build incident→KB mapping from RECORDS (source of truth)
    # The mapping file may have stale entries for no-KB incidents and overlapping clusters.
    # The records' related_kb_articles field was correctly updated by rationalize_kb_refs.py.
    # Cap at MAX_KBS_PER_INCIDENT because LLM clustering produced overlapping clusters,
    # causing some incidents to accumulate 15+ KB IDs. In real ITSM, 1-2 KBs per incident.
    MAX_KBS_PER_INCIDENT = 2
    incident_to_kbs = defaultdict(list)
    for rec in records:
        number = rec.get('number', '')
        kb_refs = rec.get('related_kb_articles', [])
        if kb_refs:
            unique_kbs = list(dict.fromkeys(kb_refs))  # deduplicate, preserve order
            incident_to_kbs[number] = unique_kbs[:MAX_KBS_PER_INCIDENT]

    # Build KB→decoys mapping
    kb_to_decoys = {}
    for real_id, decoy_ids in decoy_map.items():
        kb_to_decoys[real_id] = decoy_ids

    # Build ground truth per incident
    has_kb_count = 0
    no_kb_count = 0
    total_correct = 0
    total_decoys = 0

    for rec in records:
        number = rec.get('number', '')
        correct_kbs = incident_to_kbs.get(number, [])

        # Collect decoy KBs for this incident's real KBs
        decoy_kbs = []
        for real_kb in correct_kbs:
            decoy_kbs.extend(kb_to_decoys.get(real_kb, []))

        has_matching = len(correct_kbs) > 0

        kb_gt[number] = {
            'correct_kb_ids': correct_kbs,
            'decoy_kb_ids': decoy_kbs,
            'has_matching_kb': has_matching,
            'category': rec.get('category', ''),
            'subcategory': rec.get('subcategory', ''),
        }

        if has_matching:
            has_kb_count += 1
            total_correct += len(correct_kbs)
            total_decoys += len(decoy_kbs)
        else:
            no_kb_count += 1

    print(f"  Incidents with matching KB: {has_kb_count}")
    print(f"  Incidents without KB (novel): {no_kb_count}")
    print(f"  Avg correct KBs per incident: {total_correct/max(has_kb_count,1):.1f}")
    print(f"  Avg decoy KBs per incident: {total_decoys/max(has_kb_count,1):.1f}")

    # Difficulty levels
    easy = 0
    medium = 0
    hard = 0
    for num, gt in kb_gt.items():
        if not gt['has_matching_kb']:
            hard += 1
        elif len(gt['decoy_kb_ids']) <= 2:
            easy += 1
        else:
            medium += 1

    print(f"\n  Difficulty distribution:")
    print(f"    Easy (1 KB, ≤2 decoys): {easy}")
    print(f"    Medium (1+ KB, >2 decoys): {medium}")
    print(f"    Hard (no matching KB): {hard}")

    # Save KB ground truth
    kb_gt_output = {
        'timestamp': datetime.now().isoformat(),
        'total_incidents': len(records),
        'incidents_with_kb': has_kb_count,
        'incidents_without_kb': no_kb_count,
        'total_unique_kbs': len(kb_articles),
        'total_decoy_kbs': sum(len(v) for v in decoy_map.values()),
        'difficulty': {'easy': easy, 'medium': medium, 'hard': hard},
        'ground_truth': kb_gt,
    }

    with open(OUTPUT_KB_GT, 'w') as f:
        json.dump(kb_gt_output, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {OUTPUT_KB_GT}")

    # ──────────────────────────────────────────────
    # Part 2: Relationship Ground Truth
    # ──────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("Part 2: Relationship Ground Truth")
    print(f"{'='*60}")

    rel_gt = {}
    related_index = related_index_data.get('index', {}) if related_index_data else {}
    problem_groups = problem_groups_data.get('problem_groups', []) if problem_groups_data else []

    # Build incident→problem group lookup
    inc_to_prb = {}
    for pg in problem_groups:
        for inc_id in pg.get('incident_ids', []):
            inc_to_prb[inc_id] = pg.get('problem_id', '')

    has_related = 0
    has_decoy = 0
    no_related = 0

    for rec in records:
        number = rec.get('number', '')
        rel_info = related_index.get(number, {})

        related_incidents = [r['incident'] for r in rel_info.get('related_incidents', [])]
        decoy_incidents = [r['incident'] for r in rel_info.get('decoy_incidents', [])]
        problem_group = inc_to_prb.get(number, None)

        rel_gt[number] = {
            'related_incidents': related_incidents,
            'decoy_incidents': decoy_incidents,
            'problem_group': problem_group,
            'has_related': len(related_incidents) > 0,
            'category': rec.get('category', ''),
            'subcategory': rec.get('subcategory', ''),
        }

        if related_incidents:
            has_related += 1
        if decoy_incidents:
            has_decoy += 1
        if not related_incidents and not decoy_incidents:
            no_related += 1

    print(f"  Incidents with related incidents: {has_related}")
    print(f"  Incidents with decoy pairs: {has_decoy}")
    print(f"  Incidents with no relationships: {no_related}")
    print(f"  Problem groups: {len(problem_groups)}")

    # Save relationship ground truth
    rel_gt_output = {
        'timestamp': datetime.now().isoformat(),
        'total_incidents': len(records),
        'incidents_with_related': has_related,
        'incidents_with_decoys': has_decoy,
        'incidents_no_related': no_related,
        'total_problem_groups': len(problem_groups),
        'ground_truth': rel_gt,
    }

    with open(OUTPUT_REL_GT, 'w') as f:
        json.dump(rel_gt_output, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {OUTPUT_REL_GT}")

    # ──────────────────────────────────────────────
    # Part 3: Unified Ground Truth
    # ──────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("Part 3: Unified Ground Truth")
    print(f"{'='*60}")

    unified = {}
    for rec in records:
        number = rec.get('number', '')
        unified[number] = {
            'kb': kb_gt.get(number, {}),
            'relationships': rel_gt.get(number, {}),
        }

    unified_output = {
        'timestamp': datetime.now().isoformat(),
        'total_incidents': len(records),
        'summary': {
            'kb_retrieval': {
                'incidents_with_kb': has_kb_count,
                'incidents_without_kb': no_kb_count,
                'total_real_kbs': len(kb_articles),
                'total_decoy_kbs': sum(len(v) for v in decoy_map.values()),
            },
            'relationships': {
                'incidents_with_related': has_related,
                'incidents_with_decoys': has_decoy,
                'incidents_no_related': no_related,
                'total_problem_groups': len(problem_groups),
            },
        },
        'ground_truth': unified,
    }

    with open(OUTPUT_GT, 'w') as f:
        json.dump(unified_output, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {OUTPUT_GT}")

    # Final summary
    print(f"\n{'='*60}")
    print("GROUND TRUTH SUMMARY")
    print(f"{'='*60}")
    print(f"  Total incidents: {len(records)}")
    print(f"  KB retrieval:")
    print(f"    With matching KB: {has_kb_count} ({has_kb_count/len(records)*100:.1f}%)")
    print(f"    Novel (no KB): {no_kb_count} ({no_kb_count/len(records)*100:.1f}%)")
    print(f"  Relationships:")
    print(f"    With related: {has_related} ({has_related/len(records)*100:.1f}%)")
    print(f"    Isolated: {no_related} ({no_related/len(records)*100:.1f}%)")
    print(f"  Problem groups: {len(problem_groups)}")

    print(f"\n  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)


if __name__ == '__main__':
    run()
