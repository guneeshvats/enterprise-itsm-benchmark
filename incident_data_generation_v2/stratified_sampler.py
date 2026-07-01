"""
Stratified Sampling — V2 Pipeline (with Quality Filtering)
=============================================================
Selects representative seed records from each cluster using stratified
sampling across: category, subcategory, priority, and short_description length.

Quality gates ensure only records with meaningful content are selected:
- description must be present
- short_description must be meaningful (not junk/redacted IDs)
- Prefer records with work_notes, resolution, affected_ci, etc.

Input:  clustered_data/_clustered_master.json
Output: sampled_data/_sampled_seeds.json
        sampled_data/_sampling_report.json
        sampled_data/_quality_filter_report.json

Run on AIDE:
  python stratified_sampler.py          # Full run (~1000 seeds)
  python stratified_sampler.py --test   # Test with preview only
"""

import os
import sys
import json
import re
import random
import math
from datetime import datetime
from collections import Counter, defaultdict
from typing import Dict, List, Any, Tuple


# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLUSTERED_DIR = os.path.join(BASE_DIR, 'clustered_data')
INPUT_FILE = os.path.join(CLUSTERED_DIR, '_clustered_master.json')
SAMPLED_DIR = os.path.join(BASE_DIR, 'sampled_data')
OUTPUT_FILE = os.path.join(SAMPLED_DIR, '_sampled_seeds.json')
REPORT_FILE = os.path.join(SAMPLED_DIR, '_sampling_report.json')
QUALITY_REPORT_FILE = os.path.join(SAMPLED_DIR, '_quality_filter_report.json')


# ============================================================
# Sampling config
# ============================================================
TARGET_TOTAL = 1000       # Target number of seed records
MIN_PER_CLUSTER = 1       # Minimum seeds from any cluster (ensures all clusters represented)
MAX_PER_CLUSTER = 200     # Maximum seeds from any cluster
RANDOM_SEED = 42

# Short description length bins for stratification
LENGTH_BINS = [
    (0, 30, 'very_short'),
    (30, 60, 'short'),
    (60, 100, 'medium'),
    (100, 150, 'long'),
    (150, float('inf'), 'very_long'),
]

# Patterns that indicate junk/redacted short_descriptions
JUNK_SD_PATTERNS = [
    r'(?i)SGPDATA_EXTRACTION',
    r'(?i)DATA_EXTRACTION',
    r'(?i)THADATA_EXTRACTION',
    r'\*{3,}',                        # 3+ asterisks = redacted
    r'^INC\d{5,}$',                    # Just an incident number
    r'^TASK\d{5,}$',                   # Just a task number
    r'^REQ\d{5,}$',                    # Just a request number
    r'^\s*(Hi|Hello|Hey)\s*(Team|All|There)?\s*[,.]?\s*$',  # Greetings only
    r'^\s*(Test|Testing|test)\s*$',    # Just "test"
    r'^\s*N/?A\s*$',                   # Just N/A
    r'^\s*None\s*$',                   # Just None
    r'^\s*\.+\s*$',                    # Just dots
]


def get_length_bin(text: str) -> str:
    """Assign a length bin to a short description."""
    length = len(text) if text else 0
    for low, high, label in LENGTH_BINS:
        if low <= length < high:
            return label
    return 'very_long'


def build_strata_key(record: Dict) -> str:
    """Build a stratification key from customer + category + subcategory + priority + length_bin."""
    customer = record.get('customer', 'Unknown')
    cat = record.get('category', 'Unknown')
    sub = record.get('subcategory', 'Unknown')
    pri = record.get('priority_normalized') or record.get('priority', 'Unknown')
    sd = record.get('short_description') or ''
    length_bin = get_length_bin(sd)
    return f"{customer}|{cat}|{sub}|{pri}|{length_bin}"


# ============================================================
# Quality Filtering
# ============================================================

def is_junk_short_description(sd: str) -> bool:
    """Check if a short_description is junk/redacted/meaningless."""
    if not sd or len(sd.strip()) < 5:
        return True
    for pattern in JUNK_SD_PATTERNS:
        if re.search(pattern, sd):
            return True
    return False


def compute_quality_score(record: Dict) -> float:
    """
    Compute a quality score (0-15) for a record based on field completeness.
    Higher score = better seed candidate.
    """
    score = 0.0
    
    # Description present and meaningful (most important)
    desc = (record.get('description') or '').strip()
    if desc and len(desc) > 20:
        score += 3.0
    elif desc and len(desc) > 5:
        score += 1.5
    
    # Short description quality
    sd = (record.get('short_description') or '').strip()
    if sd and len(sd) > 15 and not is_junk_short_description(sd):
        score += 2.0
    elif sd and len(sd) > 5:
        score += 0.5
    
    # Work notes / activities present
    activities = record.get('activities') or []
    wn_count = record.get('work_notes_count', 0)
    comments_count = record.get('comments_count', 0)
    if len(activities) > 0 or wn_count > 0:
        score += 2.0
    if comments_count > 0:
        score += 0.5
    
    # Resolution / close notes
    if record.get('resolution'):
        score += 1.5
    if record.get('close_notes'):
        score += 1.0
    
    # State present
    if record.get('state'):
        score += 0.5
    
    # Technical context
    if record.get('affected_ci'):
        score += 0.5
    if record.get('incident_number'):
        score += 0.5
    if record.get('error_messages'):
        score += 0.5
    
    # Issue summary (LLM-generated — good fallback content)
    iss = (record.get('issue_summary') or '').strip()
    if iss and len(iss) > 30:
        score += 1.0
    
    # Key actions taken
    if record.get('key_actions_taken'):
        score += 1.0
    
    # Root cause from extraction
    if record.get('root_cause'):
        score += 0.5
    
    return score


def quality_filter_records(records: List[Dict]) -> Tuple[List[Dict], Dict]:
    """
    Apply quality gates to filter out bad records.
    Returns (filtered_records, filter_report).
    """
    total_input = len(records)
    report = {
        'total_input': total_input,
        'filter_stages': [],
        'removal_reasons': Counter(),
    }
    
    # --- Stage 1: Remove records with null/empty description ---
    stage1 = []
    null_desc_count = 0
    for rec in records:
        desc = (rec.get('description') or '').strip()
        if desc and len(desc) > 0:
            stage1.append(rec)
        else:
            null_desc_count += 1
            report['removal_reasons']['null_description'] += 1
    
    report['filter_stages'].append({
        'stage': '1_remove_null_description',
        'before': total_input,
        'removed': null_desc_count,
        'after': len(stage1),
    })
    print(f"  Stage 1 — Remove null description: {total_input} → {len(stage1)} ({null_desc_count} removed)")
    
    # --- Stage 2: Remove records with null/empty short_description ---
    stage2 = []
    null_sd_count = 0
    for rec in stage1:
        sd = (rec.get('short_description') or '').strip()
        if sd and len(sd) >= 5:
            stage2.append(rec)
        else:
            null_sd_count += 1
            report['removal_reasons']['null_short_description'] += 1
    
    report['filter_stages'].append({
        'stage': '2_remove_null_short_description',
        'before': len(stage1),
        'removed': null_sd_count,
        'after': len(stage2),
    })
    print(f"  Stage 2 — Remove null/short short_description: {len(stage1)} → {len(stage2)} ({null_sd_count} removed)")
    
    # --- Stage 3: Remove records with junk short_descriptions ---
    stage3 = []
    junk_sd_count = 0
    junk_examples = []
    for rec in stage2:
        sd = (rec.get('short_description') or '').strip()
        if is_junk_short_description(sd):
            junk_sd_count += 1
            report['removal_reasons']['junk_short_description'] += 1
            if len(junk_examples) < 10:
                junk_examples.append(sd[:100])
        else:
            stage3.append(rec)
    
    report['filter_stages'].append({
        'stage': '3_remove_junk_short_description',
        'before': len(stage2),
        'removed': junk_sd_count,
        'after': len(stage3),
        'junk_examples': junk_examples,
    })
    print(f"  Stage 3 — Remove junk short_descriptions: {len(stage2)} → {len(stage3)} ({junk_sd_count} removed)")
    if junk_examples:
        for ex in junk_examples[:5]:
            print(f"           Example removed: \"{ex}\"")
    
    # --- Stage 4: Compute quality scores and tag records ---
    for rec in stage3:
        rec['_quality_score'] = compute_quality_score(rec)
    
    # Report quality score distribution
    scores = [rec['_quality_score'] for rec in stage3]
    if scores:
        avg_score = sum(scores) / len(scores)
        min_score = min(scores)
        max_score = max(scores)
        # Distribution buckets
        score_buckets = Counter()
        for s in scores:
            if s >= 10: score_buckets['excellent (10+)'] += 1
            elif s >= 7: score_buckets['good (7-10)'] += 1
            elif s >= 4: score_buckets['fair (4-7)'] += 1
            else: score_buckets['poor (0-4)'] += 1
        
        report['quality_scores'] = {
            'avg': round(avg_score, 2),
            'min': round(min_score, 2),
            'max': round(max_score, 2),
            'distribution': dict(score_buckets),
        }
        print(f"  Quality scores — avg: {avg_score:.1f}, min: {min_score:.1f}, max: {max_score:.1f}")
        for bucket, count in sorted(score_buckets.items()):
            print(f"           {bucket}: {count} ({100*count/len(stage3):.1f}%)")
    
    report['total_output'] = len(stage3)
    report['total_removed'] = total_input - len(stage3)
    report['removal_rate'] = round(100 * (total_input - len(stage3)) / total_input, 1) if total_input > 0 else 0
    
    print(f"  TOTAL: {total_input} → {len(stage3)} records ({report['removal_rate']}% removed)")
    
    return stage3, report


# ============================================================
# Cluster-Category Correlation Analysis
# ============================================================

def analyze_cluster_category_correlation(records: List[Dict]) -> Dict:
    """Analyze how categories are distributed across clusters."""
    cluster_categories = defaultdict(Counter)
    for rec in records:
        cid = rec.get('cluster_id', -1)
        cat = rec.get('category', 'Unknown')
        cluster_categories[cid][cat] += 1
    
    analysis = {
        'total_clusters': len(cluster_categories),
        'clusters': {},
        'single_category_clusters': 0,
        'multi_category_clusters': 0,
        'mixed_cluster_details': [],
    }
    
    for cid in sorted(cluster_categories.keys()):
        cats = cluster_categories[cid]
        total_in_cluster = sum(cats.values())
        dominant_cat = cats.most_common(1)[0] if cats else ('Unknown', 0)
        dominant_pct = round(100 * dominant_cat[1] / total_in_cluster, 1) if total_in_cluster > 0 else 0
        
        cluster_info = {
            'total_records': total_in_cluster,
            'dominant_category': dominant_cat[0],
            'dominant_pct': dominant_pct,
            'n_categories': len(cats),
            'category_distribution': dict(cats.most_common()),
        }
        analysis['clusters'][str(cid)] = cluster_info
        
        if len(cats) == 1:
            analysis['single_category_clusters'] += 1
        else:
            analysis['multi_category_clusters'] += 1
            if dominant_pct < 80:  # Notably mixed
                analysis['mixed_cluster_details'].append({
                    'cluster_id': cid,
                    'n_categories': len(cats),
                    'dominant': dominant_cat[0],
                    'dominant_pct': dominant_pct,
                    'categories': dict(cats.most_common()),
                })
    
    return analysis


def compute_cluster_quotas(cluster_sizes: Dict[int, int], target_total: int) -> Dict[int, int]:
    """
    Compute how many seeds to sample from each cluster.
    Uses proportional allocation with min/max bounds.
    """
    total_records = sum(cluster_sizes.values())
    quotas = {}
    
    for cid, size in cluster_sizes.items():
        proportion = size / total_records
        raw_quota = proportion * target_total
        quota = max(MIN_PER_CLUSTER, min(MAX_PER_CLUSTER, round(raw_quota)))
        quota = min(quota, size)
        quotas[cid] = quota
    
    # Adjust to hit target total
    current_total = sum(quotas.values())
    if current_total < target_total:
        sorted_clusters = sorted(cluster_sizes.keys(), key=lambda c: cluster_sizes[c], reverse=True)
        for cid in sorted_clusters:
            if current_total >= target_total:
                break
            can_add = min(cluster_sizes[cid] - quotas[cid], target_total - current_total)
            if can_add > 0:
                quotas[cid] += can_add
                current_total += can_add
    elif current_total > target_total:
        sorted_by_quota = sorted(quotas.keys(), key=lambda c: quotas[c], reverse=True)
        for cid in sorted_by_quota:
            if current_total <= target_total:
                break
            can_remove = min(quotas[cid] - MIN_PER_CLUSTER, current_total - target_total)
            if can_remove > 0:
                quotas[cid] -= can_remove
                current_total -= can_remove
    
    return quotas


def stratified_sample_from_cluster(records: List[Dict], quota: int) -> List[Dict]:
    """
    Sample records from a single cluster using stratified sampling.
    Ensures diversity across category, subcategory, priority, and description length.
    Within each stratum, picks highest quality records first.
    """
    if len(records) <= quota:
        return list(records)
    
    # Sort all records by quality score descending
    records_sorted = sorted(records, key=lambda r: r.get('_quality_score', 0), reverse=True)
    
    # Group by strata
    strata = defaultdict(list)
    for rec in records_sorted:
        key = build_strata_key(rec)
        strata[key].append(rec)  # Already sorted by quality within each stratum
    
    selected = []
    selected_ids = set()
    remaining_quota = quota
    
    # Phase 1: Take the BEST record from each stratum (up to quota)
    strata_keys = list(strata.keys())
    random.shuffle(strata_keys)
    
    for key in strata_keys:
        if remaining_quota <= 0:
            break
        # Pick best (first in quality-sorted list)
        rec = strata[key][0]
        rid = rec.get('sys_id', id(rec))
        if rid not in selected_ids:
            selected.append(rec)
            selected_ids.add(rid)
            strata[key] = strata[key][1:]
            remaining_quota -= 1
    
    # Phase 2: Fill remaining quota with next-best records across all strata
    if remaining_quota > 0:
        remaining_pool = []
        for key in strata:
            remaining_pool.extend(strata[key])
        # Sort by quality descending
        remaining_pool.sort(key=lambda r: r.get('_quality_score', 0), reverse=True)
        
        for rec in remaining_pool:
            if remaining_quota <= 0:
                break
            rid = rec.get('sys_id', id(rec))
            if rid not in selected_ids:
                selected.append(rec)
                selected_ids.add(rid)
                remaining_quota -= 1
    
    return selected


def run(test_mode=False):
    """Main sampling run."""
    print("=" * 70)
    print("STRATIFIED SAMPLING — V2 Pipeline (with Quality Filtering)")
    print("=" * 70)
    
    if not os.path.exists(INPUT_FILE):
        print(f"ERROR: {INPUT_FILE} not found. Run embedding_cluster.py first.")
        return
    
    print(f"Loading: {INPUT_FILE}")
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    all_records = data.get('records', [])
    print(f"Total records loaded: {len(all_records)}")
    
    random.seed(RANDOM_SEED)
    
    # ============================================================
    # Step 1: Cluster-Category Correlation Analysis (on ALL data)
    # ============================================================
    print("\n" + "-" * 50)
    print("CLUSTER-CATEGORY CORRELATION ANALYSIS")
    print("-" * 50)
    
    correlation = analyze_cluster_category_correlation(all_records)
    print(f"  Total clusters: {correlation['total_clusters']}")
    print(f"  Single-category clusters: {correlation['single_category_clusters']}")
    print(f"  Multi-category clusters: {correlation['multi_category_clusters']}")
    
    if correlation['mixed_cluster_details']:
        print(f"  Notably mixed clusters (dominant <80%):")
        for mc in correlation['mixed_cluster_details'][:10]:
            print(f"    Cluster {mc['cluster_id']}: {mc['n_categories']} categories — "
                  f"dominant={mc['dominant']} ({mc['dominant_pct']}%) — {mc['categories']}")
    else:
        print(f"  All clusters have a dominant category (>80%)")
    
    # ============================================================
    # Step 2: Quality Filtering
    # ============================================================
    print("\n" + "-" * 50)
    print("QUALITY FILTERING")
    print("-" * 50)
    
    filtered_records, quality_report = quality_filter_records(all_records)
    
    if len(filtered_records) == 0:
        print("ERROR: No records survived quality filtering! Check your data.")
        return
    
    # ============================================================
    # Step 3: Re-group filtered records by cluster
    # ============================================================
    clusters = defaultdict(list)
    for rec in filtered_records:
        cid = rec.get('cluster_id', -1)
        clusters[cid].append(rec)
    
    n_clusters = len(clusters)
    cluster_sizes = {cid: len(members) for cid, members in clusters.items()}
    
    print(f"\nClusters with quality records: {n_clusters}")
    
    # Adjust target if we have fewer quality records
    target = min(TARGET_TOTAL, len(filtered_records))
    if target < TARGET_TOTAL:
        print(f"  NOTE: Only {len(filtered_records)} quality records available, "
              f"target adjusted from {TARGET_TOTAL} to {target}")
    
    # Compute quotas
    quotas = compute_cluster_quotas(cluster_sizes, target)
    actual_total = sum(quotas.values())
    
    print(f"Target seeds: {target}")
    print(f"Allocated seeds: {actual_total}")
    
    if test_mode:
        print("\nTEST MODE — Preview only, not saving")
        print("-" * 50)
        for cid in sorted(quotas.keys()):
            print(f"  Cluster {cid}: {cluster_sizes[cid]} quality records → sample {quotas[cid]}")
        print("-" * 50)
        print(f"Total: {len(filtered_records)} quality records → {actual_total} seeds")
        
        # Show strata distribution
        all_strata = Counter()
        for rec in filtered_records:
            all_strata[build_strata_key(rec)] += 1
        print(f"\nUnique strata: {len(all_strata)}")
        print(f"Top 10 strata:")
        for key, count in all_strata.most_common(10):
            print(f"  {key}: {count}")
        
        # Show quality score preview of top 5 records
        top5 = sorted(filtered_records, key=lambda r: r.get('_quality_score', 0), reverse=True)[:5]
        print(f"\nTop 5 quality seeds preview:")
        for i, rec in enumerate(top5):
            print(f"  {i+1}. score={rec.get('_quality_score', 0):.1f} | "
                  f"{rec.get('category', '?')} / {rec.get('priority_normalized', '?')} | "
                  f"sd=\"{(rec.get('short_description') or '')[:60]}\" | "
                  f"desc={'YES' if rec.get('description') else 'NO'} | "
                  f"wn={rec.get('work_notes_count', 0)}")
        return
    
    os.makedirs(SAMPLED_DIR, exist_ok=True)
    
    # ============================================================
    # Step 4: Sample from each cluster (quality-aware)
    # ============================================================
    print("\nSampling from each cluster (quality-first)...")
    all_seeds = []
    cluster_stats = {}
    
    for cid in sorted(clusters.keys()):
        members = clusters[cid]
        quota = quotas[cid]
        
        seeds = stratified_sample_from_cluster(members, quota)
        
        # Tag each seed with sampling metadata
        for seed in seeds:
            seed['sampled'] = True
            seed['sample_source_cluster'] = cid
            seed['seed_sys_id'] = seed.get('sys_id', f'unknown_{cid}')
        
        all_seeds.extend(seeds)
        
        # Per-cluster stats
        cat_dist = Counter(r.get('category', '?') for r in seeds)
        pri_dist = Counter(r.get('priority_normalized', '?') for r in seeds)
        len_dist = Counter(get_length_bin((r.get('short_description') or '')) for r in seeds)
        q_scores = [r.get('_quality_score', 0) for r in seeds]
        avg_q = sum(q_scores) / len(q_scores) if q_scores else 0
        
        cluster_stats[cid] = {
            'cluster_size_total': len(all_records),
            'cluster_size_filtered': len(members),
            'sampled': len(seeds),
            'avg_quality_score': round(avg_q, 2),
            'category_distribution': dict(cat_dist.most_common(5)),
            'priority_distribution': dict(pri_dist),
            'length_distribution': dict(len_dist),
        }
        
        top_cat = cat_dist.most_common(1)[0][0] if cat_dist else '?'
        print(f"  Cluster {cid}: {len(members)} → {len(seeds)} seeds "
              f"(avg_q={avg_q:.1f}, {top_cat})")
    
    # ============================================================
    # Step 5: Quality stats of final seeds
    # ============================================================
    print("\n" + "-" * 50)
    print("SEED QUALITY SUMMARY")
    print("-" * 50)
    
    seed_scores = [r.get('_quality_score', 0) for r in all_seeds]
    avg_seed_q = sum(seed_scores) / len(seed_scores) if seed_scores else 0
    
    # Field completeness in seeds
    field_checks = {
        'description': lambda r: bool((r.get('description') or '').strip()),
        'short_description': lambda r: bool((r.get('short_description') or '').strip()),
        'work_notes_count > 0': lambda r: (r.get('work_notes_count', 0) or 0) > 0,
        'activities present': lambda r: len(r.get('activities') or []) > 0,
        'state': lambda r: bool(r.get('state')),
        'incident_number': lambda r: bool(r.get('incident_number')),
        'affected_ci': lambda r: bool(r.get('affected_ci')),
        'resolution': lambda r: bool(r.get('resolution')),
        'error_messages': lambda r: bool(r.get('error_messages')),
        'issue_summary': lambda r: bool((r.get('issue_summary') or '').strip()),
        'key_actions_taken': lambda r: bool(r.get('key_actions_taken')),
        'root_cause': lambda r: bool(r.get('root_cause')),
    }
    
    print(f"  Total seeds: {len(all_seeds)}")
    print(f"  Avg quality score: {avg_seed_q:.1f}")
    print(f"  Min quality score: {min(seed_scores):.1f}")
    print(f"  Max quality score: {max(seed_scores):.1f}")
    print(f"\n  Field completeness in seeds:")
    
    seed_field_completeness = {}
    for field_name, check_fn in field_checks.items():
        present = sum(1 for r in all_seeds if check_fn(r))
        pct = 100 * present / len(all_seeds) if all_seeds else 0
        seed_field_completeness[field_name] = {'count': present, 'pct': round(pct, 1)}
        bar = '█' * int(pct / 5) + '░' * (20 - int(pct / 5))
        print(f"    {field_name:25s} {bar} {present:4d}/{len(all_seeds)} ({pct:.1f}%)")
    
    # Overall stats
    overall_cat = Counter(r.get('category', '?') for r in all_seeds)
    overall_pri = Counter(r.get('priority_normalized', '?') for r in all_seeds)
    overall_len = Counter(get_length_bin((r.get('short_description') or '')) for r in all_seeds)
    overall_strata = Counter(build_strata_key(r) for r in all_seeds)
    overall_customer = Counter(r.get('customer', '?') for r in all_seeds)
    
    # Check sys_id uniqueness
    seed_sys_ids = [r.get('sys_id', '') for r in all_seeds]
    unique_sys_ids = len(set(sid for sid in seed_sys_ids if sid))
    print(f"\nSeed sys_id uniqueness: {unique_sys_ids}/{len(all_seeds)}")
    print(f"Customers represented in seeds: {len(overall_customer)}")
    
    # ============================================================
    # Step 6: Save outputs
    # ============================================================
    
    # Clean internal fields before saving
    for seed in all_seeds:
        seed.pop('_quality_score', None)
    
    print(f"\nSaving {len(all_seeds)} seeds...")
    
    output_data = {
        'sampling_date': datetime.now().isoformat(),
        'source': INPUT_FILE,
        'total_source_records': len(all_records),
        'total_after_quality_filter': len(filtered_records),
        'total_seeds': len(all_seeds),
        'n_clusters': n_clusters,
        'target_total': target,
        'unique_strata_covered': len(overall_strata),
        'quality_filter_summary': {
            'removed': quality_report['total_removed'],
            'removal_rate': quality_report['removal_rate'],
            'stages': quality_report['filter_stages'],
        },
        'records': all_seeds
    }
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    print(f"  Seeds: {OUTPUT_FILE}")
    
    # Save sampling report
    report = {
        'sampling_date': datetime.now().isoformat(),
        'config': {
            'target_total': TARGET_TOTAL,
            'min_per_cluster': MIN_PER_CLUSTER,
            'max_per_cluster': MAX_PER_CLUSTER,
            'random_seed': RANDOM_SEED,
            'length_bins': [(l, h if h != float('inf') else 'inf', label) for l, h, label in LENGTH_BINS],
        },
        'quality_filtering': {
            'total_input': quality_report['total_input'],
            'total_after_filter': quality_report['total_output'],
            'removal_rate': quality_report['removal_rate'],
            'filter_stages': quality_report['filter_stages'],
            'quality_scores': quality_report.get('quality_scores', {}),
        },
        'cluster_category_correlation': {
            'total_clusters': correlation['total_clusters'],
            'single_category_clusters': correlation['single_category_clusters'],
            'multi_category_clusters': correlation['multi_category_clusters'],
            'mixed_cluster_details': correlation['mixed_cluster_details'],
        },
        'results': {
            'total_source_records': len(all_records),
            'total_after_quality_filter': len(filtered_records),
            'total_seeds': len(all_seeds),
            'n_clusters': n_clusters,
            'unique_strata_covered': len(overall_strata),
            'avg_seed_quality': round(avg_seed_q, 2),
            'seed_field_completeness': seed_field_completeness,
            'category_distribution': dict(overall_cat.most_common()),
            'priority_distribution': dict(overall_pri.most_common()),
            'length_distribution': dict(overall_len),
        },
        'cluster_details': {str(k): v for k, v in cluster_stats.items()},
    }
    
    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"  Report: {REPORT_FILE}")
    
    # Save quality filter report separately
    quality_report_serializable = dict(quality_report)
    quality_report_serializable['removal_reasons'] = dict(quality_report['removal_reasons'])
    with open(QUALITY_REPORT_FILE, 'w', encoding='utf-8') as f:
        json.dump(quality_report_serializable, f, indent=2, ensure_ascii=False)
    print(f"  Quality report: {QUALITY_REPORT_FILE}")
    
    # ============================================================
    # Summary
    # ============================================================
    print("\n" + "=" * 70)
    print("SAMPLING COMPLETE")
    print("=" * 70)
    print(f"Source records: {len(all_records)}")
    print(f"After quality filter: {len(filtered_records)} ({quality_report['removal_rate']}% removed)")
    print(f"Seeds selected: {len(all_seeds)}")
    print(f"Unique strata: {len(overall_strata)}")
    print(f"Avg seed quality: {avg_seed_q:.1f}/15")
    
    print(f"\nCategory distribution:")
    for cat, count in overall_cat.most_common():
        print(f"  {cat}: {count} ({100*count/len(all_seeds):.1f}%)")
    
    print(f"\nPriority distribution:")
    for pri, count in overall_pri.most_common():
        print(f"  {pri}: {count} ({100*count/len(all_seeds):.1f}%)")
    
    print(f"\nLength distribution:")
    for length_bin, count in sorted(overall_len.items()):
        print(f"  {length_bin}: {count} ({100*count/len(all_seeds):.1f}%)")
    
    print(f"\nTop 15 customers in seeds:")
    for cust, count in overall_customer.most_common(15):
        print(f"  {cust}: {count} ({100*count/len(all_seeds):.1f}%)")
    
    print(f"\nOutput: {SAMPLED_DIR}")
    print("=" * 70)


if __name__ == '__main__':
    test = '--test' in sys.argv
    run(test_mode=test)
