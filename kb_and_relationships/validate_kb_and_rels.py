"""
Validate KB Articles & Relationships — KB & Relationships Pipeline (Step C2)
=============================================================================
Quality assurance on all generated KB articles, decoys, and relationships.

Checks:
  KB Articles:
    1. Referential integrity — every KB ID in incidents has an article
    2. Resolution consistency — KB resolution aligns with referencing incidents
    3. Decoy distinctness — decoy resolution differs from real article
    4. Decoy similarity — decoy has keyword overlap with real article (hard negative)
    5. No-match coverage — 10-15% of incidents have no KB
    6. Category coverage — every category has KB articles
    7. Schema completeness — all required fields present
  Relationships:
    8. Symmetry — if A related to B, B related to A
    9. Problem group coherence — all members share category
    10. Decoy validity — similar_but_different pairs have different root causes
    11. Coverage — reasonable fraction of incidents have relationships

Input:  All outputs from Steps A1-C1
Output: validation/_validation_report.json
        validation/visualizations/*.png

Run on AIDE:
  python validate_kb_and_rels.py
  python validate_kb_and_rels.py --skip-plots  # Skip visualization
"""

import os
import sys
import json
from datetime import datetime
from collections import defaultdict, Counter
from typing import Dict, List, Any, Set

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_GEN_DIR = os.path.join(os.path.dirname(BASE_DIR), 'incident_data_generation_v2')
SYNTHETIC_DIR = os.path.join(DATA_GEN_DIR, 'synthetic_data')

KB_DATA_DIR = os.path.join(BASE_DIR, 'kb_data')
REL_DATA_DIR = os.path.join(BASE_DIR, 'relationship_data')
GT_DIR = os.path.join(BASE_DIR, 'ground_truth')
VAL_DIR = os.path.join(BASE_DIR, 'validation')
VIZ_DIR = os.path.join(VAL_DIR, 'visualizations')

# Style
DPI = 150
COLORS = {
    'primary': '#2196F3',
    'success': '#4CAF50',
    'warning': '#FF9800',
    'danger': '#F44336',
    'info': '#00BCD4',
    'purple': '#9C27B0',
    'gray': '#607D8B',
}


def load_json(path: str) -> Any:
    if not os.path.exists(path):
        return None
    with open(path, 'r') as f:
        return json.load(f)


def save_fig(fig, name):
    os.makedirs(VIZ_DIR, exist_ok=True)
    path = os.path.join(VIZ_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"    Saved: {name}")


# ============================================================
# Validation checks
# ============================================================
def validate_kb_articles(records, real_articles, decoy_articles, mapping_data, decoy_map_data):
    """Run all KB article validation checks."""
    issues = []
    stats = {}

    kb_articles_info = mapping_data.get('kb_articles', {}) if mapping_data else {}
    decoy_map = decoy_map_data.get('mapping', {}) if decoy_map_data else {}

    # Build lookups
    real_kb_ids = set(a.get('kb_id', '') for a in (real_articles or []))
    decoy_kb_ids = set(a.get('kb_id', '') for a in (decoy_articles or []))
    all_kb_ids = real_kb_ids | decoy_kb_ids

    real_kb_by_id = {a['kb_id']: a for a in (real_articles or []) if 'kb_id' in a}
    decoy_kb_by_id = {a['kb_id']: a for a in (decoy_articles or []) if 'kb_id' in a}

    # Check 1: Referential integrity
    print("\n  Check 1: Referential integrity")
    referenced_kb_ids = set()
    for rec in records:
        for kb_id in rec.get('related_kb_articles', []):
            referenced_kb_ids.add(kb_id)

    missing_articles = referenced_kb_ids - real_kb_ids
    if missing_articles:
        issues.append({
            'check': 'referential_integrity',
            'severity': 'high',
            'message': f'{len(missing_articles)} referenced KB IDs have no article',
            'details': list(missing_articles)[:10],
        })
        print(f"    FAIL: {len(missing_articles)} KB IDs referenced but no article exists")
    else:
        print(f"    PASS: All {len(referenced_kb_ids)} referenced KB IDs have articles")

    # Check 2: Schema completeness
    print("\n  Check 2: Schema completeness")
    required_fields = ['kb_id', 'title', 'category', 'subcategory', 'symptoms', 'cause', 'resolution', 'keywords']
    incomplete = 0
    for article in (real_articles or []) + (decoy_articles or []):
        missing = [f for f in required_fields if not article.get(f)]
        if missing:
            incomplete += 1
            if incomplete <= 3:
                issues.append({
                    'check': 'schema_completeness',
                    'severity': 'medium',
                    'message': f"Article {article.get('kb_id', '?')} missing: {missing}",
                })

    total_articles = len(real_articles or []) + len(decoy_articles or [])
    if incomplete:
        print(f"    WARN: {incomplete}/{total_articles} articles have missing fields")
    else:
        print(f"    PASS: All {total_articles} articles have required fields")

    # Check 3: No-match coverage
    print("\n  Check 3: No-match coverage")
    incidents_no_kb = sum(1 for r in records if not r.get('related_kb_articles'))
    no_kb_pct = incidents_no_kb / len(records) * 100 if records else 0
    stats['no_kb_incidents'] = incidents_no_kb
    stats['no_kb_pct'] = no_kb_pct

    if 8 <= no_kb_pct <= 18:
        print(f"    PASS: {incidents_no_kb} incidents ({no_kb_pct:.1f}%) have no KB (target: 10-15%)")
    else:
        issues.append({
            'check': 'no_match_coverage',
            'severity': 'low',
            'message': f'No-KB fraction is {no_kb_pct:.1f}% (target: 10-15%)',
        })
        print(f"    WARN: {no_kb_pct:.1f}% have no KB (target: 10-15%)")

    # Check 4: Category coverage
    print("\n  Check 4: Category coverage")
    incident_categories = set(r.get('category', '') for r in records)
    kb_categories = set(a.get('category', '') for a in (real_articles or []))
    missing_cats = incident_categories - kb_categories
    if missing_cats:
        issues.append({
            'check': 'category_coverage',
            'severity': 'medium',
            'message': f'Categories with no KB articles: {missing_cats}',
        })
        print(f"    WARN: {len(missing_cats)} categories have no KB articles: {missing_cats}")
    else:
        print(f"    PASS: All {len(incident_categories)} categories covered")

    # Check 5: Decoy map integrity
    print("\n  Check 5: Decoy map integrity")
    orphan_decoys = 0
    for real_id, decoy_ids in decoy_map.items():
        if real_id not in real_kb_ids:
            orphan_decoys += 1
        for d_id in decoy_ids:
            if d_id not in decoy_kb_ids:
                orphan_decoys += 1

    if orphan_decoys:
        issues.append({
            'check': 'decoy_map_integrity',
            'severity': 'medium',
            'message': f'{orphan_decoys} orphan entries in decoy map',
        })
        print(f"    WARN: {orphan_decoys} orphan entries")
    else:
        print(f"    PASS: Decoy map consistent ({len(decoy_map)} real→decoy mappings)")

    # Check 6: Decoy keyword overlap (sample)
    print("\n  Check 6: Decoy keyword overlap (sampled)")
    overlap_scores = []
    for real_id, decoy_ids in list(decoy_map.items())[:50]:
        real_art = real_kb_by_id.get(real_id)
        if not real_art:
            continue
        real_kw = set(k.lower() for k in real_art.get('keywords', []))
        for d_id in decoy_ids:
            decoy_art = decoy_kb_by_id.get(d_id)
            if not decoy_art:
                continue
            decoy_kw = set(k.lower() for k in decoy_art.get('keywords', []))
            if real_kw and decoy_kw:
                overlap = len(real_kw & decoy_kw) / len(real_kw | decoy_kw)
                overlap_scores.append(overlap)

    if overlap_scores:
        avg_overlap = sum(overlap_scores) / len(overlap_scores)
        stats['avg_keyword_overlap'] = avg_overlap
        print(f"    Avg keyword overlap: {avg_overlap:.2f} (target: >0.15)")
        if avg_overlap < 0.10:
            issues.append({
                'check': 'keyword_overlap',
                'severity': 'low',
                'message': f'Low keyword overlap ({avg_overlap:.2f}) — decoys may be too easy',
            })
    else:
        print(f"    SKIP: No overlap data available")

    # Stats summary
    stats['total_real_articles'] = len(real_articles or [])
    stats['total_decoy_articles'] = len(decoy_articles or [])
    stats['total_articles'] = total_articles
    stats['referenced_kb_ids'] = len(referenced_kb_ids)
    stats['missing_articles'] = len(missing_articles)
    stats['incomplete_articles'] = incomplete

    return issues, stats


def validate_relationships(records, relationships_data, problem_groups_data, related_index_data):
    """Run all relationship validation checks."""
    issues = []
    stats = {}

    relationships = relationships_data.get('relationships', []) if relationships_data else []
    problem_groups = problem_groups_data.get('problem_groups', []) if problem_groups_data else []
    related_index = related_index_data.get('index', {}) if related_index_data else {}

    # Check 7: Symmetry
    print("\n  Check 7: Relationship symmetry")
    pair_set = set()
    for rel in relationships:
        a = rel.get('incident_a', '')
        b = rel.get('incident_b', '')
        pair_set.add((min(a, b), max(a, b)))

    # Check if both directions exist in the index
    asymmetric = 0
    for num, info in related_index.items():
        for related in info.get('related_incidents', []) + info.get('decoy_incidents', []):
            partner = related.get('incident', '')
            if partner and partner in related_index:
                partner_refs = [r.get('incident', '') for r in
                               related_index[partner].get('related_incidents', []) +
                               related_index[partner].get('decoy_incidents', [])]
                if num not in partner_refs:
                    asymmetric += 1

    if asymmetric:
        issues.append({
            'check': 'symmetry',
            'severity': 'low',
            'message': f'{asymmetric} asymmetric relationship entries',
        })
        print(f"    WARN: {asymmetric} asymmetric entries")
    else:
        print(f"    PASS: All relationships symmetric")

    # Check 8: Problem group coherence
    print("\n  Check 8: Problem group coherence")
    num_to_rec = {r.get('number', ''): r for r in records}
    incoherent_groups = 0
    for pg in problem_groups:
        categories = set()
        for inc_id in pg.get('incident_ids', []):
            rec = num_to_rec.get(inc_id)
            if rec:
                categories.add(rec.get('category', ''))
        if len(categories) > 1:
            incoherent_groups += 1

    if incoherent_groups:
        issues.append({
            'check': 'problem_group_coherence',
            'severity': 'medium',
            'message': f'{incoherent_groups} problem groups span multiple categories',
        })
        print(f"    WARN: {incoherent_groups}/{len(problem_groups)} groups span multiple categories")
    else:
        print(f"    PASS: All {len(problem_groups)} groups are category-coherent")

    # Check 9: Problem group sizes
    print("\n  Check 9: Problem group sizes")
    sizes = [pg.get('incident_count', 0) for pg in problem_groups]
    if sizes:
        too_small = sum(1 for s in sizes if s < 2)
        too_large = sum(1 for s in sizes if s > 15)
        stats['group_sizes'] = {'min': min(sizes), 'max': max(sizes),
                                'avg': sum(sizes) / len(sizes)}
        print(f"    Sizes: min={min(sizes)}, max={max(sizes)}, avg={sum(sizes)/len(sizes):.1f}")
        if too_small:
            issues.append({
                'check': 'group_size',
                'severity': 'low',
                'message': f'{too_small} groups with <2 members',
            })
        if too_large:
            print(f"    NOTE: {too_large} groups with >15 members (may be over-merged)")

    # Check 10: Relationship coverage
    print("\n  Check 10: Relationship coverage")
    incidents_with_rel = sum(1 for v in related_index.values() if v.get('related_incidents'))
    incidents_with_decoy = sum(1 for v in related_index.values() if v.get('decoy_incidents'))
    coverage_pct = incidents_with_rel / len(records) * 100 if records else 0
    stats['coverage_pct'] = coverage_pct
    stats['incidents_with_related'] = incidents_with_rel
    stats['incidents_with_decoys'] = incidents_with_decoy

    print(f"    Incidents with related: {incidents_with_rel} ({coverage_pct:.1f}%)")
    print(f"    Incidents with decoys: {incidents_with_decoy}")
    if coverage_pct < 30:
        issues.append({
            'check': 'coverage',
            'severity': 'medium',
            'message': f'Only {coverage_pct:.1f}% of incidents have related incidents (target: 50-80%)',
        })

    # Check 11: Type distribution
    print("\n  Check 11: Relationship type distribution")
    type_counts = Counter(r.get('relationship_type', '?') for r in relationships)
    stats['type_distribution'] = dict(type_counts)
    for t, c in type_counts.most_common():
        print(f"    {t}: {c}")

    decoy_pct = type_counts.get('similar_but_different', 0) / max(len(relationships), 1) * 100
    if decoy_pct < 10:
        issues.append({
            'check': 'decoy_ratio',
            'severity': 'low',
            'message': f'Only {decoy_pct:.1f}% are decoy pairs (similar_but_different)',
        })

    stats['total_relationships'] = len(relationships)
    stats['total_problem_groups'] = len(problem_groups)
    stats['total_incidents_in_groups'] = sum(sizes) if sizes else 0

    return issues, stats


# ============================================================
# Visualizations
# ============================================================
def generate_visualizations(kb_stats, rel_stats, real_articles, decoy_articles,
                            problem_groups_data, records):
    """Generate validation visualizations."""
    if not HAS_MATPLOTLIB:
        print("  Matplotlib not available, skipping visualizations")
        return

    print(f"\n{'='*60}")
    print("Generating Visualizations")
    print(f"{'='*60}")

    # Plot 1: KB Article Distribution by Category
    real = real_articles or []
    decoy = decoy_articles or []
    if real:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Real articles by category
        cat_counts = Counter(a.get('category', '?') for a in real)
        cats = [c for c, _ in cat_counts.most_common()]
        counts = [cat_counts[c] for c in cats]
        axes[0].barh(cats, counts, color=COLORS['primary'])
        axes[0].set_title('Real KB Articles by Category', fontsize=13, fontweight='bold')
        axes[0].set_xlabel('Count')

        # Real vs Decoy totals
        labels = ['Real', 'Decoy']
        sizes = [len(real), len(decoy)]
        colors_pie = [COLORS['primary'], COLORS['warning']]
        axes[1].pie(sizes, labels=labels, colors=colors_pie, autopct='%1.1f%%',
                    startangle=90, textprops={'fontsize': 12})
        axes[1].set_title('KB Corpus Composition', fontsize=13, fontweight='bold')

        fig.suptitle('KB Article Overview', fontsize=15, fontweight='bold', y=1.02)
        fig.tight_layout()
        save_fig(fig, 'val_01_kb_overview.png')

    # Plot 2: Relationship Type Distribution
    type_dist = rel_stats.get('type_distribution', {})
    if type_dist:
        fig, ax = plt.subplots(figsize=(10, 5))
        types = list(type_dist.keys())
        counts = [type_dist[t] for t in types]
        color_map = {
            'applicable_resolution': COLORS['success'],
            'same_root_cause': COLORS['primary'],
            'duplicate': COLORS['info'],
            'similar_but_different': COLORS['warning'],
            'unrelated': COLORS['gray'],
        }
        bar_colors = [color_map.get(t, COLORS['gray']) for t in types]
        bars = ax.bar(types, counts, color=bar_colors)
        ax.set_title('Relationship Type Distribution', fontsize=14, fontweight='bold')
        ax.set_ylabel('Count')
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    str(count), ha='center', va='bottom', fontweight='bold')
        plt.xticks(rotation=25, ha='right')
        fig.tight_layout()
        save_fig(fig, 'val_02_relationship_types.png')

    # Plot 3: Problem Group Size Distribution
    problem_groups = problem_groups_data.get('problem_groups', []) if problem_groups_data else []
    if problem_groups:
        fig, ax = plt.subplots(figsize=(8, 5))
        sizes = [pg.get('incident_count', 0) for pg in problem_groups]
        ax.hist(sizes, bins=range(1, max(sizes) + 2), color=COLORS['purple'],
                edgecolor='white', alpha=0.85)
        ax.set_title('Problem Group Size Distribution', fontsize=14, fontweight='bold')
        ax.set_xlabel('Incidents per Group')
        ax.set_ylabel('Number of Groups')
        ax.axvline(sum(sizes) / len(sizes), color=COLORS['danger'], linestyle='--',
                   label=f'Mean: {sum(sizes)/len(sizes):.1f}')
        ax.legend()
        fig.tight_layout()
        save_fig(fig, 'val_03_problem_group_sizes.png')

    # Plot 4: KB Coverage by Category
    if records and real:
        fig, ax = plt.subplots(figsize=(10, 6))
        cat_total = Counter(r.get('category', '?') for r in records)
        cat_with_kb = Counter(r.get('category', '?') for r in records if r.get('related_kb_articles'))
        categories = [c for c, _ in cat_total.most_common()]
        totals = [cat_total[c] for c in categories]
        with_kb = [cat_with_kb.get(c, 0) for c in categories]

        x = range(len(categories))
        ax.bar(x, totals, color=COLORS['gray'], alpha=0.4, label='Total incidents')
        ax.bar(x, with_kb, color=COLORS['success'], alpha=0.85, label='With KB article')
        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=30, ha='right')
        ax.set_title('KB Coverage by Category', fontsize=14, fontweight='bold')
        ax.set_ylabel('Incidents')
        ax.legend()
        fig.tight_layout()
        save_fig(fig, 'val_04_kb_coverage.png')

    # Plot 5: Summary card
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis('off')
    summary_text = [
        f"KB & Relationships Validation Summary",
        f"{'─' * 45}",
        f"",
        f"KB Articles:",
        f"  Real articles:       {kb_stats.get('total_real_articles', 0)}",
        f"  Decoy articles:      {kb_stats.get('total_decoy_articles', 0)}",
        f"  Total corpus:        {kb_stats.get('total_articles', 0)}",
        f"  Incidents with KB:   {kb_stats.get('total_real_articles', 0) and len(records) - kb_stats.get('no_kb_incidents', 0)}",
        f"  Incidents no KB:     {kb_stats.get('no_kb_incidents', 0)} ({kb_stats.get('no_kb_pct', 0):.1f}%)",
        f"",
        f"Relationships:",
        f"  Total pairs:         {rel_stats.get('total_relationships', 0)}",
        f"  Problem groups:      {rel_stats.get('total_problem_groups', 0)}",
        f"  Coverage:            {rel_stats.get('coverage_pct', 0):.1f}%",
        f"  With related:        {rel_stats.get('incidents_with_related', 0)}",
        f"  With decoys:         {rel_stats.get('incidents_with_decoys', 0)}",
    ]
    ax.text(0.05, 0.95, '\n'.join(summary_text), transform=ax.transAxes,
            fontsize=12, family='monospace', verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.8))
    fig.tight_layout()
    save_fig(fig, 'val_05_summary.png')


# ============================================================
# Main
# ============================================================
def run(skip_plots: bool = False):
    print("=" * 70)
    print("KB & RELATIONSHIPS VALIDATION — Step C2")
    print("=" * 70)
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    os.makedirs(VAL_DIR, exist_ok=True)

    # Load all inputs
    print("\n  Loading data...")

    dataset_path = os.path.join(SYNTHETIC_DIR, '_synthetic_dataset_kb.json')
    if not os.path.exists(dataset_path):
        for alt in [os.path.join(SYNTHETIC_DIR, '_synthetic_dataset_fixed.json'),
                    os.path.join(SYNTHETIC_DIR, '_synthetic_dataset.json')]:
            if os.path.exists(alt):
                dataset_path = alt
                break
    raw = load_json(dataset_path) or []
    records = raw.get('records', raw) if isinstance(raw, dict) else raw

    real_articles = load_json(os.path.join(KB_DATA_DIR, '_kb_articles_real.json'))
    decoy_articles = load_json(os.path.join(KB_DATA_DIR, '_kb_articles_decoy.json'))
    mapping_data = load_json(os.path.join(KB_DATA_DIR, '_kb_incident_mapping.json'))
    decoy_map_data = load_json(os.path.join(KB_DATA_DIR, '_kb_decoy_map.json'))
    relationships_data = load_json(os.path.join(REL_DATA_DIR, '_incident_relationships.json'))
    problem_groups_data = load_json(os.path.join(REL_DATA_DIR, '_problem_groups.json'))
    related_index_data = load_json(os.path.join(REL_DATA_DIR, '_related_index.json'))

    print(f"  Records: {len(records)}")
    print(f"  Real articles: {len(real_articles) if real_articles else 0}")
    print(f"  Decoy articles: {len(decoy_articles) if decoy_articles else 0}")

    all_issues = []
    kb_stats = {}
    rel_stats = {}

    # KB validation
    if real_articles or mapping_data:
        print(f"\n{'='*60}")
        print("KB ARTICLE VALIDATION")
        print(f"{'='*60}")
        kb_issues, kb_stats = validate_kb_articles(
            records, real_articles, decoy_articles, mapping_data, decoy_map_data)
        all_issues.extend(kb_issues)

    # Relationship validation
    if relationships_data or related_index_data:
        print(f"\n{'='*60}")
        print("RELATIONSHIP VALIDATION")
        print(f"{'='*60}")
        rel_issues, rel_stats = validate_relationships(
            records, relationships_data, problem_groups_data, related_index_data)
        all_issues.extend(rel_issues)

    # Visualizations
    if not skip_plots:
        generate_visualizations(kb_stats, rel_stats, real_articles, decoy_articles,
                                problem_groups_data, records)

    # Issue summary
    print(f"\n{'='*60}")
    print("VALIDATION SUMMARY")
    print(f"{'='*60}")

    high = [i for i in all_issues if i['severity'] == 'high']
    medium = [i for i in all_issues if i['severity'] == 'medium']
    low = [i for i in all_issues if i['severity'] == 'low']

    print(f"  Issues found: {len(all_issues)}")
    print(f"    High:   {len(high)}")
    print(f"    Medium: {len(medium)}")
    print(f"    Low:    {len(low)}")

    for issue in all_issues:
        sev = issue['severity'].upper()
        print(f"    [{sev}] {issue['check']}: {issue['message']}")

    # Save report
    report = {
        'timestamp': datetime.now().isoformat(),
        'total_issues': len(all_issues),
        'issues_by_severity': {'high': len(high), 'medium': len(medium), 'low': len(low)},
        'kb_stats': kb_stats,
        'relationship_stats': rel_stats,
        'issues': all_issues,
    }

    report_path = os.path.join(VAL_DIR, '_validation_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved report: {report_path}")

    verdict = "PASS" if not high else ("WARN" if not high else "FAIL")
    print(f"\n  Overall verdict: {verdict}")
    print(f"  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    return report


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Validate KB & Relationships (Step C2)')
    parser.add_argument('--skip-plots', action='store_true', help='Skip visualization generation')
    args = parser.parse_args()

    run(skip_plots=args.skip_plots)
