"""
Raw Data Field Exploration — V2 Pipeline
==========================================
Explores unique values of categories, subcategories, assignment groups,
and other key fields from the extracted/validated data BEFORE and AFTER
standardization. This helps verify whether standardization was needed.

Output:
  exploration_data/unique_values_before_standardization.json
  exploration_data/unique_values_after_standardization.json
  exploration_data/visualizations/*.png

Run on AIDE:
  python explore_raw_fields.py
"""

import os
import sys
import json
from datetime import datetime
from collections import Counter, defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXTRACTED_DIR = os.path.join(BASE_DIR, 'extracted_data')
VALIDATED_FILE = os.path.join(EXTRACTED_DIR, '_validated_extracted.json')
STANDARDIZED_DIR = os.path.join(BASE_DIR, 'standardized_data')
STANDARDIZED_FILE = os.path.join(STANDARDIZED_DIR, '_standardized_master.json')
OUTPUT_DIR = os.path.join(BASE_DIR, 'exploration_data')
VIZ_DIR = os.path.join(OUTPUT_DIR, 'visualizations')

COLORS = ['#2196F3', '#4CAF50', '#FF9800', '#F44336', '#9C27B0',
          '#00BCD4', '#FF5722', '#795548', '#607D8B', '#E91E63',
          '#3F51B5', '#009688', '#FFC107', '#8BC34A', '#CDDC39',
          '#673AB7', '#03A9F4', '#FF6F00', '#AD1457', '#1B5E20']

DPI = 150


def save_fig(fig, name):
    path = os.path.join(VIZ_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {name}")


def explore_before_standardization(records):
    """Explore fields in the validated extracted data (before standardization)."""
    print("\n--- BEFORE STANDARDIZATION (Validated Extracted Data) ---")
    print(f"Records: {len(records)}")

    # Check which classification fields exist
    classification_fields = ['category', 'subcategory', 'assignment_group']
    field_presence = {}
    
    for field in classification_fields:
        values = [r.get(field) for r in records if r.get(field)]
        unique_vals = sorted(set(str(v) for v in values)) if values else []
        field_presence[field] = {
            'present_count': len(values),
            'present_pct': round(100 * len(values) / len(records), 1) if records else 0,
            'unique_count': len(unique_vals),
            'unique_values': unique_vals[:100],  # cap at 100
        }
        print(f"  {field}: {len(values)}/{len(records)} records ({field_presence[field]['present_pct']}%), "
              f"{len(unique_vals)} unique values")

    # Fields that DO exist in raw extracted data
    available_fields = [
        'priority', 'priority_normalized', 'urgency', 'impact',
        'customer', 'skill_application_version',
        'short_description', 'description', 'issue_summary',
        'affected_ci', 'impacted_services',
    ]
    
    field_stats = {}
    for field in available_fields:
        values = [r.get(field) for r in records if r.get(field)]
        if field in ('short_description', 'description', 'issue_summary'):
            field_stats[field] = {
                'present_count': len(values),
                'present_pct': round(100 * len(values) / len(records), 1),
            }
        else:
            unique_vals = sorted(set(str(v) for v in values)) if values else []
            dist = Counter(str(v) for v in values)
            field_stats[field] = {
                'present_count': len(values),
                'present_pct': round(100 * len(values) / len(records), 1),
                'unique_count': len(unique_vals),
                'unique_values': unique_vals[:100],
                'distribution': dict(dist.most_common(50)),
            }

    # Customer distribution
    customer_dist = Counter(r.get('customer', 'unknown') for r in records)
    
    # Version distribution
    version_dist = Counter(r.get('skill_application_version', 'unknown') for r in records)
    
    # Priority distribution
    priority_dist = Counter(r.get('priority_normalized', r.get('priority', 'unknown')) for r in records)

    result = {
        'exploration_date': datetime.now().isoformat(),
        'total_records': len(records),
        'data_source': 'validated_extracted (before standardization)',
        'classification_fields': field_presence,
        'available_field_stats': field_stats,
        'customer_distribution': dict(customer_dist.most_common()),
        'version_distribution': dict(version_dist.most_common()),
        'priority_distribution': dict(priority_dist.most_common()),
        'total_unique_customers': len(customer_dist),
    }
    
    return result


def explore_after_standardization(records):
    """Explore fields in the standardized data (after LLM classification)."""
    print("\n--- AFTER STANDARDIZATION ---")
    print(f"Records: {len(records)}")

    classification_fields = {
        'category': [],
        'subcategory': [],
        'assignment_group': [],
        'impact': [],
        'urgency': [],
    }
    
    for field in classification_fields:
        values = [r.get(field) for r in records if r.get(field)]
        unique_vals = sorted(set(str(v) for v in values))
        dist = Counter(str(v) for v in values)
        classification_fields[field] = {
            'present_count': len(values),
            'present_pct': round(100 * len(values) / len(records), 1),
            'unique_count': len(unique_vals),
            'unique_values': unique_vals,
            'distribution': dict(dist.most_common()),
        }
        print(f"  {field}: {len(unique_vals)} unique values, "
              f"{len(values)}/{len(records)} present ({classification_fields[field]['present_pct']}%)")

    # Customer distribution in standardized data
    customer_dist = Counter(r.get('customer', 'unknown') for r in records)

    result = {
        'exploration_date': datetime.now().isoformat(),
        'total_records': len(records),
        'data_source': 'standardized (after LLM classification)',
        'classification_fields': classification_fields,
        'customer_distribution': dict(customer_dist.most_common()),
        'total_unique_customers': len(customer_dist),
    }
    
    return result


# ============================================================
# Visualizations
# ============================================================

def viz_field_presence_comparison(before, after):
    """Compare field presence before vs after standardization."""
    fields = ['category', 'subcategory', 'assignment_group']
    before_pcts = [before['classification_fields'].get(f, {}).get('present_pct', 0) for f in fields]
    after_pcts = [after['classification_fields'].get(f, {}).get('present_pct', 0) for f in fields]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(fields))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, before_pcts, width, label='Before Standardization', color='#FF9800', edgecolor='white')
    bars2 = ax.bar(x + width/2, after_pcts, width, label='After Standardization', color='#4CAF50', edgecolor='white')
    
    ax.set_ylabel('Field Fill Rate (%)', fontsize=12, fontweight='bold')
    ax.set_title('Classification Fields — Before vs After Standardization', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(fields, fontsize=12, fontweight='bold')
    ax.set_ylim(0, 115)
    ax.legend(fontsize=11)
    
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    save_fig(fig, '01_field_presence_comparison.png')


def viz_category_distribution(after):
    """Visualize unique categories after standardization."""
    cat_data = after['classification_fields'].get('category', {})
    dist = cat_data.get('distribution', {})
    if not dist:
        print("  SKIP: No category data")
        return
    
    cats = sorted(dist.keys(), key=lambda c: dist[c])
    counts = [dist[c] for c in cats]
    
    fig, ax = plt.subplots(figsize=(14, max(7, len(cats) * 0.4)))
    colors = [COLORS[i % len(COLORS)] for i in range(len(cats))]
    bars = ax.barh(range(len(cats)), counts, color=colors, edgecolor='white', linewidth=0.5)
    
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(cats, fontsize=10)
    ax.set_xlabel('Number of Records', fontsize=12, fontweight='bold')
    ax.set_title(f'Unique Categories After Standardization ({len(cats)} unique)', fontsize=14, fontweight='bold', pad=15)
    
    for bar, count in zip(bars, counts):
        total = sum(counts)
        pct = 100 * count / total if total else 0
        ax.text(bar.get_width() + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{count} ({pct:.1f}%)', va='center', fontsize=9, fontweight='bold')
    
    ax.set_xlim(0, max(counts) * 1.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    save_fig(fig, '02_unique_categories.png')


def viz_subcategory_distribution(after):
    """Visualize top 30 subcategories after standardization."""
    sub_data = after['classification_fields'].get('subcategory', {})
    dist = sub_data.get('distribution', {})
    if not dist:
        print("  SKIP: No subcategory data")
        return
    
    # Top 30
    sorted_items = sorted(dist.items(), key=lambda x: x[1], reverse=True)[:30]
    subs = [s for s, _ in reversed(sorted_items)]
    counts = [c for _, c in reversed(sorted_items)]
    
    fig, ax = plt.subplots(figsize=(14, max(8, len(subs) * 0.35)))
    colors = [COLORS[i % len(COLORS)] for i in range(len(subs))]
    bars = ax.barh(range(len(subs)), counts, color=colors, edgecolor='white', linewidth=0.5)
    
    ax.set_yticks(range(len(subs)))
    ax.set_yticklabels(subs, fontsize=9)
    ax.set_xlabel('Number of Records', fontsize=12, fontweight='bold')
    total_unique = sub_data.get('unique_count', len(dist))
    ax.set_title(f'Top 30 Subcategories After Standardization ({total_unique} total unique)',
                 fontsize=14, fontweight='bold', pad=15)
    
    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{count}', va='center', fontsize=8, fontweight='bold')
    
    ax.set_xlim(0, max(counts) * 1.15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    save_fig(fig, '03_unique_subcategories.png')


def viz_assignment_groups(after):
    """Visualize top 25 assignment groups after standardization."""
    grp_data = after['classification_fields'].get('assignment_group', {})
    dist = grp_data.get('distribution', {})
    if not dist:
        print("  SKIP: No assignment_group data")
        return
    
    sorted_items = sorted(dist.items(), key=lambda x: x[1], reverse=True)[:25]
    groups = [g for g, _ in reversed(sorted_items)]
    counts = [c for _, c in reversed(sorted_items)]
    
    fig, ax = plt.subplots(figsize=(14, max(7, len(groups) * 0.35)))
    bars = ax.barh(range(len(groups)), counts, color='#2196F3', edgecolor='white', linewidth=0.5)
    
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(groups, fontsize=9)
    ax.set_xlabel('Number of Records', fontsize=12, fontweight='bold')
    total_unique = grp_data.get('unique_count', len(dist))
    ax.set_title(f'Top 25 Assignment Groups After Standardization ({total_unique} total unique)',
                 fontsize=14, fontweight='bold', pad=15)
    
    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{count}', va='center', fontsize=8, fontweight='bold')
    
    ax.set_xlim(0, max(counts) * 1.15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    save_fig(fig, '04_unique_assignment_groups.png')


def viz_customer_distribution(before):
    """Visualize records per customer (top 30)."""
    dist = before.get('customer_distribution', {})
    if not dist:
        return
    
    sorted_items = sorted(dist.items(), key=lambda x: x[1], reverse=True)[:30]
    customers = [c for c, _ in reversed(sorted_items)]
    counts = [n for _, n in reversed(sorted_items)]
    
    fig, ax = plt.subplots(figsize=(14, max(8, len(customers) * 0.35)))
    bars = ax.barh(range(len(customers)), counts, color='#9C27B0', edgecolor='white', linewidth=0.5)
    
    ax.set_yticks(range(len(customers)))
    ax.set_yticklabels(customers, fontsize=9)
    ax.set_xlabel('Number of Records', fontsize=12, fontweight='bold')
    total_cust = before.get('total_unique_customers', len(dist))
    ax.set_title(f'Records per Customer — Top 30 ({total_cust} total customers)',
                 fontsize=14, fontweight='bold', pad=15)
    
    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{count}', va='center', fontsize=8, fontweight='bold')
    
    ax.set_xlim(0, max(counts) * 1.15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    save_fig(fig, '05_customer_distribution.png')


def viz_version_distribution(before):
    """Visualize skill_application_version distribution."""
    dist = before.get('version_distribution', {})
    if not dist:
        return
    
    versions = sorted(dist.keys())
    counts = [dist[v] for v in versions]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(range(len(versions)), counts, color='#00BCD4', edgecolor='white', linewidth=1.5)
    
    ax.set_xticks(range(len(versions)))
    ax.set_xticklabels([f'v{v}' for v in versions], fontsize=10, fontweight='bold', rotation=45, ha='right')
    ax.set_ylabel('Number of Records', fontsize=12, fontweight='bold')
    ax.set_title(f'Records by Skill Application Version ({len(versions)} versions)',
                 fontsize=14, fontweight='bold', pad=15)
    
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(counts) * 0.01,
                str(count), ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_ylim(0, max(counts) * 1.12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    save_fig(fig, '06_version_distribution.png')


def viz_priority_before(before):
    """Priority distribution from extracted data (before standardization)."""
    dist = before.get('priority_distribution', {})
    if not dist:
        return
    
    pri_order = ['P1-Critical', 'P2-High', 'P3-Moderate', 'P4-Low', 'P5-Planning']
    pri_colors = {
        'P1-Critical': '#D32F2F', 'P2-High': '#FF9800', 'P3-Moderate': '#FFC107',
        'P4-Low': '#4CAF50', 'P5-Planning': '#2196F3'
    }
    
    labels = [p for p in pri_order if p in dist]
    # Add any not in standard order
    for p in sorted(dist.keys()):
        if p not in labels:
            labels.append(p)
    
    sizes = [dist[p] for p in labels]
    colors = [pri_colors.get(p, '#999') for p in labels]
    
    fig, ax = plt.subplots(figsize=(10, 7))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=None, autopct='%1.1f%%', startangle=90,
        colors=colors, pctdistance=0.75, wedgeprops=dict(width=0.4, edgecolor='white', linewidth=2)
    )
    for t in autotexts:
        t.set_fontsize(11)
        t.set_fontweight('bold')
    
    ax.legend([f'{l} ({c})' for l, c in zip(labels, sizes)],
              loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=11)
    ax.set_title('Priority Distribution (Extracted Data)', fontsize=14, fontweight='bold', pad=20)
    centre = plt.Circle((0, 0), 0.55, fc='white')
    ax.add_patch(centre)
    ax.text(0, 0, f'N={sum(sizes)}', ha='center', va='center', fontsize=14, fontweight='bold', color='#555')
    
    fig.tight_layout()
    save_fig(fig, '07_priority_distribution_raw.png')


def run():
    print("=" * 70)
    print("RAW DATA FIELD EXPLORATION — V2 Pipeline")
    print("=" * 70)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(VIZ_DIR, exist_ok=True)
    
    # --- Before standardization ---
    before_result = None
    if os.path.exists(VALIDATED_FILE):
        print(f"\nLoading validated extracted data: {VALIDATED_FILE}")
        with open(VALIDATED_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        records = data.get('records', [])
        before_result = explore_before_standardization(records)
        
        out_file = os.path.join(OUTPUT_DIR, 'unique_values_before_standardization.json')
        with open(out_file, 'w', encoding='utf-8') as f:
            json.dump(before_result, f, indent=2, ensure_ascii=False)
        print(f"  Saved: {out_file}")
    else:
        print(f"WARNING: {VALIDATED_FILE} not found, skipping pre-standardization exploration")
    
    # --- After standardization ---
    after_result = None
    if os.path.exists(STANDARDIZED_FILE):
        print(f"\nLoading standardized data: {STANDARDIZED_FILE}")
        with open(STANDARDIZED_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        records = data.get('records', [])
        after_result = explore_after_standardization(records)
        
        out_file = os.path.join(OUTPUT_DIR, 'unique_values_after_standardization.json')
        with open(out_file, 'w', encoding='utf-8') as f:
            json.dump(after_result, f, indent=2, ensure_ascii=False)
        print(f"  Saved: {out_file}")
    else:
        print(f"WARNING: {STANDARDIZED_FILE} not found, skipping post-standardization exploration")
    
    # --- Visualizations ---
    print(f"\n--- Generating Visualizations ---")
    
    if before_result and after_result:
        viz_field_presence_comparison(before_result, after_result)
    
    if after_result:
        viz_category_distribution(after_result)
        viz_subcategory_distribution(after_result)
        viz_assignment_groups(after_result)
    
    if before_result:
        viz_customer_distribution(before_result)
        viz_version_distribution(before_result)
        viz_priority_before(before_result)
    
    print(f"\n{'=' * 70}")
    print(f"EXPLORATION COMPLETE")
    print(f"  JSON files: {OUTPUT_DIR}")
    print(f"  Visualizations: {VIZ_DIR}")
    
    # Key insight
    if before_result:
        cat_pct = before_result['classification_fields'].get('category', {}).get('present_pct', 0)
        if cat_pct < 10:
            print(f"\n  INSIGHT: Category field is only {cat_pct}% filled before standardization.")
            print(f"  → Standardization was NEEDED to assign categories/subcategories/groups.")
        else:
            print(f"\n  INSIGHT: Category field is {cat_pct}% filled before standardization.")
            print(f"  → Review if existing values are consistent enough or still need standardization.")
    
    print("=" * 70)


if __name__ == '__main__':
    run()
