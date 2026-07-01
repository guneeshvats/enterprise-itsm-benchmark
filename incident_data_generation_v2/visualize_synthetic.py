"""
Synthetic Dataset Visualizations — V2 Pipeline
=================================================
Generates professional, research-grade visualizations of the final
synthetic ITSM incident dataset. All plots are well-labeled with
titles, axis labels, annotations, and consistent styling.

Input:  synthetic_data/_synthetic_dataset.json
Output: synthetic_data/visualizations/*.png

Run on AIDE:
  python visualize_synthetic.py
"""

import os
import sys
import json
import math
from datetime import datetime
from collections import Counter, defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SYNTHETIC_DIR = os.path.join(BASE_DIR, 'synthetic_data')
INPUT_FILE = os.path.join(SYNTHETIC_DIR, '_synthetic_dataset.json')
VIZ_DIR = os.path.join(SYNTHETIC_DIR, 'visualizations')


# ============================================================
# Style constants
# ============================================================
COLORS_MAIN = ['#2196F3', '#4CAF50', '#FF9800', '#F44336', '#9C27B0',
               '#00BCD4', '#FF5722', '#795548', '#607D8B', '#E91E63',
               '#3F51B5', '#009688', '#FFC107', '#8BC34A', '#CDDC39',
               '#673AB7', '#03A9F4', '#FF6F00', '#AD1457', '#1B5E20']

PRIORITY_COLORS = {
    'P1-Critical': '#D32F2F',
    'P2-High': '#FF9800',
    'P3-Moderate': '#FFC107',
    'P4-Low': '#4CAF50',
    'P5-Planning': '#2196F3',
}

PRIORITY_ORDER = ['P1-Critical', 'P2-High', 'P3-Moderate', 'P4-Low', 'P5-Planning']

IMPACT_COLORS = {'1-High': '#D32F2F', '2-Medium': '#FF9800', '3-Low': '#4CAF50'}
URGENCY_COLORS = {'1-High': '#D32F2F', '2-Medium': '#FF9800', '3-Low': '#4CAF50'}

FIGSIZE_WIDE = (14, 7)
FIGSIZE_SQUARE = (10, 8)
FIGSIZE_TALL = (12, 9)
DPI = 150


def load_data():
    """Load synthetic dataset."""
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data.get('records', [])


def save_fig(fig, name):
    """Save figure and close."""
    path = os.path.join(VIZ_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {name}")


# ============================================================
# Plot 1: Category Distribution (horizontal bar)
# ============================================================
def plot_category_distribution(records):
    cat_counts = Counter(r.get('category', 'Unknown') for r in records)
    cats = sorted(cat_counts.keys(), key=lambda c: cat_counts[c])
    counts = [cat_counts[c] for c in cats]
    
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    colors = [COLORS_MAIN[i % len(COLORS_MAIN)] for i in range(len(cats))]
    bars = ax.barh(range(len(cats)), counts, color=colors, edgecolor='white', linewidth=0.5)
    
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(cats, fontsize=10)
    ax.set_xlabel('Number of Incidents', fontsize=12, fontweight='bold')
    ax.set_title('Synthetic Dataset — Category Distribution', fontsize=14, fontweight='bold', pad=15)
    
    for bar, count in zip(bars, counts):
        pct = 100 * count / len(records)
        ax.text(bar.get_width() + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{count} ({pct:.1f}%)', va='center', fontsize=9, fontweight='bold')
    
    ax.set_xlim(0, max(counts) * 1.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.text(0.98, 0.02, f'N = {len(records)}', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=10, fontstyle='italic', color='gray')
    
    fig.tight_layout()
    save_fig(fig, '01_category_distribution.png')


# ============================================================
# Plot 2: Priority Distribution (donut chart)
# ============================================================
def plot_priority_distribution(records):
    pri_counts = Counter(r.get('priority', 'Unknown') for r in records)
    
    labels = [p for p in PRIORITY_ORDER if p in pri_counts]
    sizes = [pri_counts[p] for p in labels]
    colors = [PRIORITY_COLORS.get(p, '#999') for p in labels]
    
    fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)
    wedges, texts, autotexts = ax.pie(
        sizes, labels=None, autopct='%1.1f%%', startangle=90,
        colors=colors, pctdistance=0.75, wedgeprops=dict(width=0.4, edgecolor='white', linewidth=2)
    )
    
    for t in autotexts:
        t.set_fontsize(11)
        t.set_fontweight('bold')
    
    ax.legend(
        [f'{l} ({c})' for l, c in zip(labels, sizes)],
        loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=11
    )
    
    ax.set_title('Synthetic Dataset — Priority Distribution', fontsize=14, fontweight='bold', pad=20)
    centre_circle = plt.Circle((0, 0), 0.55, fc='white')
    ax.add_patch(centre_circle)
    ax.text(0, 0, f'N={len(records)}', ha='center', va='center', fontsize=14, fontweight='bold', color='#555')
    
    fig.tight_layout()
    save_fig(fig, '02_priority_distribution.png')


# ============================================================
# Plot 3: Top 20 Subcategories (horizontal bar)
# ============================================================
def plot_top_subcategories(records):
    sub_counts = Counter(r.get('subcategory', 'Unknown') for r in records)
    top20 = sub_counts.most_common(20)
    
    labels = [s for s, _ in reversed(top20)]
    counts = [c for _, c in reversed(top20)]
    
    fig, ax = plt.subplots(figsize=FIGSIZE_TALL)
    colors = [COLORS_MAIN[i % len(COLORS_MAIN)] for i in range(len(labels))]
    bars = ax.barh(range(len(labels)), counts, color=colors, edgecolor='white', linewidth=0.5)
    
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel('Number of Incidents', fontsize=12, fontweight='bold')
    ax.set_title('Synthetic Dataset — Top 20 Subcategories', fontsize=14, fontweight='bold', pad=15)
    
    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{count}', va='center', fontsize=9, fontweight='bold')
    
    ax.set_xlim(0, max(counts) * 1.15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    fig.tight_layout()
    save_fig(fig, '03_top_subcategories.png')


# ============================================================
# Plot 4: Category × Priority Heatmap
# ============================================================
def plot_category_priority_heatmap(records):
    cats = sorted(set(r.get('category', '?') for r in records))
    priorities = [p for p in PRIORITY_ORDER if p in set(r.get('priority', '?') for r in records)]
    
    matrix = np.zeros((len(cats), len(priorities)))
    for r in records:
        cat = r.get('category', '?')
        pri = r.get('priority', '?')
        if cat in cats and pri in priorities:
            matrix[cats.index(cat)][priorities.index(pri)] += 1
    
    fig, ax = plt.subplots(figsize=(12, max(8, len(cats) * 0.5)))
    im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto')
    
    ax.set_xticks(range(len(priorities)))
    ax.set_xticklabels(priorities, fontsize=11, fontweight='bold')
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(cats, fontsize=10)
    
    for i in range(len(cats)):
        for j in range(len(priorities)):
            val = int(matrix[i][j])
            if val > 0:
                color = 'white' if val > matrix.max() * 0.6 else 'black'
                ax.text(j, i, str(val), ha='center', va='center', fontsize=9, fontweight='bold', color=color)
    
    ax.set_title('Synthetic Dataset — Category × Priority Heatmap', fontsize=14, fontweight='bold', pad=15)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Incident Count', fontsize=11)
    
    fig.tight_layout()
    save_fig(fig, '04_category_priority_heatmap.png')


# ============================================================
# Plot 5: Impact × Urgency Matrix
# ============================================================
def plot_impact_urgency_matrix(records):
    impacts = ['1-High', '2-Medium', '3-Low']
    urgencies = ['1-High', '2-Medium', '3-Low']
    
    matrix = np.zeros((3, 3))
    for r in records:
        imp = r.get('impact', '?')
        urg = r.get('urgency', '?')
        if imp in impacts and urg in urgencies:
            matrix[impacts.index(imp)][urgencies.index(urg)] += 1
    
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(matrix, cmap='Blues', aspect='auto')
    
    ax.set_xticks(range(3))
    ax.set_xticklabels(urgencies, fontsize=12, fontweight='bold')
    ax.set_yticks(range(3))
    ax.set_yticklabels(impacts, fontsize=12, fontweight='bold')
    ax.set_xlabel('Urgency', fontsize=13, fontweight='bold')
    ax.set_ylabel('Impact', fontsize=13, fontweight='bold')
    
    for i in range(3):
        for j in range(3):
            val = int(matrix[i][j])
            pct = 100 * val / len(records) if len(records) > 0 else 0
            color = 'white' if val > matrix.max() * 0.6 else 'black'
            ax.text(j, i, f'{val}\n({pct:.1f}%)', ha='center', va='center',
                    fontsize=12, fontweight='bold', color=color)
    
    ax.set_title('Synthetic Dataset — Impact × Urgency Matrix', fontsize=14, fontweight='bold', pad=15)
    
    fig.tight_layout()
    save_fig(fig, '05_impact_urgency_matrix.png')


# ============================================================
# Plot 6: Assignment Group Distribution (top 15)
# ============================================================
def plot_assignment_groups(records):
    grp_counts = Counter(r.get('assignment_group', 'Unknown') for r in records)
    top15 = grp_counts.most_common(15)
    
    labels = [g for g, _ in reversed(top15)]
    counts = [c for _, c in reversed(top15)]
    
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    bars = ax.barh(range(len(labels)), counts, color='#2196F3', edgecolor='white', linewidth=0.5)
    
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel('Number of Incidents', fontsize=12, fontweight='bold')
    ax.set_title('Synthetic Dataset — Top 15 Assignment Groups', fontsize=14, fontweight='bold', pad=15)
    
    for bar, count in zip(bars, counts):
        pct = 100 * count / len(records)
        ax.text(bar.get_width() + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{count} ({pct:.1f}%)', va='center', fontsize=9, fontweight='bold')
    
    ax.set_xlim(0, max(counts) * 1.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    fig.tight_layout()
    save_fig(fig, '06_assignment_groups.png')


# ============================================================
# Plot 7: Contact Type Distribution (pie chart)
# ============================================================
def plot_contact_types(records):
    ct_counts = Counter(r.get('contact_type', 'Unknown') for r in records)
    
    labels = [k for k, _ in ct_counts.most_common()]
    sizes = [v for _, v in ct_counts.most_common()]
    colors = COLORS_MAIN[:len(labels)]
    
    fig, ax = plt.subplots(figsize=(9, 7))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, autopct='%1.1f%%', startangle=140,
        colors=colors, pctdistance=0.8, wedgeprops=dict(edgecolor='white', linewidth=2)
    )
    
    for t in texts:
        t.set_fontsize(11)
    for t in autotexts:
        t.set_fontsize(10)
        t.set_fontweight('bold')
    
    ax.set_title('Synthetic Dataset — Contact Type Distribution', fontsize=14, fontweight='bold', pad=20)
    
    fig.tight_layout()
    save_fig(fig, '07_contact_types.png')


# ============================================================
# Plot 8: Short Description Length Distribution
# ============================================================
def plot_description_lengths(records):
    sd_lengths = [len(r.get('short_description', '')) for r in records]
    desc_lengths = [len(r.get('description', '')) for r in records]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Short description
    ax1.hist(sd_lengths, bins=30, color='#2196F3', edgecolor='white', alpha=0.85)
    ax1.axvline(np.mean(sd_lengths), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(sd_lengths):.0f}')
    ax1.axvline(np.median(sd_lengths), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(sd_lengths):.0f}')
    ax1.set_xlabel('Character Length', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax1.set_title('Short Description Length', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    # Full description
    ax2.hist(desc_lengths, bins=30, color='#4CAF50', edgecolor='white', alpha=0.85)
    ax2.axvline(np.mean(desc_lengths), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(desc_lengths):.0f}')
    ax2.axvline(np.median(desc_lengths), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(desc_lengths):.0f}')
    ax2.set_xlabel('Character Length', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax2.set_title('Description Length', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    fig.suptitle('Synthetic Dataset — Text Length Distributions', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, '08_description_lengths.png')


# ============================================================
# Plot 9: Resolution Code Distribution
# ============================================================
def plot_resolution_codes(records):
    rc_counts = Counter(r.get('resolution_code', 'Unknown') for r in records)
    
    labels = [k for k, _ in rc_counts.most_common()]
    counts = [v for _, v in rc_counts.most_common()]
    colors = ['#4CAF50', '#FF9800', '#2196F3', '#F44336'][:len(labels)]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(range(len(labels)), counts, color=colors, edgecolor='white', linewidth=1.5)
    
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=10, fontweight='bold', rotation=15, ha='right')
    ax.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax.set_title('Synthetic Dataset — Resolution Code Distribution', fontsize=14, fontweight='bold', pad=15)
    
    for bar, count in zip(bars, counts):
        pct = 100 * count / len(records)
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(counts) * 0.01,
                f'{count}\n({pct:.1f}%)', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_ylim(0, max(counts) * 1.15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    fig.tight_layout()
    save_fig(fig, '09_resolution_codes.png')


# ============================================================
# Plot 10: Work Notes Count Distribution
# ============================================================
def plot_work_notes_stats(records):
    wn_counts = [len(r.get('work_notes', [])) for r in records]
    svc_counts = [len(r.get('impacted_services', [])) for r in records]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Work notes count
    wn_counter = Counter(wn_counts)
    x = sorted(wn_counter.keys())
    y = [wn_counter[k] for k in x]
    ax1.bar(x, y, color='#9C27B0', edgecolor='white', linewidth=1)
    ax1.set_xlabel('Number of Work Notes', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Number of Incidents', fontsize=12, fontweight='bold')
    ax1.set_title('Work Notes per Incident', fontsize=13, fontweight='bold')
    for xi, yi in zip(x, y):
        ax1.text(xi, yi + max(y) * 0.01, str(yi), ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    # Impacted services count
    svc_counter = Counter(svc_counts)
    x2 = sorted(svc_counter.keys())
    y2 = [svc_counter[k] for k in x2]
    ax2.bar(x2, y2, color='#00BCD4', edgecolor='white', linewidth=1)
    ax2.set_xlabel('Number of Impacted Services', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Number of Incidents', fontsize=12, fontweight='bold')
    ax2.set_title('Impacted Services per Incident', fontsize=13, fontweight='bold')
    for xi, yi in zip(x2, y2):
        ax2.text(xi, yi + max(y2) * 0.01, str(yi), ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    fig.suptitle('Synthetic Dataset — Array Field Statistics', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, '10_work_notes_services.png')


# ============================================================
# Plot 11: Field Completeness (fill rate)
# ============================================================
def plot_field_completeness(records):
    all_fields = [
        'number', 'short_description', 'description', 'priority', 'category',
        'subcategory', 'assignment_group', 'impact', 'urgency', 'state',
        'contact_type', 'opened_at', 'resolved_at', 'closed_at', 'close_notes',
        'work_notes', 'affected_ci', 'impacted_services', 'resolution_code',
        'caller_id', 'assigned_to', 'sys_id'
    ]
    
    fill_rates = []
    for field in all_fields:
        filled = sum(1 for r in records if r.get(field) and r[field] != '' and r[field] != [])
        fill_rates.append(100 * filled / len(records))
    
    fig, ax = plt.subplots(figsize=(14, 8))
    colors = ['#4CAF50' if rate >= 95 else '#FF9800' if rate >= 80 else '#F44336' for rate in fill_rates]
    bars = ax.barh(range(len(all_fields)), fill_rates, color=colors, edgecolor='white', linewidth=0.5)
    
    ax.set_yticks(range(len(all_fields)))
    ax.set_yticklabels(all_fields, fontsize=10)
    ax.set_xlabel('Fill Rate (%)', fontsize=12, fontweight='bold')
    ax.set_title('Synthetic Dataset — Field Completeness', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlim(0, 110)
    ax.axvline(95, color='green', linestyle='--', alpha=0.5, label='95% threshold')
    ax.axvline(80, color='orange', linestyle='--', alpha=0.5, label='80% threshold')
    
    for bar, rate in zip(bars, fill_rates):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f'{rate:.1f}%', va='center', fontsize=9, fontweight='bold')
    
    ax.legend(fontsize=10, loc='lower right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    fig.tight_layout()
    save_fig(fig, '11_field_completeness.png')


# ============================================================
# Plot 12: Resolution Time by Priority (box plot)
# ============================================================
def plot_resolution_time_by_priority(records):
    from dateutil import parser as dtparser
    
    priority_times = defaultdict(list)
    for r in records:
        opened = r.get('opened_at', '')
        resolved = r.get('resolved_at', '')
        pri = r.get('priority', '?')
        if opened and resolved and pri in PRIORITY_ORDER:
            try:
                t_open = dtparser.parse(opened)
                t_resolve = dtparser.parse(resolved)
                hours = (t_resolve - t_open).total_seconds() / 3600
                if 0 < hours < 500:  # reasonable range
                    priority_times[pri].append(hours)
            except (ValueError, TypeError):
                pass
    
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    
    present = [p for p in PRIORITY_ORDER if priority_times.get(p)]
    data = [priority_times[p] for p in present]
    colors = [PRIORITY_COLORS.get(p, '#999') for p in present]
    
    bp = ax.boxplot(data, labels=present, patch_artist=True, widths=0.6,
                    showfliers=True, flierprops=dict(marker='o', markerfacecolor='gray', markersize=4, alpha=0.5))
    
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    # Add median labels
    for i, d in enumerate(data):
        median_val = np.median(d)
        ax.text(i + 1, median_val, f'{median_val:.1f}h', ha='center', va='bottom',
                fontsize=10, fontweight='bold', color='black',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
    
    # Expected SLA ranges as reference lines
    sla_ranges = {'P1-Critical': 4, 'P2-High': 24, 'P3-Moderate': 72, 'P4-Low': 168, 'P5-Planning': 336}
    for i, p in enumerate(present):
        if p in sla_ranges:
            ax.hlines(sla_ranges[p], i + 0.6, i + 1.4, colors='red', linestyles='dashed', alpha=0.5, linewidth=1.5)
    
    ax.set_ylabel('Resolution Time (hours)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Priority', fontsize=12, fontweight='bold')
    ax.set_title('Synthetic Dataset — Resolution Time by Priority\n(Red dashed = expected SLA target)',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f'{y:.0f}h'))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3)
    
    # Stats table below
    stats_text = '  |  '.join([f'{p}: n={len(priority_times[p])}, med={np.median(priority_times[p]):.1f}h'
                                for p in present])
    ax.text(0.5, -0.12, stats_text, transform=ax.transAxes, fontsize=9,
            ha='center', va='top', color='gray', fontstyle='italic')
    
    fig.tight_layout()
    save_fig(fig, '12_resolution_time_by_priority.png')


# ============================================================
# Plot 13: SLA Breach Analysis
# ============================================================
def plot_sla_breach_analysis(records):
    # SLA breach rate by priority
    breach_data = defaultdict(lambda: {'breach': 0, 'no_breach': 0})
    for r in records:
        pri = r.get('priority', '?')
        if pri in PRIORITY_ORDER:
            if r.get('sla_breach') is True:
                breach_data[pri]['breach'] += 1
            else:
                breach_data[pri]['no_breach'] += 1
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Left: Stacked bar by priority
    present = [p for p in PRIORITY_ORDER if p in breach_data]
    breach_counts = [breach_data[p]['breach'] for p in present]
    no_breach_counts = [breach_data[p]['no_breach'] for p in present]
    
    x = range(len(present))
    ax1.bar(x, no_breach_counts, label='Within SLA', color='#4CAF50', edgecolor='white')
    ax1.bar(x, breach_counts, bottom=no_breach_counts, label='SLA Breached', color='#F44336', edgecolor='white')
    
    ax1.set_xticks(x)
    ax1.set_xticklabels(present, fontsize=10, fontweight='bold')
    ax1.set_ylabel('Number of Incidents', fontsize=12, fontweight='bold')
    ax1.set_title('SLA Breach by Priority', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    # Add percentage labels
    for i, (b, nb) in enumerate(zip(breach_counts, no_breach_counts)):
        total = b + nb
        if total > 0:
            pct = 100 * b / total
            ax1.text(i, total + max(b + nb for b, nb in zip(breach_counts, no_breach_counts)) * 0.01,
                     f'{pct:.0f}% breach', ha='center', va='bottom', fontsize=9, fontweight='bold', color='#F44336')
    
    # Right: Overall SLA breach donut
    total_breach = sum(breach_counts)
    total_ok = sum(no_breach_counts)
    
    ax2.pie([total_ok, total_breach],
            labels=[f'Within SLA\n({total_ok})', f'Breached\n({total_breach})'],
            autopct='%1.1f%%', colors=['#4CAF50', '#F44336'],
            wedgeprops=dict(width=0.4, edgecolor='white', linewidth=2),
            pctdistance=0.75, startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
    centre = plt.Circle((0, 0), 0.55, fc='white')
    ax2.add_patch(centre)
    ax2.set_title('Overall SLA Compliance', fontsize=13, fontweight='bold')
    
    fig.suptitle('Synthetic Dataset — SLA Breach Analysis', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, '13_sla_breach_analysis.png')


# ============================================================
# Plot 14: Reassignment & Escalation Patterns
# ============================================================
def plot_reassignment_escalation(records):
    reassign_counts = Counter(r.get('reassignment_count', 0) for r in records)
    escalated_counts = Counter(str(r.get('escalated', False)) for r in records)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Reassignment count
    x = sorted(reassign_counts.keys())
    y = [reassign_counts[k] for k in x]
    colors = ['#4CAF50' if k == 0 else '#FF9800' if k <= 2 else '#F44336' for k in x]
    ax1.bar(x, y, color=colors, edgecolor='white', linewidth=1)
    ax1.set_xlabel('Reassignment Count', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Number of Incidents', fontsize=12, fontweight='bold')
    ax1.set_title('Reassignment Count Distribution', fontsize=13, fontweight='bold')
    for xi, yi in zip(x, y):
        pct = 100 * yi / len(records)
        ax1.text(xi, yi + max(y) * 0.01, f'{yi}\n({pct:.1f}%)', ha='center', va='bottom',
                 fontsize=9, fontweight='bold')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    # Escalation
    esc_labels = ['Not Escalated', 'Escalated']
    esc_values = [escalated_counts.get('False', 0), escalated_counts.get('True', 0)]
    esc_colors = ['#4CAF50', '#FF9800']
    ax2.bar(esc_labels, esc_values, color=esc_colors, edgecolor='white', linewidth=1.5, width=0.5)
    ax2.set_ylabel('Number of Incidents', fontsize=12, fontweight='bold')
    ax2.set_title('Escalation Distribution', fontsize=13, fontweight='bold')
    for i, v in enumerate(esc_values):
        pct = 100 * v / len(records)
        ax2.text(i, v + max(esc_values) * 0.01, f'{v} ({pct:.1f}%)', ha='center', va='bottom',
                 fontsize=11, fontweight='bold')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    fig.suptitle('Synthetic Dataset — Reassignment & Escalation', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, '14_reassignment_escalation.png')


# ============================================================
# Plot 15: Short Description vs Description Length Scatter
# ============================================================
def plot_sd_vs_desc_scatter(records):
    sd_lens = []
    desc_lens = []
    priorities = []
    
    for r in records:
        sd_lens.append(len(r.get('short_description', '')))
        desc_lens.append(len(r.get('description', '')))
        priorities.append(r.get('priority', 'Unknown'))
    
    fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)
    
    for pri in PRIORITY_ORDER:
        idx = [i for i, p in enumerate(priorities) if p == pri]
        if idx:
            ax.scatter([sd_lens[i] for i in idx], [desc_lens[i] for i in idx],
                       c=PRIORITY_COLORS.get(pri, '#999'), label=pri, alpha=0.6, s=40, edgecolors='white', linewidth=0.5)
    
    ax.set_xlabel('Short Description Length (chars)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Description Length (chars)', fontsize=12, fontweight='bold')
    ax.set_title('Synthetic Dataset — Short Description vs Description Length\n(colored by priority)',
                 fontsize=14, fontweight='bold', pad=15)
    ax.legend(fontsize=10, loc='upper left')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.2)
    
    # Add diagonal reference line (desc should be longer)
    max_val = max(max(sd_lens), max(desc_lens))
    ax.plot([0, max_val], [0, max_val], 'r--', alpha=0.3, label='Equal length')
    
    # Stats annotation
    ratio = np.mean([d / s if s > 0 else 0 for s, d in zip(sd_lens, desc_lens)])
    ax.text(0.98, 0.02, f'Avg desc/sd ratio: {ratio:.1f}x', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=10, fontstyle='italic', color='gray',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    fig.tight_layout()
    save_fig(fig, '15_sd_vs_desc_scatter.png')


# ============================================================
# Plot 16: Severity Distribution
# ============================================================
def plot_severity_distribution(records):
    sev_counts = Counter(r.get('severity', 'Unknown') for r in records)
    
    labels = sorted(sev_counts.keys())
    counts = [sev_counts[l] for l in labels]
    colors = ['#D32F2F' if '1' in l else '#FF9800' if '2' in l else '#4CAF50' for l in labels]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(range(len(labels)), counts, color=colors, edgecolor='white', linewidth=1.5, width=0.6)
    
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=12, fontweight='bold')
    ax.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax.set_title('Synthetic Dataset — Severity Distribution', fontsize=14, fontweight='bold', pad=15)
    
    for bar, count in zip(bars, counts):
        pct = 100 * count / len(records)
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(counts) * 0.01,
                f'{count} ({pct:.1f}%)', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylim(0, max(counts) * 1.15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    fig.tight_layout()
    save_fig(fig, '16_severity_distribution.png')


# ============================================================
# Plot 17: Location & Department Distribution (top 10 each)
# ============================================================
def plot_location_department(records):
    loc_counts = Counter(r.get('location', 'Unknown') for r in records)
    dept_counts = Counter(r.get('department', 'Unknown') for r in records)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    
    # Locations top 10
    top_locs = loc_counts.most_common(10)
    loc_labels = [l for l, _ in reversed(top_locs)]
    loc_vals = [c for _, c in reversed(top_locs)]
    ax1.barh(range(len(loc_labels)), loc_vals, color='#2196F3', edgecolor='white')
    ax1.set_yticks(range(len(loc_labels)))
    ax1.set_yticklabels(loc_labels, fontsize=10)
    ax1.set_xlabel('Count', fontsize=12, fontweight='bold')
    ax1.set_title(f'Top 10 Locations (of {len(loc_counts)} unique)', fontsize=13, fontweight='bold')
    for i, (bar_val, label) in enumerate(zip(loc_vals, loc_labels)):
        ax1.text(bar_val + max(loc_vals) * 0.01, i, str(bar_val), va='center', fontsize=9, fontweight='bold')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    # Departments top 10
    top_depts = dept_counts.most_common(10)
    dept_labels = [l for l, _ in reversed(top_depts)]
    dept_vals = [c for _, c in reversed(top_depts)]
    ax2.barh(range(len(dept_labels)), dept_vals, color='#FF9800', edgecolor='white')
    ax2.set_yticks(range(len(dept_labels)))
    ax2.set_yticklabels(dept_labels, fontsize=10)
    ax2.set_xlabel('Count', fontsize=12, fontweight='bold')
    ax2.set_title(f'Top 10 Departments (of {len(dept_counts)} unique)', fontsize=13, fontweight='bold')
    for i, bar_val in enumerate(dept_vals):
        ax2.text(bar_val + max(dept_vals) * 0.01, i, str(bar_val), va='center', fontsize=9, fontweight='bold')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    fig.suptitle('Synthetic Dataset — Location & Department Distribution', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, '17_location_department.png')


# ============================================================
# Plot 18: Timestamp Sanity Check
# ============================================================
def plot_timestamp_sanity(records):
    from dateutil import parser as dtparser
    
    open_to_resolve = []
    resolve_to_close = []
    open_hours = []  # hour of day when opened
    
    for r in records:
        try:
            t_open = dtparser.parse(r.get('opened_at', ''))
            t_resolve = dtparser.parse(r.get('resolved_at', ''))
            t_close = dtparser.parse(r.get('closed_at', ''))
            
            or_hours = (t_resolve - t_open).total_seconds() / 3600
            rc_hours = (t_close - t_resolve).total_seconds() / 3600
            
            if 0 <= or_hours < 500:
                open_to_resolve.append(or_hours)
            if 0 <= rc_hours < 200:
                resolve_to_close.append(rc_hours)
            
            open_hours.append(t_open.hour)
        except (ValueError, TypeError):
            pass
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Opened→Resolved time histogram
    if open_to_resolve:
        axes[0].hist(open_to_resolve, bins=40, color='#2196F3', edgecolor='white', alpha=0.85)
        axes[0].axvline(np.median(open_to_resolve), color='red', linestyle='--', linewidth=2,
                       label=f'Median: {np.median(open_to_resolve):.1f}h')
        axes[0].set_xlabel('Hours', fontsize=11, fontweight='bold')
        axes[0].set_ylabel('Count', fontsize=11, fontweight='bold')
        axes[0].set_title('Opened → Resolved Time', fontsize=12, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].spines['top'].set_visible(False)
        axes[0].spines['right'].set_visible(False)
    
    # Resolved→Closed time histogram
    if resolve_to_close:
        axes[1].hist(resolve_to_close, bins=30, color='#4CAF50', edgecolor='white', alpha=0.85)
        axes[1].axvline(np.median(resolve_to_close), color='red', linestyle='--', linewidth=2,
                       label=f'Median: {np.median(resolve_to_close):.1f}h')
        axes[1].set_xlabel('Hours', fontsize=11, fontweight='bold')
        axes[1].set_ylabel('Count', fontsize=11, fontweight='bold')
        axes[1].set_title('Resolved → Closed Time', fontsize=12, fontweight='bold')
        axes[1].legend(fontsize=10)
        axes[1].spines['top'].set_visible(False)
        axes[1].spines['right'].set_visible(False)
    
    # Hour of day opened
    if open_hours:
        hour_counts = Counter(open_hours)
        hours = list(range(24))
        vals = [hour_counts.get(h, 0) for h in hours]
        axes[2].bar(hours, vals, color='#FF9800', edgecolor='white', alpha=0.85)
        axes[2].set_xlabel('Hour of Day (UTC)', fontsize=11, fontweight='bold')
        axes[2].set_ylabel('Count', fontsize=11, fontweight='bold')
        axes[2].set_title('Incident Open Time (Hour of Day)', fontsize=12, fontweight='bold')
        axes[2].set_xticks(range(0, 24, 3))
        axes[2].spines['top'].set_visible(False)
        axes[2].spines['right'].set_visible(False)
    
    fig.suptitle('Synthetic Dataset — Timestamp Analysis', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, '18_timestamp_analysis.png')


# ============================================================
# Plot 19: Cluster Coverage & Source Customer Distribution
# ============================================================
def plot_cluster_customer_coverage(records):
    cluster_counts = Counter(r.get('source_cluster_id', -1) for r in records)
    customer_counts = Counter(r.get('source_customer', 'Unknown') for r in records)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Cluster coverage
    cids = sorted(cluster_counts.keys())
    counts = [cluster_counts[c] for c in cids]
    colors_c = [COLORS_MAIN[i % len(COLORS_MAIN)] for i in range(len(cids))]
    ax1.bar(range(len(cids)), counts, color=colors_c, edgecolor='white', linewidth=0.5)
    ax1.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Records Generated', fontsize=12, fontweight='bold')
    ax1.set_title(f'Cluster Coverage ({len(cids)} clusters)', fontsize=13, fontweight='bold')
    ax1.set_xticks(range(0, len(cids), max(1, len(cids)//10)))
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.axhline(np.mean(counts), color='red', linestyle='--', alpha=0.5,
                label=f'Mean: {np.mean(counts):.1f}')
    ax1.legend(fontsize=10)
    
    # Top 15 source customers
    top15 = customer_counts.most_common(15)
    c_labels = [c for c, _ in reversed(top15)]
    c_vals = [v for _, v in reversed(top15)]
    ax2.barh(range(len(c_labels)), c_vals, color='#9C27B0', edgecolor='white')
    ax2.set_yticks(range(len(c_labels)))
    ax2.set_yticklabels(c_labels, fontsize=10)
    ax2.set_xlabel('Records', fontsize=12, fontweight='bold')
    ax2.set_title(f'Top 15 Source Customers (of {len(customer_counts)})', fontsize=13, fontweight='bold')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    fig.suptitle('Synthetic Dataset — Provenance & Coverage', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, '19_cluster_customer_coverage.png')


# ============================================================
# Plot 20: Summary Card
# ============================================================
def plot_summary_card(records):
    n = len(records)
    n_cats = len(set(r.get('category', '?') for r in records))
    n_subcats = len(set(r.get('subcategory', '?') for r in records))
    n_groups = len(set(r.get('assignment_group', '?') for r in records))
    n_priorities = len(set(r.get('priority', '?') for r in records))
    
    sd_lengths = [len(r.get('short_description', '')) for r in records]
    desc_lengths = [len(r.get('description', '')) for r in records]
    wn_counts = [len(r.get('work_notes', [])) for r in records]
    
    fallback_count = sum(1 for r in records if r.get('generation_status') == 'fallback')
    
    metrics = [
        ('Total Records', str(n)),
        ('Categories', str(n_cats)),
        ('Subcategories', str(n_subcats)),
        ('Assignment Groups', str(n_groups)),
        ('Priority Levels', str(n_priorities)),
        ('Avg Short Desc Length', f'{np.mean(sd_lengths):.0f} chars'),
        ('Avg Description Length', f'{np.mean(desc_lengths):.0f} chars'),
        ('Avg Work Notes/Incident', f'{np.mean(wn_counts):.1f}'),
        ('Fallback Records', str(fallback_count)),
        ('Success Rate', f'{100 * (n - fallback_count) / n:.1f}%'),
    ]
    
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.axis('off')
    
    ax.text(0.5, 0.95, 'V2 Pipeline — Synthetic Dataset Summary',
            transform=ax.transAxes, fontsize=18, fontweight='bold',
            ha='center', va='top', color='#1565C0')
    
    ax.text(0.5, 0.88, f'Generated: {datetime.now().strftime("%Y-%m-%d")}',
            transform=ax.transAxes, fontsize=11, ha='center', va='top', color='gray')
    
    y_start = 0.78
    for i, (label, value) in enumerate(metrics):
        y = y_start - i * 0.07
        ax.text(0.25, y, label, transform=ax.transAxes, fontsize=13, ha='left', va='center',
                fontweight='bold', color='#333')
        ax.text(0.75, y, value, transform=ax.transAxes, fontsize=13, ha='left', va='center',
                color='#1565C0', fontweight='bold')
    
    # Border
    from matplotlib.patches import FancyBboxPatch
    bbox = FancyBboxPatch((0.05, 0.02), 0.9, 0.94, boxstyle="round,pad=0.02",
                           facecolor='#F5F5F5', edgecolor='#1565C0', linewidth=2,
                           transform=ax.transAxes)
    ax.add_patch(bbox)
    bbox.set_zorder(0)
    
    fig.tight_layout()
    save_fig(fig, '20_summary_card.png')


# ============================================================
# Main
# ============================================================
def run():
    print("=" * 70)
    print("SYNTHETIC DATASET VISUALIZATIONS — V2 Pipeline")
    print("=" * 70)
    
    if not os.path.exists(INPUT_FILE):
        print(f"ERROR: {INPUT_FILE} not found. Run generate_synthetic.py first.")
        return
    
    os.makedirs(VIZ_DIR, exist_ok=True)
    
    records = load_data()
    print(f"Loaded {len(records)} synthetic records")
    print(f"Output: {VIZ_DIR}")
    print(f"Generating 20 visualizations...\n")
    
    plots = [
        ('Category Distribution', plot_category_distribution),
        ('Priority Distribution', plot_priority_distribution),
        ('Top 20 Subcategories', plot_top_subcategories),
        ('Category × Priority Heatmap', plot_category_priority_heatmap),
        ('Impact × Urgency Matrix', plot_impact_urgency_matrix),
        ('Assignment Groups', plot_assignment_groups),
        ('Contact Types', plot_contact_types),
        ('Description Lengths', plot_description_lengths),
        ('Resolution Codes', plot_resolution_codes),
        ('Work Notes & Services', plot_work_notes_stats),
        ('Field Completeness', plot_field_completeness),
        ('Resolution Time by Priority', plot_resolution_time_by_priority),
        ('SLA Breach Analysis', plot_sla_breach_analysis),
        ('Reassignment & Escalation', plot_reassignment_escalation),
        ('Short Desc vs Desc Scatter', plot_sd_vs_desc_scatter),
        ('Severity Distribution', plot_severity_distribution),
        ('Location & Department', plot_location_department),
        ('Timestamp Analysis', plot_timestamp_sanity),
        ('Cluster & Customer Coverage', plot_cluster_customer_coverage),
        ('Summary Card', plot_summary_card),
    ]
    
    for i, (name, func) in enumerate(plots):
        try:
            print(f"  [{i + 1}/{len(plots)}] {name}...", end=' ')
            func(records)
        except Exception as e:
            print(f"ERROR: {e}")
    
    print(f"\n{'=' * 70}")
    print(f"DONE — {len(plots)} visualizations saved to {VIZ_DIR}")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    run()
