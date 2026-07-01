"""
Standardized Data Visualizations — V2 Pipeline
=================================================
Generates professional, well-labelled visualizations from standardized data.
Saves all plots to standardized_data/visualizations/

Run on AIDE after standardization:
  python visualize_standardized.py
"""

import os
import json
import sys
from collections import Counter
from datetime import datetime

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for AIDE
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STANDARDIZED_DIR = os.path.join(BASE_DIR, 'standardized_data')
INPUT_FILE = os.path.join(STANDARDIZED_DIR, '_standardized_master.json')
VIZ_DIR = os.path.join(STANDARDIZED_DIR, 'visualizations')

# ============================================================
# Style configuration
# ============================================================
COLORS_MAIN = ['#2196F3', '#4CAF50', '#FF9800', '#F44336', '#9C27B0',
               '#00BCD4', '#FF5722', '#607D8B', '#795548', '#E91E63',
               '#3F51B5', '#009688', '#CDDC39', '#FFC107']

PRIORITY_COLORS = {
    'P1-Critical': '#D32F2F',
    'P2-High': '#F57C00',
    'P3-Moderate': '#FBC02D',
    'P4-Low': '#388E3C',
    'P5-Planning': '#1976D2',
}

IMPACT_COLORS = {'1-High': '#D32F2F', '2-Medium': '#FF9800', '3-Low': '#4CAF50'}

plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.titleweight': 'bold',
    'axes.labelsize': 12,
    'figure.facecolor': 'white',
    'axes.facecolor': '#FAFAFA',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'figure.dpi': 150,
})


def load_data():
    """Load standardized master JSON."""
    print(f"Loading: {INPUT_FILE}")
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    records = data.get('records', [])
    print(f"Loaded {len(records)} records")
    return records


def save_fig(fig, name):
    """Save figure to visualizations directory."""
    path = os.path.join(VIZ_DIR, name)
    fig.savefig(path, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"  Saved: {name}")


# ============================================================
# Plot 1: Category Distribution (Horizontal Bar)
# ============================================================
def plot_category_distribution(records):
    cat_counts = Counter(r.get('category', 'Unknown') for r in records)
    cats = sorted(cat_counts.keys(), key=lambda x: cat_counts[x])
    counts = [cat_counts[c] for c in cats]

    fig, ax = plt.subplots(figsize=(10, max(6, len(cats) * 0.45)))
    colors = [COLORS_MAIN[i % len(COLORS_MAIN)] for i in range(len(cats))]
    bars = ax.barh(cats, counts, color=colors, edgecolor='white', height=0.7)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{count:,}  ({100*count/len(records):.1f}%)',
                va='center', fontsize=10, fontweight='bold')

    ax.set_xlabel('Number of Incidents')
    ax.set_title('Incident Distribution by Category', pad=15)
    ax.set_xlim(0, max(counts) * 1.25)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.text(0.99, 0.01, f'Total: {len(records):,} incidents | V2 Pipeline',
             ha='right', fontsize=8, color='gray')
    save_fig(fig, '01_category_distribution.png')


# ============================================================
# Plot 2: Top 20 Subcategories (Horizontal Bar)
# ============================================================
def plot_subcategory_distribution(records):
    sub_counts = Counter(r.get('subcategory', 'Unknown') for r in records)
    top20 = sub_counts.most_common(20)
    subs = [s for s, _ in reversed(top20)]
    counts = [c for _, c in reversed(top20)]

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = [COLORS_MAIN[i % len(COLORS_MAIN)] for i in range(len(subs))]
    bars = ax.barh(subs, counts, color=colors, edgecolor='white', height=0.7)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{count:,}', va='center', fontsize=9, fontweight='bold')

    ax.set_xlabel('Number of Incidents')
    ax.set_title('Top 20 Subcategories', pad=15)
    ax.set_xlim(0, max(counts) * 1.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.text(0.99, 0.01, f'Total: {len(records):,} incidents | V2 Pipeline',
             ha='right', fontsize=8, color='gray')
    save_fig(fig, '02_subcategory_top20.png')


# ============================================================
# Plot 3: Priority Distribution (Donut Chart)
# ============================================================
def plot_priority_distribution(records):
    pri_counts = Counter(r.get('priority_normalized', 'Unknown') for r in records)

    ordered_priorities = ['P1-Critical', 'P2-High', 'P3-Moderate', 'P4-Low', 'P5-Planning']
    labels = [p for p in ordered_priorities if p in pri_counts]
    sizes = [pri_counts[p] for p in labels]
    colors = [PRIORITY_COLORS.get(p, '#999999') for p in labels]

    fig, ax = plt.subplots(figsize=(8, 8))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors, autopct='%1.1f%%',
        startangle=90, pctdistance=0.82,
        wedgeprops=dict(width=0.4, edgecolor='white', linewidth=2)
    )

    for t in autotexts:
        t.set_fontsize(11)
        t.set_fontweight('bold')
    for t in texts:
        t.set_fontsize(11)

    # Center text
    ax.text(0, 0, f'{sum(sizes):,}\nIncidents', ha='center', va='center',
            fontsize=16, fontweight='bold', color='#333333')

    ax.set_title('Priority Distribution', pad=20, fontsize=16)

    # Legend with counts
    legend_labels = [f'{l}: {s:,}' for l, s in zip(labels, sizes)]
    ax.legend(legend_labels, loc='lower center', bbox_to_anchor=(0.5, -0.08),
              ncol=3, fontsize=10, frameon=False)

    fig.text(0.99, 0.01, 'V2 Pipeline', ha='right', fontsize=8, color='gray')
    save_fig(fig, '03_priority_distribution.png')


# ============================================================
# Plot 4: Assignment Group Distribution (Top 15, Horizontal Bar)
# ============================================================
def plot_assignment_group_distribution(records):
    grp_counts = Counter(r.get('assignment_group', 'Unknown') for r in records)
    top15 = grp_counts.most_common(15)
    groups = [g for g, _ in reversed(top15)]
    counts = [c for _, c in reversed(top15)]

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = [COLORS_MAIN[i % len(COLORS_MAIN)] for i in range(len(groups))]
    bars = ax.barh(groups, counts, color=colors, edgecolor='white', height=0.7)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{count:,}  ({100*count/len(records):.1f}%)',
                va='center', fontsize=9, fontweight='bold')

    ax.set_xlabel('Number of Incidents')
    ax.set_title('Top 15 Assignment Groups', pad=15)
    ax.set_xlim(0, max(counts) * 1.25)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.text(0.99, 0.01, f'Total: {len(records):,} incidents | V2 Pipeline',
             ha='right', fontsize=8, color='gray')
    save_fig(fig, '04_assignment_groups_top15.png')


# ============================================================
# Plot 5: Short Description Character Length Distribution
# ============================================================
def plot_short_desc_length(records):
    lengths = [len(r.get('short_description', '') or '') for r in records]
    lengths = [l for l in lengths if l > 0]

    fig, ax = plt.subplots(figsize=(10, 6))
    n, bins, patches = ax.hist(lengths, bins=50, color='#2196F3', edgecolor='white',
                                alpha=0.85)

    # Color the bins by density
    max_count = max(n)
    for count, patch in zip(n, patches):
        intensity = 0.3 + 0.7 * (count / max_count)
        patch.set_facecolor(plt.cm.Blues(intensity))

    # Stats annotations
    mean_len = np.mean(lengths)
    median_len = np.median(lengths)
    ax.axvline(mean_len, color='#F44336', linestyle='--', linewidth=2, label=f'Mean: {mean_len:.0f} chars')
    ax.axvline(median_len, color='#4CAF50', linestyle='--', linewidth=2, label=f'Median: {median_len:.0f} chars')

    ax.set_xlabel('Character Length')
    ax.set_ylabel('Number of Incidents')
    ax.set_title('Short Description — Character Length Distribution', pad=15)
    ax.legend(fontsize=11, loc='upper right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Text box with stats
    stats_text = (f'Count: {len(lengths):,}\n'
                  f'Min: {min(lengths)}\n'
                  f'Max: {max(lengths)}\n'
                  f'Std Dev: {np.std(lengths):.0f}')
    ax.text(0.97, 0.65, stats_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='#CCCCCC'))

    fig.text(0.99, 0.01, 'V2 Pipeline', ha='right', fontsize=8, color='gray')
    save_fig(fig, '05_short_desc_length.png')


# ============================================================
# Plot 6: Impact vs Urgency Heatmap
# ============================================================
def plot_impact_urgency_heatmap(records):
    impact_vals = ['1-High', '2-Medium', '3-Low']
    urgency_vals = ['1-High', '2-Medium', '3-Low']

    matrix = np.zeros((3, 3), dtype=int)
    for r in records:
        imp = r.get('impact', '2-Medium')
        urg = r.get('urgency', '2-Medium')
        i = impact_vals.index(imp) if imp in impact_vals else 1
        j = urgency_vals.index(urg) if urg in urgency_vals else 1
        matrix[i][j] += 1

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto')

    # Labels
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(urgency_vals, fontsize=12)
    ax.set_yticklabels(impact_vals, fontsize=12)
    ax.set_xlabel('Urgency', fontsize=13, fontweight='bold')
    ax.set_ylabel('Impact', fontsize=13, fontweight='bold')
    ax.set_title('Impact vs Urgency — Incident Heatmap', pad=15)

    # Annotate cells
    for i in range(3):
        for j in range(3):
            val = matrix[i][j]
            pct = 100 * val / len(records)
            color = 'white' if val > matrix.max() * 0.6 else 'black'
            ax.text(j, i, f'{val:,}\n({pct:.1f}%)', ha='center', va='center',
                    fontsize=12, fontweight='bold', color=color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Number of Incidents', fontsize=11)

    fig.text(0.99, 0.01, f'Total: {len(records):,} | V2 Pipeline',
             ha='right', fontsize=8, color='gray')
    save_fig(fig, '06_impact_urgency_heatmap.png')


# ============================================================
# Plot 7: Version Distribution (Bar Chart)
# ============================================================
def plot_version_distribution(records):
    ver_counts = Counter(r.get('skill_application_version', 'Unknown') for r in records)
    # Sort by version string
    versions = sorted(ver_counts.keys())
    counts = [ver_counts[v] for v in versions]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(range(len(versions)), counts, color=COLORS_MAIN[:len(versions)],
                  edgecolor='white', width=0.7)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(counts) * 0.01,
                f'{count:,}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_xticks(range(len(versions)))
    ax.set_xticklabels([f'v{v}' if v else 'Unknown' for v in versions],
                       rotation=45, ha='right', fontsize=10)
    ax.set_ylabel('Number of Incidents')
    ax.set_title('Incidents by Skill Application Version', pad=15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.text(0.99, 0.01, f'Total: {len(records):,} | V2 Pipeline',
             ha='right', fontsize=8, color='gray')
    save_fig(fig, '07_version_distribution.png')


# ============================================================
# Plot 8: Top 15 Customers by Record Count
# ============================================================
def plot_top_customers(records):
    cust_counts = Counter(r.get('customer', 'Unknown') for r in records)
    top15 = cust_counts.most_common(15)
    customers = [c for c, _ in reversed(top15)]
    counts = [n for _, n in reversed(top15)]

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = [COLORS_MAIN[i % len(COLORS_MAIN)] for i in range(len(customers))]
    bars = ax.barh(customers, counts, color=colors, edgecolor='white', height=0.7)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{count:,}', va='center', fontsize=9, fontweight='bold')

    ax.set_xlabel('Number of Incidents')
    ax.set_title('Top 15 Customers by Incident Count', pad=15)
    ax.set_xlim(0, max(counts) * 1.15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.text(0.99, 0.01, f'{len(cust_counts)} total customers | V2 Pipeline',
             ha='right', fontsize=8, color='gray')
    save_fig(fig, '08_top_customers.png')


# ============================================================
# Plot 9: Extraction Quality Score Distribution
# ============================================================
def plot_quality_scores(records):
    scores = [r.get('extraction_quality_score', 0) for r in records]
    score_counts = Counter(scores)
    score_vals = sorted(score_counts.keys())
    counts = [score_counts[s] for s in score_vals]

    fig, ax = plt.subplots(figsize=(10, 6))

    bar_colors = []
    for s in score_vals:
        if s >= 7:
            bar_colors.append('#4CAF50')  # Green - high
        elif s >= 4:
            bar_colors.append('#FF9800')  # Orange - medium
        else:
            bar_colors.append('#F44336')  # Red - low

    bars = ax.bar(score_vals, counts, color=bar_colors, edgecolor='white', width=0.8)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(counts) * 0.01,
                f'{count:,}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_xlabel('Extraction Quality Score')
    ax.set_ylabel('Number of Incidents')
    ax.set_title('Extraction Quality Score Distribution', pad=15)
    ax.set_xticks(range(0, 11))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#4CAF50', label='High (7-10)'),
        Patch(facecolor='#FF9800', label='Medium (4-6)'),
        Patch(facecolor='#F44336', label='Low (0-3)'),
    ]
    ax.legend(handles=legend_elements, fontsize=11, loc='upper left')

    fig.text(0.99, 0.01, 'V2 Pipeline', ha='right', fontsize=8, color='gray')
    save_fig(fig, '09_quality_scores.png')


# ============================================================
# Plot 10: Category × Priority Stacked Bar
# ============================================================
def plot_category_priority_stacked(records):
    cat_counts = Counter(r.get('category', 'Unknown') for r in records)
    top_cats = [c for c, _ in cat_counts.most_common(10)]

    priority_order = ['P1-Critical', 'P2-High', 'P3-Moderate', 'P4-Low', 'P5-Planning']

    # Build matrix
    data_matrix = {}
    for p in priority_order:
        data_matrix[p] = []
        for cat in top_cats:
            count = sum(1 for r in records
                       if r.get('category') == cat
                       and r.get('priority_normalized') == p)
            data_matrix[p].append(count)

    fig, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(len(top_cats))
    width = 0.65
    bottom = np.zeros(len(top_cats))

    for priority in priority_order:
        vals = np.array(data_matrix[priority])
        color = PRIORITY_COLORS.get(priority, '#999999')
        ax.bar(x, vals, width, bottom=bottom, label=priority, color=color, edgecolor='white')
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(top_cats, rotation=35, ha='right', fontsize=10)
    ax.set_ylabel('Number of Incidents')
    ax.set_title('Top 10 Categories by Priority Breakdown', pad=15)
    ax.legend(fontsize=10, loc='upper right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.text(0.99, 0.01, f'Total: {len(records):,} | V2 Pipeline',
             ha='right', fontsize=8, color='gray')
    save_fig(fig, '10_category_priority_stacked.png')


# ============================================================
# Plot 11: Issue Summary Length Distribution
# ============================================================
def plot_issue_summary_length(records):
    lengths = []
    for r in records:
        summary = r.get('issue_summary', '') or ''
        if isinstance(summary, str) and len(summary) > 0:
            lengths.append(len(summary))

    if not lengths:
        print("  SKIP: No issue_summary data")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    n, bins, patches = ax.hist(lengths, bins=50, color='#9C27B0', edgecolor='white', alpha=0.85)

    max_count = max(n) if max(n) > 0 else 1
    for count, patch in zip(n, patches):
        intensity = 0.3 + 0.7 * (count / max_count)
        patch.set_facecolor(plt.cm.Purples(intensity))

    mean_len = np.mean(lengths)
    median_len = np.median(lengths)
    ax.axvline(mean_len, color='#F44336', linestyle='--', linewidth=2, label=f'Mean: {mean_len:.0f} chars')
    ax.axvline(median_len, color='#4CAF50', linestyle='--', linewidth=2, label=f'Median: {median_len:.0f} chars')

    ax.set_xlabel('Character Length')
    ax.set_ylabel('Number of Incidents')
    ax.set_title('Issue Summary (LLM Output) — Character Length Distribution', pad=15)
    ax.legend(fontsize=11, loc='upper right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    stats_text = (f'Count: {len(lengths):,}\n'
                  f'Min: {min(lengths)}\n'
                  f'Max: {max(lengths)}\n'
                  f'Std Dev: {np.std(lengths):.0f}')
    ax.text(0.97, 0.65, stats_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='#CCCCCC'))

    fig.text(0.99, 0.01, 'V2 Pipeline', ha='right', fontsize=8, color='gray')
    save_fig(fig, '11_issue_summary_length.png')


# ============================================================
# Plot 12: Severity Distribution (Bar)
# ============================================================
def plot_severity_distribution(records):
    sev_counts = Counter()
    for r in records:
        sev = r.get('severity')
        if sev:
            sev_counts[str(sev)] += 1
        else:
            sev_counts['Not Extracted'] += 1

    labels = sorted([k for k in sev_counts if k != 'Not Extracted']) + (['Not Extracted'] if 'Not Extracted' in sev_counts else [])
    counts = [sev_counts[l] for l in labels]
    colors = ['#D32F2F', '#F57C00', '#FBC02D', '#388E3C', '#1976D2', '#999999'][:len(labels)]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(range(len(labels)), counts, color=colors, edgecolor='white', width=0.7)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(counts) * 0.01,
                f'{count:,}\n({100*count/len(records):.1f}%)', ha='center', va='bottom',
                fontsize=9, fontweight='bold')

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=10)
    ax.set_ylabel('Number of Incidents')
    ax.set_title('Severity Distribution', pad=15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.text(0.99, 0.01, f'Total: {len(records):,} | V2 Pipeline', ha='right', fontsize=8, color='gray')
    save_fig(fig, '12_severity_distribution.png')


# ============================================================
# Plot 13: Field Completeness Heatmap
# ============================================================
def plot_field_completeness(records):
    fields = [
        'short_description', 'description', 'priority', 'severity',
        'urgency', 'impact', 'state', 'incident_number',
        'issue_summary', 'key_actions_taken', 'resolution',
        'affected_ci', 'impacted_services', 'error_messages',
        'sla_info', 'breach_info', 'kb_articles',
        'category', 'subcategory', 'assignment_group',
    ]

    filled = []
    for f in fields:
        count = sum(1 for r in records if r.get(f) and r.get(f) != [] and r.get(f) != '')
        filled.append(100 * count / len(records))

    fig, ax = plt.subplots(figsize=(12, 7))
    y_pos = range(len(fields))
    bar_colors = ['#4CAF50' if p >= 75 else '#FF9800' if p >= 25 else '#F44336' for p in filled]
    bars = ax.barh(y_pos, filled, color=bar_colors, edgecolor='white', height=0.7)

    for bar, pct in zip(bars, filled):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f'{pct:.1f}%', va='center', fontsize=9, fontweight='bold')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(fields, fontsize=10)
    ax.set_xlabel('Fill Rate (%)')
    ax.set_title('Field Completeness — Standardized Data', pad=15)
    ax.set_xlim(0, 115)
    ax.axvline(75, color='#4CAF50', linestyle='--', alpha=0.5, label='75% threshold')
    ax.axvline(25, color='#F44336', linestyle='--', alpha=0.5, label='25% threshold')
    ax.legend(fontsize=9, loc='lower right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.text(0.99, 0.01, f'{len(records):,} records | V2 Pipeline', ha='right', fontsize=8, color='gray')
    save_fig(fig, '13_field_completeness.png')


# ============================================================
# Plot 14: State Distribution (Pie)
# ============================================================
def plot_state_distribution(records):
    state_counts = Counter()
    for r in records:
        st = r.get('state')
        if st:
            state_counts[str(st)] += 1
        else:
            state_counts['Not Extracted'] += 1

    labels = sorted([k for k in state_counts if k != 'Not Extracted'],
                    key=lambda x: state_counts[x], reverse=True)
    if 'Not Extracted' in state_counts:
        labels.append('Not Extracted')
    sizes = [state_counts[l] for l in labels]
    colors = COLORS_MAIN[:len(labels)]

    fig, ax = plt.subplots(figsize=(9, 8))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=None, colors=colors, autopct='%1.1f%%',
        startangle=90, pctdistance=0.8,
        wedgeprops=dict(width=0.45, edgecolor='white', linewidth=2)
    )
    for t in autotexts:
        t.set_fontsize(9)
        t.set_fontweight('bold')

    ax.text(0, 0, f'{len(records):,}\nRecords', ha='center', va='center',
            fontsize=14, fontweight='bold', color='#333333')
    ax.set_title('Incident State Distribution', pad=20, fontsize=16)

    legend_labels = [f'{l}: {s:,}' for l, s in zip(labels, sizes)]
    ax.legend(legend_labels, loc='lower center', bbox_to_anchor=(0.5, -0.1),
              ncol=min(3, len(labels)), fontsize=9, frameon=False)

    fig.text(0.99, 0.01, 'V2 Pipeline', ha='right', fontsize=8, color='gray')
    save_fig(fig, '14_state_distribution.png')


# ============================================================
# Plot 15: SLA Breach by Priority
# ============================================================
def plot_sla_breach_by_priority(records):
    priority_order = ['P1-Critical', 'P2-High', 'P3-Moderate', 'P4-Low', 'P5-Planning']
    breach_data = {p: {'breached': 0, 'not_breached': 0, 'unknown': 0} for p in priority_order}

    for r in records:
        pri = r.get('priority_normalized', 'Unknown')
        if pri not in breach_data:
            continue
        breach = r.get('breach_info')
        sla_breach = r.get('sla_breach')
        if sla_breach is True or (isinstance(breach, dict) and breach.get('sla_breached') is True):
            breach_data[pri]['breached'] += 1
        elif breach or sla_breach is False:
            breach_data[pri]['not_breached'] += 1
        else:
            breach_data[pri]['unknown'] += 1

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(priority_order))
    width = 0.25

    breached = [breach_data[p]['breached'] for p in priority_order]
    not_breached = [breach_data[p]['not_breached'] for p in priority_order]
    unknown = [breach_data[p]['unknown'] for p in priority_order]

    ax.bar(x - width, breached, width, label='Breached', color='#D32F2F', edgecolor='white')
    ax.bar(x, not_breached, width, label='Not Breached', color='#4CAF50', edgecolor='white')
    ax.bar(x + width, unknown, width, label='Unknown', color='#BDBDBD', edgecolor='white')

    ax.set_xticks(x)
    ax.set_xticklabels(priority_order, fontsize=10)
    ax.set_ylabel('Number of Incidents')
    ax.set_title('SLA Breach Status by Priority', pad=15)
    ax.legend(fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.text(0.99, 0.01, f'Total: {len(records):,} | V2 Pipeline', ha='right', fontsize=8, color='gray')
    save_fig(fig, '15_sla_breach_by_priority.png')


# ============================================================
# Main
# ============================================================
def run():
    print("=" * 70)
    print("STANDARDIZED DATA VISUALIZATIONS — V2 Pipeline")
    print("=" * 70)

    if not os.path.exists(INPUT_FILE):
        print(f"ERROR: {INPUT_FILE} not found. Run standardize_v2.py first.")
        return

    records = load_data()
    if not records:
        print("No records found!")
        return

    os.makedirs(VIZ_DIR, exist_ok=True)
    print(f"Output: {VIZ_DIR}")
    print(f"Generating 15 visualizations...")
    print("-" * 40)

    plot_category_distribution(records)
    plot_subcategory_distribution(records)
    plot_priority_distribution(records)
    plot_assignment_group_distribution(records)
    plot_short_desc_length(records)
    plot_impact_urgency_heatmap(records)
    plot_version_distribution(records)
    plot_top_customers(records)
    plot_quality_scores(records)
    plot_category_priority_stacked(records)
    plot_issue_summary_length(records)
    plot_severity_distribution(records)
    plot_field_completeness(records)
    plot_state_distribution(records)
    plot_sla_breach_by_priority(records)

    print("-" * 40)
    print(f"Done! 15 plots saved to: {VIZ_DIR}")
    print("=" * 70)


if __name__ == '__main__':
    run()
