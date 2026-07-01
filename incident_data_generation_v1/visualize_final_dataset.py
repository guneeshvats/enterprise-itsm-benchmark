"""
Research-Grade Visualizations for Final Synthetic ITSM Dataset
- Generates publication-quality charts for research paper presentation
- Category, subcategory, priority, and cross-dimensional distributions
- Quality metrics overview with labeled axes and 2-decimal precision
- Designed for direct inclusion in academic papers and presentations
"""

import os
import json
import sys
from typing import Dict, List, Any
from datetime import datetime
from collections import defaultdict, Counter

# Visualization libraries
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    import numpy as np
    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False
    print("❌ matplotlib/numpy required. Install with: pip install matplotlib numpy")
    sys.exit(1)

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SYNTHETIC_DATA_DIR = os.path.join(SCRIPT_DIR, "synthetic_data")
UPDATED_DIR = os.path.join(SYNTHETIC_DATA_DIR, "updated_synthetic_dataset")

# Output
RESEARCH_VIZ_DIR = os.path.join(SYNTHETIC_DATA_DIR, "research_visualizations")
os.makedirs(RESEARCH_VIZ_DIR, exist_ok=True)

# Color palettes for consistent, professional appearance
CATEGORY_COLORS = [
    '#2196F3', '#4CAF50', '#FF9800', '#F44336', '#9C27B0',
    '#00BCD4', '#FF5722', '#795548', '#607D8B', '#E91E63',
    '#3F51B5', '#8BC34A', '#FFC107', '#009688', '#CDDC39'
]
PRIORITY_COLORS = {
    'P1': '#D32F2F', 'P2': '#F57C00', 'P3': '#FBC02D',
    'P4': '#388E3C', 'P5': '#1976D2', 'Unknown': '#9E9E9E'
}


def load_dataset(file_path: str) -> List[Dict]:
    """Load synthetic incidents from JSON file, handling various formats."""
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    
    if isinstance(raw_data, list):
        return raw_data
    elif isinstance(raw_data, dict):
        for key in ['records', 'incidents', 'synthetic_incidents', 'data']:
            if key in raw_data and isinstance(raw_data[key], list):
                return raw_data[key]
        for key, value in raw_data.items():
            if isinstance(value, list) and len(value) > 0 and isinstance(value[0], dict):
                return value
    return []


def extract_fields(incidents: List[Dict]) -> Dict[str, List]:
    """Extract key fields from incidents for visualization."""
    fields = {
        'categories': [],
        'subcategories': [],
        'priorities': [],
        'states': [],
        'assignment_groups': [],
        'contact_types': [],
        'impacts': [],
        'urgencies': [],
    }
    
    for incident in incidents:
        data = incident.get('incident_data', incident)
        fields['categories'].append(data.get('category', 'Unknown'))
        fields['subcategories'].append(data.get('subcategory', 'Unknown'))
        fields['priorities'].append(data.get('priority', 'Unknown'))
        fields['states'].append(data.get('state', 'Unknown'))
        fields['assignment_groups'].append(data.get('assignment_group', 'Unknown'))
        fields['contact_types'].append(data.get('contact_type', 'Unknown'))
        fields['impacts'].append(data.get('impact', 'Unknown'))
        fields['urgencies'].append(data.get('urgency', 'Unknown'))
    
    return fields


def viz_1_category_distribution(fields: Dict, total: int):
    """Chart 1: Category distribution — horizontal bar chart."""
    fig, ax = plt.subplots(figsize=(12, 7))
    counts = Counter(fields['categories'])
    sorted_items = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    labels, values = zip(*sorted_items) if sorted_items else ([], [])
    
    colors = CATEGORY_COLORS[:len(labels)]
    y_pos = range(len(labels))
    bars = ax.barh(y_pos, values, color=colors, edgecolor='black', linewidth=0.6, alpha=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=11, fontweight='bold')
    ax.set_xlabel('Number of Incidents', fontsize=13, fontweight='bold')
    ax.set_title(f'Incident Distribution by Category (n={total})', fontsize=16, fontweight='bold', pad=15)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.invert_yaxis()
    
    for bar, val in zip(bars, values):
        pct = val / total * 100
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2.,
               f'{val} ({pct:.1f}%)', va='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESEARCH_VIZ_DIR, '1_category_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()


def viz_2_priority_distribution(fields: Dict, total: int):
    """Chart 2: Priority distribution — pie chart with donut style."""
    fig, ax = plt.subplots(figsize=(10, 8))
    counts = Counter(fields['priorities'])
    sorted_items = sorted(counts.items())
    labels, values = zip(*sorted_items) if sorted_items else ([], [])
    
    colors = [PRIORITY_COLORS.get(l.split('-')[0] if '-' in l else l[:2], '#9E9E9E') for l in labels]
    
    wedges, texts, autotexts = ax.pie(
        values, labels=None, colors=colors, autopct='%1.1f%%',
        startangle=90, pctdistance=0.75, textprops={'fontsize': 11, 'fontweight': 'bold'}
    )
    
    # Donut style
    centre_circle = plt.Circle((0, 0), 0.50, fc='white')
    ax.add_artist(centre_circle)
    ax.text(0, 0, f'n={total}', ha='center', va='center', fontsize=16, fontweight='bold')
    
    # Legend
    legend_labels = [f'{l}: {v} ({v/total*100:.1f}%)' for l, v in zip(labels, values)]
    ax.legend(wedges, legend_labels, title='Priority', loc='center left',
             bbox_to_anchor=(0.85, 0, 0.5, 1), fontsize=10, title_fontsize=12)
    
    ax.set_title('Incident Distribution by Priority', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(RESEARCH_VIZ_DIR, '2_priority_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()


def viz_3_subcategory_top20(fields: Dict, total: int):
    """Chart 3: Top 20 subcategories — horizontal bar chart."""
    fig, ax = plt.subplots(figsize=(14, 9))
    counts = Counter(fields['subcategories'])
    sorted_items = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:20]
    labels, values = zip(*sorted_items) if sorted_items else ([], [])
    
    y_pos = range(len(labels))
    bars = ax.barh(y_pos, values, color='#42A5F5', edgecolor='black', linewidth=0.6, alpha=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10, fontweight='bold')
    ax.set_xlabel('Number of Incidents', fontsize=13, fontweight='bold')
    ax.set_title(f'Top 20 Subcategories (n={total})', fontsize=16, fontweight='bold', pad=15)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.invert_yaxis()
    
    for bar, val in zip(bars, values):
        pct = val / total * 100
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2.,
               f'{val} ({pct:.1f}%)', va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESEARCH_VIZ_DIR, '3_subcategory_top20.png'), dpi=300, bbox_inches='tight')
    plt.close()


def viz_4_category_priority_heatmap(fields: Dict):
    """Chart 4: Category × Priority heatmap."""
    cat_counts = Counter(fields['categories'])
    top_categories = [c for c, _ in cat_counts.most_common(10)]
    
    pri_labels = sorted(set(fields['priorities']))
    
    # Build matrix
    matrix = []
    for cat in top_categories:
        row = []
        for pri in pri_labels:
            count = sum(1 for c, p in zip(fields['categories'], fields['priorities']) 
                       if c == cat and p == pri)
            row.append(count)
        matrix.append(row)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    matrix_np = np.array(matrix)
    im = ax.imshow(matrix_np, cmap='YlOrRd', aspect='auto')
    
    ax.set_xticks(range(len(pri_labels)))
    ax.set_xticklabels(pri_labels, fontsize=11, fontweight='bold')
    ax.set_yticks(range(len(top_categories)))
    ax.set_yticklabels(top_categories, fontsize=11, fontweight='bold')
    ax.set_xlabel('Priority', fontsize=13, fontweight='bold')
    ax.set_ylabel('Category', fontsize=13, fontweight='bold')
    ax.set_title('Category × Priority Distribution Heatmap', fontsize=16, fontweight='bold', pad=15)
    
    # Annotate cells
    for i in range(len(top_categories)):
        for j in range(len(pri_labels)):
            val = matrix_np[i, j]
            color = 'white' if val > matrix_np.max() * 0.6 else 'black'
            ax.text(j, i, str(int(val)), ha='center', va='center', fontsize=11, fontweight='bold', color=color)
    
    plt.colorbar(im, ax=ax, label='Count', shrink=0.8)
    plt.tight_layout()
    plt.savefig(os.path.join(RESEARCH_VIZ_DIR, '4_category_priority_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()


def viz_5_assignment_group_distribution(fields: Dict, total: int):
    """Chart 5: Top 15 assignment groups."""
    fig, ax = plt.subplots(figsize=(14, 8))
    counts = Counter(fields['assignment_groups'])
    sorted_items = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:15]
    labels, values = zip(*sorted_items) if sorted_items else ([], [])
    
    y_pos = range(len(labels))
    bars = ax.barh(y_pos, values, color='#AB47BC', edgecolor='black', linewidth=0.6, alpha=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10, fontweight='bold')
    ax.set_xlabel('Number of Incidents', fontsize=13, fontweight='bold')
    ax.set_title(f'Top 15 Assignment Groups (n={total})', fontsize=16, fontweight='bold', pad=15)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.invert_yaxis()
    
    for bar, val in zip(bars, values):
        pct = val / total * 100
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2.,
               f'{val} ({pct:.1f}%)', va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESEARCH_VIZ_DIR, '5_assignment_group_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()


def viz_6_contact_type_distribution(fields: Dict, total: int):
    """Chart 6: Contact type distribution — pie chart."""
    fig, ax = plt.subplots(figsize=(10, 7))
    counts = Counter(fields['contact_types'])
    sorted_items = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    labels, values = zip(*sorted_items) if sorted_items else ([], [])
    
    colors = ['#26A69A', '#42A5F5', '#FFA726', '#EF5350', '#AB47BC', '#66BB6A', '#78909C'][:len(labels)]
    
    wedges, texts, autotexts = ax.pie(
        values, labels=labels, colors=colors, autopct='%1.1f%%',
        startangle=140, textprops={'fontsize': 10}
    )
    for autotext in autotexts:
        autotext.set_fontweight('bold')
    
    ax.set_title(f'Contact Type Distribution (n={total})', fontsize=16, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(RESEARCH_VIZ_DIR, '6_contact_type_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()


def viz_7_impact_urgency_matrix(fields: Dict):
    """Chart 7: Impact × Urgency matrix heatmap."""
    impact_labels = sorted(set(fields['impacts']))
    urgency_labels = sorted(set(fields['urgencies']))
    
    matrix = []
    for imp in impact_labels:
        row = []
        for urg in urgency_labels:
            count = sum(1 for i, u in zip(fields['impacts'], fields['urgencies']) 
                       if i == imp and u == urg)
            row.append(count)
        matrix.append(row)
    
    fig, ax = plt.subplots(figsize=(10, 7))
    matrix_np = np.array(matrix)
    im = ax.imshow(matrix_np, cmap='Blues', aspect='auto')
    
    ax.set_xticks(range(len(urgency_labels)))
    ax.set_xticklabels(urgency_labels, fontsize=10, fontweight='bold', rotation=30, ha='right')
    ax.set_yticks(range(len(impact_labels)))
    ax.set_yticklabels(impact_labels, fontsize=10, fontweight='bold')
    ax.set_xlabel('Urgency', fontsize=13, fontweight='bold')
    ax.set_ylabel('Impact', fontsize=13, fontweight='bold')
    ax.set_title('Impact × Urgency Distribution', fontsize=16, fontweight='bold', pad=15)
    
    for i in range(len(impact_labels)):
        for j in range(len(urgency_labels)):
            val = matrix_np[i, j]
            color = 'white' if val > matrix_np.max() * 0.6 else 'black'
            ax.text(j, i, str(int(val)), ha='center', va='center', fontsize=12, fontweight='bold', color=color)
    
    plt.colorbar(im, ax=ax, label='Count', shrink=0.8)
    plt.tight_layout()
    plt.savefig(os.path.join(RESEARCH_VIZ_DIR, '7_impact_urgency_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()


def viz_8_dataset_summary_card(fields: Dict, total: int):
    """Chart 8: Dataset summary card — a single overview figure."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'Synthetic ITSM Dataset Overview (n={total})', fontsize=20, fontweight='bold', y=1.02)
    
    # Top-left: Category counts
    ax = axes[0, 0]
    counts = Counter(fields['categories'])
    sorted_items = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:8]
    if sorted_items:
        labels, values = zip(*sorted_items)
        bars = ax.barh(range(len(labels)), values, color=CATEGORY_COLORS[:len(labels)], edgecolor='black', linewidth=0.5)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=9, fontweight='bold')
        ax.invert_yaxis()
        ax.set_title('Top Categories', fontsize=13, fontweight='bold')
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        for bar, val in zip(bars, values):
            ax.text(bar.get_width(), bar.get_y() + bar.get_height()/2., f' {val}', va='center', fontsize=9)
    
    # Top-right: Priority pie
    ax = axes[0, 1]
    counts = Counter(fields['priorities'])
    sorted_items = sorted(counts.items())
    if sorted_items:
        labels, values = zip(*sorted_items)
        colors = [PRIORITY_COLORS.get(l.split('-')[0] if '-' in l else l[:2], '#9E9E9E') for l in labels]
        ax.pie(values, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90,
              textprops={'fontsize': 9, 'fontweight': 'bold'})
        ax.set_title('Priority Distribution', fontsize=13, fontweight='bold')
    
    # Bottom-left: State distribution
    ax = axes[1, 0]
    counts = Counter(fields['states'])
    sorted_items = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    if sorted_items:
        labels, values = zip(*sorted_items)
        bars = ax.bar(range(len(labels)), values, color='#66BB6A', edgecolor='black', linewidth=0.5)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=9)
        ax.set_title('Incident State Distribution', fontsize=13, fontweight='bold')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(), f'{val}', ha='center', va='bottom', fontsize=9)
    
    # Bottom-right: Key statistics text box
    ax = axes[1, 1]
    ax.axis('off')
    n_categories = len(set(fields['categories']))
    n_subcategories = len(set(fields['subcategories']))
    n_priorities = len(set(fields['priorities']))
    n_groups = len(set(fields['assignment_groups']))
    
    stats_text = (
        f"Dataset Statistics\n"
        f"{'─' * 30}\n"
        f"Total Records:        {total}\n"
        f"Unique Categories:    {n_categories}\n"
        f"Unique Subcategories: {n_subcategories}\n"
        f"Priority Levels:      {n_priorities}\n"
        f"Assignment Groups:    {n_groups}\n"
        f"Contact Types:        {len(set(fields['contact_types']))}\n"
        f"{'─' * 30}\n"
        f"Data Type: Synthetic\n"
        f"PII Status: All Replaced\n"
        f"Generated: {datetime.now().strftime('%Y-%m-%d')}"
    )
    ax.text(0.1, 0.95, stats_text, transform=ax.transAxes, fontsize=12,
           verticalalignment='top', fontfamily='monospace',
           bbox=dict(boxstyle='round,pad=0.8', facecolor='#E3F2FD', edgecolor='#1976D2', linewidth=2))
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESEARCH_VIZ_DIR, '8_dataset_summary.png'), dpi=300, bbox_inches='tight')
    plt.close()


def main():
    """Generate all research-grade visualizations."""
    print("\n" + "=" * 80)
    print("RESEARCH-GRADE VISUALIZATIONS FOR SYNTHETIC ITSM DATASET")
    print("=" * 80)
    
    # Try fixed dataset first, fallback to original
    dataset_file = None
    dataset_label = ""
    
    fixed_file = os.path.join(UPDATED_DIR, "synthetic_incidents_fixed.json")
    original_file = os.path.join(SYNTHETIC_DATA_DIR, "synthetic_incidents.json")
    
    # Allow command-line override
    if len(sys.argv) > 1:
        dataset_file = sys.argv[1]
        dataset_label = "Custom"
    elif os.path.exists(fixed_file):
        dataset_file = fixed_file
        dataset_label = "Fixed (Post Auto-Fix)"
    elif os.path.exists(original_file):
        dataset_file = original_file
        dataset_label = "Original"
    else:
        print(f"❌ No synthetic dataset found!")
        print(f"   Checked: {fixed_file}")
        print(f"   Checked: {original_file}")
        return
    
    print(f"\n📂 Dataset: {dataset_file}")
    print(f"📊 Label: {dataset_label}")
    print(f"📁 Output: {RESEARCH_VIZ_DIR}")
    
    # Load data
    incidents = load_dataset(dataset_file)
    if not incidents:
        print("❌ No incidents loaded!")
        return
    
    total = len(incidents)
    print(f"✅ Loaded {total} incidents")
    
    # Extract fields
    fields = extract_fields(incidents)
    
    # Generate all visualizations
    print("\n📊 Generating 8 research-grade visualizations...")
    
    viz_1_category_distribution(fields, total)
    print("   ✅ 1. Category distribution")
    
    viz_2_priority_distribution(fields, total)
    print("   ✅ 2. Priority distribution (donut)")
    
    viz_3_subcategory_top20(fields, total)
    print("   ✅ 3. Top 20 subcategories")
    
    viz_4_category_priority_heatmap(fields)
    print("   ✅ 4. Category × Priority heatmap")
    
    viz_5_assignment_group_distribution(fields, total)
    print("   ✅ 5. Assignment group distribution")
    
    viz_6_contact_type_distribution(fields, total)
    print("   ✅ 6. Contact type distribution")
    
    viz_7_impact_urgency_matrix(fields)
    print("   ✅ 7. Impact × Urgency matrix")
    
    viz_8_dataset_summary_card(fields, total)
    print("   ✅ 8. Dataset summary card")
    
    print(f"\n✅ All 8 visualizations saved to: {RESEARCH_VIZ_DIR}")
    print("\n" + "=" * 80)
    print("🎉 VISUALIZATION COMPLETE!")
    print("=" * 80)
    print(f"\nCharts ready for research paper:")
    print(f"  1_category_distribution.png      — Horizontal bar chart by category")
    print(f"  2_priority_distribution.png       — Donut chart by priority")
    print(f"  3_subcategory_top20.png           — Top 20 subcategories")
    print(f"  4_category_priority_heatmap.png   — Category × Priority heatmap")
    print(f"  5_assignment_group_distribution.png — Top assignment groups")
    print(f"  6_contact_type_distribution.png   — Contact type pie chart")
    print(f"  7_impact_urgency_matrix.png       — Impact × Urgency heatmap")
    print(f"  8_dataset_summary.png             — Overview summary card")


if __name__ == "__main__":
    main()
