"""
Validate Fixed Dataset: Before/After Comparison
- Runs validation on the auto-fixed synthetic dataset
- Compares metrics with the original synthetic dataset validation
- Generates before/after visualizations showing improvement
- Produces a detailed comparison report
"""

import os
import json
import re
import sys
from typing import Dict, List, Any, Optional
from datetime import datetime
from collections import defaultdict, Counter

# Visualization libraries
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False
    print("⚠️  matplotlib not available. Install with: pip install matplotlib")

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SYNTHETIC_DATA_DIR = os.path.join(SCRIPT_DIR, "synthetic_data")
VALIDATION_DIR = os.path.join(SYNTHETIC_DATA_DIR, "validation")
UPDATED_DIR = os.path.join(SYNTHETIC_DATA_DIR, "updated_synthetic_dataset")

# Input files
ORIGINAL_SYNTHETIC = os.path.join(SYNTHETIC_DATA_DIR, "synthetic_incidents.json")
FIXED_SYNTHETIC = os.path.join(UPDATED_DIR, "synthetic_incidents_fixed.json")
ORIGINAL_VALIDATION = os.path.join(VALIDATION_DIR, "validation_report.json")
ORIGINAL_JUDGE = os.path.join(VALIDATION_DIR, "llm_judge_report.json")

# Output
COMPARISON_DIR = os.path.join(VALIDATION_DIR, "before_after_comparison")
os.makedirs(COMPARISON_DIR, exist_ok=True)


class FixedDatasetValidator:
    """Validate fixed dataset and compare with original."""
    
    def __init__(self):
        self.original_stats = {}
        self.fixed_stats = {}
        
        # PII patterns (same as validate_synthetic_dataset.py)
        self.pii_patterns = {
            'public_ip': r'\b(?!10\.|172\.(1[6-9]|2[0-9]|3[01])\.|192\.168\.|127\.|0\.)((25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b',
            'real_email': r'\b[A-Za-z0-9._%+-]+@(?!company\.com|domain\.com|example\.com|test\.com|demo\.com|placeholder\.com|techcorp\.com|enterprise\.com|acme\.com)[A-Za-z0-9.-]+\.(com|org|net|edu|gov)\b',
            'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
            'real_phone': r'\b(?!\+?1?[-.]?\(?555)\+?1?[-.]?\(?[2-9]\d{2}\)?[-.]?[2-9]\d{2}[-.]?\d{4}\b',
        }
        
        self.required_fields = [
            'short_description', 'detailed_description', 'category', 'subcategory',
            'priority', 'urgency', 'impact', 'severity', 'state', 'closure_code',
            'assignment_group', 'assigned_to', 'resolved_by', 'affected_user',
            'opened_by', 'contact_type', 'location', 'department', 'affected_ci',
            'affected_ci_id', 'business_service', 'resolution_notes', 'root_cause',
            'workaround', 'reasoning', 'evidence', 'error_messages', 'work_notes',
            'comments', 'activities', 'steps_to_reproduce', 'related_incidents',
            'related_kb_articles', 'related_changes', 'related_problems',
            'sla_breach', 'sla_due', 'reassignment_count', 'escalated',
            'escalation_count', 'opened_at', 'resolved_at', 'closed_at'
        ]
    
    def load_incidents(self, file_path: str) -> List[Dict]:
        """Load incidents from a JSON file, handling various formats."""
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
            # Fallback: find any list of dicts
            for key, value in raw_data.items():
                if isinstance(value, list) and len(value) > 0 and isinstance(value[0], dict):
                    return value
        
        return []
    
    def detect_pii(self, text: str) -> Dict[str, List[str]]:
        """Detect potential PII in text."""
        if not text or not isinstance(text, str):
            return {}
        found_pii = {}
        for pii_type, pattern in self.pii_patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                found_pii[pii_type] = matches
        return found_pii
    
    def validate_incidents(self, incidents: List[Dict], label: str) -> Dict:
        """Run full validation on a set of incidents."""
        print(f"\n📊 Validating {label}: {len(incidents)} incidents...")
        
        pii_clean = 0
        complete = 0
        high_quality = 0
        fill_rates = []
        quality_scores = []
        categories = []
        priorities = []
        
        for idx, incident in enumerate(incidents, 1):
            # Get incident data
            data = incident.get('incident_data', incident)
            
            categories.append(data.get('category', 'Unknown'))
            priorities.append(data.get('priority', 'Unknown'))
            
            # PII check
            pii_found = False
            for field in ['short_description', 'detailed_description', 'resolution_notes', 'root_cause']:
                value = data.get(field)
                if value and isinstance(value, str):
                    if self.detect_pii(value):
                        pii_found = True
                        break
            if not pii_found:
                pii_clean += 1
            
            # Field completeness
            filled = sum(1 for f in self.required_fields 
                        if f in data and data[f] is not None and data[f] != '' and data[f] != [])
            fill_rate = (filled / len(self.required_fields)) * 100
            fill_rates.append(fill_rate)
            if fill_rate >= 85:
                complete += 1
            
            # Quality score
            issues = 0
            short_desc = data.get('short_description', '')
            if isinstance(short_desc, str) and len(short_desc) < 5:
                issues += 1
            detailed_desc = data.get('detailed_description', '')
            if isinstance(detailed_desc, str) and len(detailed_desc) < 20:
                issues += 1
            array_count = sum(1 for af in ['work_notes', 'comments', 'activities'] 
                            if isinstance(data.get(af, []), list) and len(data.get(af, [])) > 0)
            if array_count == 0:
                issues += 1
            
            quality = max(0, 100 - (issues * 10))
            quality_scores.append(quality)
            if quality >= 70:
                high_quality += 1
        
        total = len(incidents)
        stats = {
            'total': total,
            'pii_clean': pii_clean,
            'pii_clean_rate': (pii_clean / total * 100) if total > 0 else 0,
            'complete': complete,
            'completeness_rate': (complete / total * 100) if total > 0 else 0,
            'high_quality': high_quality,
            'high_quality_rate': (high_quality / total * 100) if total > 0 else 0,
            'avg_fill_rate': sum(fill_rates) / total if total > 0 else 0,
            'avg_quality_score': sum(quality_scores) / total if total > 0 else 0,
            'min_fill_rate': min(fill_rates) if fill_rates else 0,
            'max_fill_rate': max(fill_rates) if fill_rates else 0,
            'fill_rates': fill_rates,
            'quality_scores': quality_scores,
            'categories': categories,
            'priorities': priorities,
        }
        
        print(f"   PII Clean: {pii_clean}/{total} ({stats['pii_clean_rate']:.2f}%)")
        print(f"   Complete (≥85%): {complete}/{total} ({stats['completeness_rate']:.2f}%)")
        print(f"   High Quality (≥70): {high_quality}/{total} ({stats['high_quality_rate']:.2f}%)")
        print(f"   Avg Fill Rate: {stats['avg_fill_rate']:.2f}%")
        print(f"   Avg Quality Score: {stats['avg_quality_score']:.2f}")
        
        return stats
    
    def generate_comparison_visualizations(self):
        """Generate before/after comparison visualizations."""
        if not VISUALIZATION_AVAILABLE:
            print("⚠️  Skipping visualizations (matplotlib not available)")
            return
        
        print("\n📊 Generating before/after comparison visualizations...")
        
        orig = self.original_stats
        fixed = self.fixed_stats
        
        # 1. Overall Metrics Comparison (grouped bar chart)
        fig, ax = plt.subplots(figsize=(12, 7))
        metrics = ['PII Clean\nRate (%)', 'Completeness\nRate (%)', 'High Quality\nRate (%)', 
                   'Avg Fill\nRate (%)', 'Avg Quality\nScore']
        orig_values = [orig['pii_clean_rate'], orig['completeness_rate'], orig['high_quality_rate'],
                      orig['avg_fill_rate'], orig['avg_quality_score']]
        fixed_values = [fixed['pii_clean_rate'], fixed['completeness_rate'], fixed['high_quality_rate'],
                       fixed['avg_fill_rate'], fixed['avg_quality_score']]
        
        x = range(len(metrics))
        width = 0.35
        bars1 = ax.bar([i - width/2 for i in x], orig_values, width, label='Before (Original)', 
                       color='#e74c3c', alpha=0.85, edgecolor='black')
        bars2 = ax.bar([i + width/2 for i in x], fixed_values, width, label='After (Fixed)', 
                       color='#2ecc71', alpha=0.85, edgecolor='black')
        
        ax.set_ylabel('Score / Rate', fontsize=13, fontweight='bold')
        ax.set_title('Before vs After Auto-Fix: Quality Metrics Comparison', fontsize=16, fontweight='bold', pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=11)
        ax.legend(fontsize=12)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(), f'{bar.get_height():.2f}',
                   ha='center', va='bottom', fontsize=9, fontweight='bold', color='#c0392b')
        for bar in bars2:
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(), f'{bar.get_height():.2f}',
                   ha='center', va='bottom', fontsize=9, fontweight='bold', color='#27ae60')
        
        plt.tight_layout()
        plt.savefig(os.path.join(COMPARISON_DIR, '1_metrics_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Fill Rate Distribution Comparison
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        for ax, rates, title, color in [
            (axes[0], orig['fill_rates'], 'Before (Original)', '#e74c3c'),
            (axes[1], fixed['fill_rates'], 'After (Fixed)', '#2ecc71')
        ]:
            avg = sum(rates) / len(rates) if rates else 0
            ax.hist(rates, bins=15, color=color, edgecolor='black', alpha=0.8)
            ax.axvline(avg, color='black', linestyle='--', linewidth=2, label=f'Avg: {avg:.2f}%')
            ax.axvline(85, color='orange', linestyle=':', linewidth=1.5, label='Threshold: 85%')
            ax.set_xlabel('Fill Rate (%)', fontsize=12, fontweight='bold')
            ax.set_ylabel('Count', fontsize=12, fontweight='bold')
            ax.set_title(title, fontsize=14, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        plt.suptitle('Fill Rate Distribution: Before vs After', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(COMPARISON_DIR, '2_fill_rate_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Quality Score Distribution Comparison
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        for ax, scores, title, color in [
            (axes[0], orig['quality_scores'], 'Before (Original)', '#e74c3c'),
            (axes[1], fixed['quality_scores'], 'After (Fixed)', '#2ecc71')
        ]:
            avg = sum(scores) / len(scores) if scores else 0
            ax.hist(scores, bins=15, color=color, edgecolor='black', alpha=0.8)
            ax.axvline(avg, color='black', linestyle='--', linewidth=2, label=f'Avg: {avg:.2f}')
            ax.axvline(70, color='orange', linestyle=':', linewidth=1.5, label='Threshold: 70')
            ax.set_xlabel('Quality Score', fontsize=12, fontweight='bold')
            ax.set_ylabel('Count', fontsize=12, fontweight='bold')
            ax.set_title(title, fontsize=14, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        plt.suptitle('Quality Score Distribution: Before vs After', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(COMPARISON_DIR, '3_quality_score_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Improvement Delta Chart
        fig, ax = plt.subplots(figsize=(10, 6))
        delta_labels = ['PII Clean Rate', 'Completeness Rate', 'High Quality Rate', 'Avg Fill Rate', 'Avg Quality Score']
        deltas = [
            fixed['pii_clean_rate'] - orig['pii_clean_rate'],
            fixed['completeness_rate'] - orig['completeness_rate'],
            fixed['high_quality_rate'] - orig['high_quality_rate'],
            fixed['avg_fill_rate'] - orig['avg_fill_rate'],
            fixed['avg_quality_score'] - orig['avg_quality_score'],
        ]
        colors = ['#2ecc71' if d >= 0 else '#e74c3c' for d in deltas]
        bars = ax.barh(range(len(delta_labels)), deltas, color=colors, edgecolor='black', alpha=0.85)
        ax.set_yticks(range(len(delta_labels)))
        ax.set_yticklabels(delta_labels, fontsize=12, fontweight='bold')
        ax.set_xlabel('Change (After - Before)', fontsize=13, fontweight='bold')
        ax.set_title('Improvement Delta: Auto-Fix Impact', fontsize=16, fontweight='bold', pad=15)
        ax.axvline(0, color='black', linewidth=1)
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        for bar, delta in zip(bars, deltas):
            ax.text(bar.get_width(), bar.get_y() + bar.get_height()/2., f' {delta:+.2f}',
                   va='center', fontsize=11, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(COMPARISON_DIR, '4_improvement_delta.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Saved 4 comparison visualizations to: {COMPARISON_DIR}")
    
    def save_comparison_report(self):
        """Save detailed comparison report."""
        orig = self.original_stats
        fixed = self.fixed_stats
        
        report = {
            'comparison_date': datetime.now().isoformat(),
            'original_dataset': {
                'total_incidents': orig['total'],
                'pii_clean_rate': round(orig['pii_clean_rate'], 2),
                'completeness_rate': round(orig['completeness_rate'], 2),
                'high_quality_rate': round(orig['high_quality_rate'], 2),
                'avg_fill_rate': round(orig['avg_fill_rate'], 2),
                'avg_quality_score': round(orig['avg_quality_score'], 2),
            },
            'fixed_dataset': {
                'total_incidents': fixed['total'],
                'pii_clean_rate': round(fixed['pii_clean_rate'], 2),
                'completeness_rate': round(fixed['completeness_rate'], 2),
                'high_quality_rate': round(fixed['high_quality_rate'], 2),
                'avg_fill_rate': round(fixed['avg_fill_rate'], 2),
                'avg_quality_score': round(fixed['avg_quality_score'], 2),
            },
            'improvement': {
                'pii_clean_rate_delta': round(fixed['pii_clean_rate'] - orig['pii_clean_rate'], 2),
                'completeness_rate_delta': round(fixed['completeness_rate'] - orig['completeness_rate'], 2),
                'high_quality_rate_delta': round(fixed['high_quality_rate'] - orig['high_quality_rate'], 2),
                'avg_fill_rate_delta': round(fixed['avg_fill_rate'] - orig['avg_fill_rate'], 2),
                'avg_quality_score_delta': round(fixed['avg_quality_score'] - orig['avg_quality_score'], 2),
            }
        }
        
        # JSON report
        report_file = os.path.join(COMPARISON_DIR, 'comparison_report.json')
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        # Text summary
        summary_file = os.path.join(COMPARISON_DIR, 'comparison_summary.txt')
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("BEFORE/AFTER AUTO-FIX COMPARISON REPORT\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Date: {datetime.now().isoformat()}\n\n")
            
            f.write(f"{'Metric':<30} {'Before':>12} {'After':>12} {'Delta':>12}\n")
            f.write("-" * 66 + "\n")
            
            for metric, before_key in [
                ('PII Clean Rate (%)', 'pii_clean_rate'),
                ('Completeness Rate (%)', 'completeness_rate'),
                ('High Quality Rate (%)', 'high_quality_rate'),
                ('Avg Fill Rate (%)', 'avg_fill_rate'),
                ('Avg Quality Score', 'avg_quality_score'),
            ]:
                before = orig[before_key]
                after = fixed[before_key]
                delta = after - before
                sign = '+' if delta >= 0 else ''
                f.write(f"{metric:<30} {before:>11.2f} {after:>11.2f} {sign}{delta:>10.2f}\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("VERDICT\n")
            f.write("=" * 80 + "\n\n")
            
            total_improvement = sum([
                fixed['pii_clean_rate'] - orig['pii_clean_rate'],
                fixed['completeness_rate'] - orig['completeness_rate'],
                fixed['high_quality_rate'] - orig['high_quality_rate'],
            ])
            
            if total_improvement > 0:
                f.write("✅ Auto-fix IMPROVED the dataset quality.\n")
            elif total_improvement == 0:
                f.write("➡️  Auto-fix had NO measurable impact (dataset was already good).\n")
            else:
                f.write("⚠️  Auto-fix may have DEGRADED some metrics. Review carefully.\n")
        
        print(f"✅ Saved comparison report: {report_file}")
        print(f"✅ Saved comparison summary: {summary_file}")
    
    def run(self):
        """Run full before/after comparison."""
        print("\n" + "=" * 80)
        print("BEFORE/AFTER AUTO-FIX COMPARISON")
        print("=" * 80)
        
        # Load datasets
        original_incidents = self.load_incidents(ORIGINAL_SYNTHETIC)
        fixed_incidents = self.load_incidents(FIXED_SYNTHETIC)
        
        if not original_incidents:
            print(f"❌ Could not load original dataset from {ORIGINAL_SYNTHETIC}")
            return
        if not fixed_incidents:
            print(f"❌ Could not load fixed dataset from {FIXED_SYNTHETIC}")
            return
        
        # Validate both
        self.original_stats = self.validate_incidents(original_incidents, "ORIGINAL")
        self.fixed_stats = self.validate_incidents(fixed_incidents, "FIXED")
        
        # Generate comparison visualizations
        self.generate_comparison_visualizations()
        
        # Save reports
        self.save_comparison_report()
        
        print("\n" + "=" * 80)
        print("✅ COMPARISON COMPLETE!")
        print("=" * 80)
        print(f"\n📁 Output: {COMPARISON_DIR}")
        print(f"   1_metrics_comparison.png")
        print(f"   2_fill_rate_comparison.png")
        print(f"   3_quality_score_comparison.png")
        print(f"   4_improvement_delta.png")
        print(f"   comparison_report.json")
        print(f"   comparison_summary.txt")


def main():
    """Main workflow."""
    validator = FixedDatasetValidator()
    validator.run()


if __name__ == "__main__":
    main()
