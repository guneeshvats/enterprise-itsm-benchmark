"""
Phase 2: Cluster Standardized Incidents & Stratified Sampling
- Reads standardized incidents from master file
- Clusters by: Category + Subcategory + Priority
- Handles nested incident_data structure
- Samples 3-5 seed incidents from each cluster (stratified sampling)
- Saves individual cluster files for Phase 3
- Creates distribution analysis and CSV for visualization
- Handles edge cases (empty clusters, small clusters)
"""

import os
import json
import csv
from typing import Dict, List, Tuple, Any
from datetime import datetime
from collections import defaultdict
import random

# Visualization libraries (optional - script works without them)
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False
    print("⚠️  matplotlib not available. Visualizations will be skipped.")
    print("   Install with: pip install matplotlib")

# Paths configuration
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)

# Look for standardized_data folder
if os.path.exists(os.path.join(BASE_DIR, "standardized_data")):
    STANDARDIZED_DIR = os.path.join(BASE_DIR, "standardized_data")
else:
    STANDARDIZED_DIR = os.path.join(SCRIPT_DIR, "standardized_data")

MASTER_FILE = os.path.join(STANDARDIZED_DIR, "all_standardized_incidents.json")
CLUSTERS_DIR = os.path.join(STANDARDIZED_DIR, "clusters")
SEED_INCIDENTS_DIR = os.path.join(CLUSTERS_DIR, "seed_incidents")

# Output files
CLUSTER_ANALYSIS_FILE = os.path.join(CLUSTERS_DIR, "cluster_analysis.json")
CLUSTER_DISTRIBUTION_CSV = os.path.join(CLUSTERS_DIR, "cluster_distribution.csv")
CLUSTER_SUMMARY_FILE = os.path.join(CLUSTERS_DIR, "cluster_summary.json")
VISUALIZATIONS_DIR = os.path.join(CLUSTERS_DIR, "visualizations")

# Create output directories
os.makedirs(CLUSTERS_DIR, exist_ok=True)
os.makedirs(SEED_INCIDENTS_DIR, exist_ok=True)
if VISUALIZATION_AVAILABLE:
    os.makedirs(VISUALIZATIONS_DIR, exist_ok=True)


class IncidentClusterer:
    """Cluster incidents by Category + Subcategory + Priority with smart sampling."""
    
    def __init__(self, min_seeds: int = 3, max_seeds: int = 5):
        """
        Initialize the clusterer.
        
        Args:
            min_seeds: Minimum number of seed incidents per cluster (default: 3)
            max_seeds: Maximum number of seed incidents per cluster (default: 5)
        """
        self.min_seeds = min_seeds
        self.max_seeds = max_seeds
        self.clusters = defaultdict(list)
        self.cluster_stats = {}
    
    def load_standardized_incidents(self) -> List[Dict]:
        """Load all standardized incidents from master file."""
        if not os.path.exists(MASTER_FILE):
            print(f"❌ Master file not found: {MASTER_FILE}")
            print("   Please run standardization first!")
            return []
        
        try:
            with open(MASTER_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
                records = data.get('records', [])
                print(f"✅ Loaded {len(records)} total records from master file")
                return records
        except Exception as e:
            print(f"❌ Error loading master file: {str(e)}")
            return []
    
    def filter_successful_records(self, records: List[Dict]) -> List[Dict]:
        """Filter to only successfully standardized records."""
        successful = []
        failed_count = 0
        
        for record in records:
            # Check nested structure first
            if 'incident_data' in record and isinstance(record['incident_data'], dict):
                status = record['incident_data'].get('standardization_status', 'unknown')
            else:
                status = record.get('standardization_status', 'unknown')
            
            if status in ['success', 'already_complete']:
                successful.append(record)
            else:
                failed_count += 1
        
        print(f"✅ Filtered to {len(successful)} successful records")
        if failed_count > 0:
            print(f"⚠️  Skipped {failed_count} failed records")
        
        return successful
    
    def extract_cluster_key(self, record: Dict) -> Tuple[str, str, str]:
        """
        Extract clustering attributes from record.
        Handles nested incident_data structure.
        
        Returns:
            Tuple of (category, subcategory, priority)
        """
        # Check if we have nested incident_data structure
        if 'incident_data' in record and isinstance(record['incident_data'], dict):
            incident_data = record['incident_data']
            category = incident_data.get('category', 'Unknown')
            subcategory = incident_data.get('subcategory', 'Unknown')
            priority = incident_data.get('priority', 'Unknown')
        else:
            # Flat structure
            category = record.get('category', 'Unknown')
            subcategory = record.get('subcategory', 'Unknown')
            priority = record.get('priority', 'Unknown')
        
        # Normalize priority to just P1-P5 format
        if priority and isinstance(priority, str):
            priority = priority.strip()
            # Extract P1, P2, etc. from formats like "P1-Critical (1)" or "P2-High (2)"
            if priority.startswith('P') and len(priority) > 1 and priority[1].isdigit():
                priority = priority[:2]  # Get just "P1", "P2", etc.
            # Handle raw numeric priorities like "1", "2", "3"
            elif priority.isdigit() and 1 <= int(priority) <= 5:
                priority = f"P{priority}"
            # Handle "1 - Critical", "2 - High" format
            elif len(priority) >= 1 and priority[0].isdigit():
                priority = f"P{priority[0]}"
            # Handle text-only priorities
            elif priority.lower() in ['critical', 'high', 'medium', 'moderate', 'low', 'planning']:
                priority_map = {'critical': 'P1', 'high': 'P2', 'medium': 'P3', 'moderate': 'P3', 'low': 'P4', 'planning': 'P5'}
                priority = priority_map.get(priority.lower(), priority)
        
        # Clean up strings
        category = str(category).strip() if category else 'Unknown'
        subcategory = str(subcategory).strip() if subcategory else 'Unknown'
        priority = str(priority).strip() if priority else 'Unknown'
        
        return (category, subcategory, priority)
    
    def cluster_incidents(self, incidents: List[Dict]) -> Dict[Tuple[str, str, str], List[Dict]]:
        """
        Cluster incidents by (category, subcategory, priority).
        
        Returns:
            Dictionary mapping cluster_key -> list of incidents
        """
        print(f"\n📊 Clustering {len(incidents)} incidents...")
        
        clusters = defaultdict(list)
        
        for incident in incidents:
            cluster_key = self.extract_cluster_key(incident)
            clusters[cluster_key].append(incident)
        
        print(f"✅ Created {len(clusters)} distinct clusters")
        
        self.clusters = clusters
        return clusters
    
    def analyze_clusters(self) -> Dict:
        """Analyze cluster distribution and statistics."""
        print(f"\n🔍 Analyzing cluster distribution...")
        
        total_incidents = sum(len(incidents) for incidents in self.clusters.values())
        
        analysis = {
            'total_clusters': len(self.clusters),
            'total_incidents': total_incidents,
            'clusters': []
        }
        
        # Sort clusters by size (descending)
        sorted_clusters = sorted(
            self.clusters.items(),
            key=lambda x: len(x[1]),
            reverse=True
        )
        
        # Track cluster size categories
        empty_clusters = 0
        tiny_clusters = 0  # 1-2 records
        small_clusters = 0  # 3-4 records
        good_clusters = 0   # 5+ records
        
        for cluster_key, incidents in sorted_clusters:
            category, subcategory, priority = cluster_key
            cluster_size = len(incidents)
            
            # Determine sample size based on cluster size
            if cluster_size >= self.max_seeds:
                sample_size = self.max_seeds
                quality = "excellent"
            elif cluster_size >= self.min_seeds:
                sample_size = cluster_size
                quality = "good"
            elif cluster_size >= 1:
                sample_size = cluster_size
                quality = "insufficient"
            else:
                sample_size = 0
                quality = "empty"
            
            # Categorize cluster
            if cluster_size == 0:
                empty_clusters += 1
            elif cluster_size <= 2:
                tiny_clusters += 1
            elif cluster_size <= 4:
                small_clusters += 1
            else:
                good_clusters += 1
            
            cluster_info = {
                'cluster_id': f"{category}_{subcategory}_{priority}",
                'category': category,
                'subcategory': subcategory,
                'priority': priority,
                'incident_count': cluster_size,
                'percentage': (cluster_size / total_incidents * 100) if total_incidents > 0 else 0,
                'sample_size': sample_size,
                'quality': quality,
                'will_generate_synthetic': quality in ['excellent', 'good']
            }
            
            analysis['clusters'].append(cluster_info)
        
        # Add summary statistics
        cluster_sizes = [len(incidents) for incidents in self.clusters.values()]
        analysis['statistics'] = {
            'empty_clusters': empty_clusters,
            'tiny_clusters_1_2': tiny_clusters,
            'small_clusters_3_4': small_clusters,
            'good_clusters_5_plus': good_clusters,
            'min_cluster_size': min(cluster_sizes) if cluster_sizes else 0,
            'max_cluster_size': max(cluster_sizes) if cluster_sizes else 0,
            'avg_cluster_size': sum(cluster_sizes) / len(cluster_sizes) if cluster_sizes else 0,
            'median_cluster_size': sorted(cluster_sizes)[len(cluster_sizes)//2] if cluster_sizes else 0,
            'clusters_ready_for_synthesis': good_clusters + small_clusters
        }
        
        self.cluster_stats = analysis
        return analysis
    
    def select_seed_incidents(self) -> Dict[str, List[Dict]]:
        """
        Select seed incidents from each cluster using stratified sampling.
        
        Sampling strategy:
        - If cluster has ≥5 records: Sample exactly 5 (random)
        - If cluster has 3-4 records: Take all of them
        - If cluster has 1-2 records: Take all + mark as insufficient
        - If cluster has 0 records: Skip
        
        Returns:
            Dictionary mapping cluster_id -> list of seed incidents
        """
        print(f"\n🌱 Selecting seed incidents with stratified sampling...")
        
        seed_incidents = {}
        
        for cluster_key, incidents in self.clusters.items():
            category, subcategory, priority = cluster_key
            cluster_id = f"{category}_{subcategory}_{priority}"
            cluster_size = len(incidents)
            
            if cluster_size == 0:
                # Skip empty clusters
                continue
            elif cluster_size >= self.max_seeds:
                # Good cluster: sample exactly max_seeds
                seeds = random.sample(incidents, self.max_seeds)
                quality = "✅"
            elif cluster_size >= self.min_seeds:
                # Small but acceptable: take all
                seeds = incidents.copy()
                quality = "⚠️"
            else:
                # Insufficient: take all but mark for review
                seeds = incidents.copy()
                quality = "❌"
            
            seed_incidents[cluster_id] = seeds
            
            print(f"  {quality} {cluster_id}: {len(seeds)} seeds from {cluster_size} incidents")
        
        total_seeds = sum(len(seeds) for seeds in seed_incidents.values())
        print(f"\n✅ Selected {total_seeds} total seed incidents across {len(seed_incidents)} clusters")
        
        return seed_incidents
    
    def save_individual_cluster_files(self, seed_incidents: Dict[str, List[Dict]]) -> None:
        """Save each cluster's seed incidents to individual JSON files."""
        print(f"\n💾 Saving individual cluster files...")
        
        for cluster_id, seeds in seed_incidents.items():
            # Sanitize filename - replace problematic characters
            safe_filename = cluster_id.replace('/', '_').replace('\\', '_').replace(':', '_').replace('*', '_').replace('?', '_').replace('"', '_').replace('<', '_').replace('>', '_').replace('|', '_')
            output_file = os.path.join(SEED_INCIDENTS_DIR, f"{safe_filename}.json")
            
            cluster_data = {
                'cluster_id': cluster_id,
                'seed_count': len(seeds),
                'creation_date': datetime.now().isoformat(),
                'seed_incidents': seeds
            }
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(cluster_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Saved {len(seed_incidents)} cluster files to: {SEED_INCIDENTS_DIR}")
    
    def save_cluster_analysis(self, analysis: Dict) -> None:
        """Save detailed cluster analysis to JSON file."""
        with open(CLUSTER_ANALYSIS_FILE, 'w', encoding='utf-8') as f:
            json.dump({
                'analysis_date': datetime.now().isoformat(),
                'configuration': {
                    'min_seeds_per_cluster': self.min_seeds,
                    'max_seeds_per_cluster': self.max_seeds
                },
                **analysis
            }, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ Saved cluster analysis to: {CLUSTER_ANALYSIS_FILE}")
    
    def save_distribution_csv(self, analysis: Dict) -> None:
        """Save cluster distribution as CSV for easy visualization."""
        with open(CLUSTER_DISTRIBUTION_CSV, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'cluster_id', 'category', 'subcategory', 'priority',
                'incident_count', 'percentage', 'sample_size', 'quality',
                'will_generate_synthetic'
            ])
            writer.writeheader()
            writer.writerows(analysis['clusters'])
        
        print(f"✅ Saved distribution CSV to: {CLUSTER_DISTRIBUTION_CSV}")
    
    def save_cluster_summary(self, seed_incidents: Dict[str, List[Dict]]) -> None:
        """Save a summary file optimized for Phase 3."""
        summary = {
            'creation_date': datetime.now().isoformat(),
            'total_clusters': len(seed_incidents),
            'total_seed_incidents': sum(len(seeds) for seeds in seed_incidents.values()),
            'purpose': 'Seed incidents for synthetic data generation (Phase 3)',
            'statistics': self.cluster_stats.get('statistics', {}),
            'cluster_files_location': SEED_INCIDENTS_DIR,
            'clusters_ready_for_synthesis': []
        }
        
        # Add cluster list for easy iteration in Phase 3
        # Parse category/subcategory/priority from cluster keys stored in self.clusters
        # Build a reverse lookup from cluster_id string to the original tuple key
        cluster_key_lookup = {}
        for cluster_key in self.clusters.keys():
            cat, subcat, pri = cluster_key
            cid = f"{cat}_{subcat}_{pri}"
            cluster_key_lookup[cid] = (cat, subcat, pri)
        
        for cluster_id, seeds in seed_incidents.items():
            # Use reverse lookup instead of splitting on '_' (which breaks for names with underscores)
            if cluster_id in cluster_key_lookup:
                category, subcategory, priority = cluster_key_lookup[cluster_id]
            else:
                # Fallback: try to split but use rsplit to handle underscores in category/subcategory
                parts = cluster_id.rsplit('_', 1)  # Split off priority from the end
                if len(parts) == 2:
                    cat_subcat, priority = parts
                    # Split category from subcategory (first underscore)
                    cat_parts = cat_subcat.split('_', 1)
                    category = cat_parts[0] if len(cat_parts) >= 1 else 'Unknown'
                    subcategory = cat_parts[1] if len(cat_parts) >= 2 else 'Unknown'
                else:
                    category, subcategory, priority = 'Unknown', 'Unknown', 'Unknown'
            
            # Determine if ready for synthesis
            ready = len(seeds) >= self.min_seeds
            
            # Sanitize filename to match actual saved files
            safe_filename = cluster_id.replace('/', '_').replace('\\', '_').replace(':', '_').replace('*', '_').replace('?', '_').replace('"', '_').replace('<', '_').replace('>', '_').replace('|', '_')
            
            cluster_entry = {
                'cluster_id': cluster_id,
                'category': category,
                'subcategory': subcategory,
                'priority': priority,
                'seed_count': len(seeds),
                'file_path': os.path.join(SEED_INCIDENTS_DIR, f"{safe_filename}.json"),
                'ready_for_synthesis': ready
            }
            
            summary['clusters_ready_for_synthesis'].append(cluster_entry)
        
        with open(CLUSTER_SUMMARY_FILE, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Saved cluster summary to: {CLUSTER_SUMMARY_FILE}")
    
    def create_visualizations(self, analysis: Dict) -> None:
        """
        Create professional visualizations for cluster distribution.
        Generates 4 charts: top clusters bar, quality pie, size histogram, category distribution.
        """
        if not VISUALIZATION_AVAILABLE:
            print(f"\n⚠️  Skipping visualizations (matplotlib not installed)")
            print(f"   Install with: pip install matplotlib")
            return
        
        print(f"\n📊 Creating visualizations...")
        
        try:
            # Chart 1: Top clusters bar chart
            top_clusters = analysis['clusters'][:20]
            fig, ax = plt.subplots(figsize=(16, 10))
            labels = [f"{c['category'][:12]}\\n{c['subcategory'][:12]}\\n{c['priority']}" for c in top_clusters]
            counts = [c['incident_count'] for c in top_clusters]
            colors = ['#2ecc71' if c['quality'] in ['excellent', 'good'] else '#f39c12' if c['quality'] == 'insufficient' else '#e74c3c' for c in top_clusters]
            bars = ax.bar(range(len(labels)), counts, color=colors, alpha=0.85, edgecolor='black', linewidth=1.5)
            ax.set_xlabel('Cluster (Category / Subcategory / Priority)', fontsize=14, fontweight='bold')
            ax.set_ylabel('Number of Incidents', fontsize=14, fontweight='bold')
            ax.set_title('Top 20 Incident Clusters by Size', fontsize=18, fontweight='bold', pad=20)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height, f'{int(height)}', ha='center', va='bottom', fontsize=10, fontweight='bold')
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(facecolor='#2ecc71', label='✅ Good (5+ records)'), Patch(facecolor='#f39c12', label='⚠️ Insufficient (1-4)')], loc='upper right', fontsize=11)
            plt.tight_layout()
            plt.savefig(os.path.join(VISUALIZATIONS_DIR, '1_top_clusters_bar_chart.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            # Chart 2: Quality pie chart
            stats = analysis['statistics']
            fig, ax = plt.subplots(figsize=(10, 8))
            labels = [f"Good Clusters\\n(5+ records)\\n{stats['good_clusters_5_plus']}", f"Small Clusters\\n(3-4 records)\\n{stats['small_clusters_3_4']}", f"Tiny Clusters\\n(1-2 records)\\n{stats['tiny_clusters_1_2']}"]
            sizes = [stats['good_clusters_5_plus'], stats['small_clusters_3_4'], stats['tiny_clusters_1_2']]
            colors = ['#2ecc71', '#f39c12', '#e74c3c']
            explode = (0.08, 0.05, 0.05)
            wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90, explode=explode, shadow=True, textprops={'fontsize': 12, 'fontweight': 'bold'})
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontsize(13)
                autotext.set_fontweight('bold')
            ax.set_title('Cluster Quality Distribution', fontsize=18, fontweight='bold', pad=20)
            plt.tight_layout()
            plt.savefig(os.path.join(VISUALIZATIONS_DIR, '2_quality_pie_chart.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            # Chart 3: Histogram
            cluster_sizes = [c['incident_count'] for c in analysis['clusters']]
            fig, ax = plt.subplots(figsize=(12, 7))
            n, bins, patches = ax.hist(cluster_sizes, bins=min(20, len(set(cluster_sizes))), color='#3498db', alpha=0.75, edgecolor='black', linewidth=1.2)
            for i, patch in enumerate(patches):
                if bins[i] >= 5:
                    patch.set_facecolor('#2ecc71')
                elif bins[i] >= 3:
                    patch.set_facecolor('#f39c12')
                else:
                    patch.set_facecolor('#e74c3c')
            ax.set_xlabel('Cluster Size (Number of Incidents)', fontsize=13, fontweight='bold')
            ax.set_ylabel('Number of Clusters', fontsize=13, fontweight='bold')
            ax.set_title('Distribution of Cluster Sizes', fontsize=18, fontweight='bold', pad=20)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            stats_text = f"Total Clusters: {analysis['total_clusters']}\\nAvg Size: {stats['avg_cluster_size']:.1f}\\nMedian: {stats['median_cluster_size']}"
            ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, fontsize=12, verticalalignment='top', horizontalalignment='right', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9, edgecolor='black'))
            plt.tight_layout()
            plt.savefig(os.path.join(VISUALIZATIONS_DIR, '3_size_histogram.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            # Chart 4: Category distribution
            category_counts = defaultdict(int)
            for cluster in analysis['clusters']:
                category_counts[cluster['category']] += cluster['incident_count']
            sorted_cats = sorted(category_counts.items(), key=lambda x: x[1], reverse=True)
            categories, counts = zip(*sorted_cats) if sorted_cats else ([], [])
            fig, ax = plt.subplots(figsize=(12, 8))
            bars = ax.barh(range(len(categories)), counts, color='#9b59b6', alpha=0.85, edgecolor='black', linewidth=1.5)
            ax.set_yticks(range(len(categories)))
            ax.set_yticklabels(categories, fontsize=12, fontweight='bold')
            ax.set_xlabel('Number of Incidents', fontsize=13, fontweight='bold')
            ax.set_ylabel('Category', fontsize=13, fontweight='bold')
            ax.set_title('Incident Distribution by Category', fontsize=18, fontweight='bold', pad=20)
            ax.grid(axis='x', alpha=0.3, linestyle='--')
            for i, (bar, count) in enumerate(zip(bars, counts)):
                ax.text(count, i, f' {count}', va='center', fontsize=11, fontweight='bold')
            plt.tight_layout()
            plt.savefig(os.path.join(VISUALIZATIONS_DIR, '4_category_distribution.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"✅ Created 4 visualizations in: {VISUALIZATIONS_DIR}")
            print(f"   1. Top 20 clusters bar chart")
            print(f"   2. Quality distribution pie chart")
            print(f"   3. Cluster size histogram")
            print(f"   4. Category distribution")
            
        except Exception as e:
            print(f"⚠️  Error creating visualizations: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def print_detailed_summary(self, analysis: Dict) -> None:
        """Print a detailed, formatted summary of cluster analysis."""
        print("\n" + "="*80)
        print("CLUSTER ANALYSIS SUMMARY")
        print("="*80)
        
        stats = analysis['statistics']
        print(f"\n📊 Overall Statistics:")
        print(f"   Total Clusters: {analysis['total_clusters']}")
        print(f"   Total Incidents: {analysis['total_incidents']}")
        print(f"   Average per Cluster: {stats['avg_cluster_size']:.1f}")
        print(f"   Median Cluster Size: {stats['median_cluster_size']}")
        print(f"   Largest Cluster: {stats['max_cluster_size']} incidents")
        print(f"   Smallest Cluster: {stats['min_cluster_size']} incidents")
        
        print(f"\n📈 Cluster Quality Distribution:")
        print(f"   ✅ Good clusters (5+ records): {stats['good_clusters_5_plus']}")
        print(f"   ⚠️  Small clusters (3-4 records): {stats['small_clusters_3_4']}")
        print(f"   ❌ Tiny clusters (1-2 records): {stats['tiny_clusters_1_2']}")
        if stats['empty_clusters'] > 0:
            print(f"   ⛔ Empty clusters: {stats['empty_clusters']}")
        
        print(f"\n🎯 Synthesis Readiness:")
        print(f"   Clusters ready for synthetic generation: {stats['clusters_ready_for_synthesis']}")
        print(f"   Expected synthetic records: ~{stats['clusters_ready_for_synthesis']} (1 per cluster)")
        
        print(f"\n🔝 Top 15 Largest Clusters:")
        print(f"{'Rank':<6} {'Category':<20} {'Subcategory':<20} {'Priority':<10} {'Count':<8} {'%':<8} {'Seeds':<7} {'Quality':<12}")
        print("-" * 100)
        
        for i, cluster in enumerate(analysis['clusters'][:15], 1):
            quality_icon = "✅" if cluster['quality'] in ['excellent', 'good'] else "⚠️" if cluster['quality'] == 'insufficient' else "❌"
            print(f"{i:<6} {cluster['category']:<20} {cluster['subcategory']:<20} "
                  f"{cluster['priority']:<10} {cluster['incident_count']:<8} "
                  f"{cluster['percentage']:<7.1f} {cluster['sample_size']:<7} "
                  f"{quality_icon} {cluster['quality']:<10}")
        
        print("\n" + "="*80)


def main():
    """Main clustering and sampling process."""
    print("\n" + "="*80)
    print("PHASE 2: INCIDENT CLUSTERING & STRATIFIED SAMPLING")
    print("="*80)
    
    # Configuration
    MIN_SEEDS = 1  # Lowered from 3 to include P1 and other rare clusters
    MAX_SEEDS = 5
    RANDOM_SEED = 42  # For reproducibility
    
    print(f"\n🔧 Configuration:")
    print(f"   Input: {MASTER_FILE}")
    print(f"   Output: {CLUSTERS_DIR}")
    print(f"   Sampling: {MIN_SEEDS}-{MAX_SEEDS} seeds per cluster")
    print(f"   Random seed: {RANDOM_SEED} (reproducible)")
    
    # Set random seed for reproducibility
    random.seed(RANDOM_SEED)
    
    # Initialize clusterer
    clusterer = IncidentClusterer(min_seeds=MIN_SEEDS, max_seeds=MAX_SEEDS)
    
    # Load standardized incidents
    print(f"\n{'='*80}")
    print("STEP 1: Loading Data")
    print(f"{'='*80}")
    all_records = clusterer.load_standardized_incidents()
    if not all_records:
        print("\n❌ No incidents to cluster!")
        return
    
    # Filter to successful records only
    incidents = clusterer.filter_successful_records(all_records)
    if not incidents:
        print("\n❌ No successful incidents to cluster!")
        return
    
    # Cluster incidents
    print(f"\n{'='*80}")
    print("STEP 2: Clustering")
    print(f"{'='*80}")
    clusters = clusterer.cluster_incidents(incidents)
    
    # Analyze clusters
    print(f"\n{'='*80}")
    print("STEP 3: Analysis")
    print(f"{'='*80}")
    analysis = clusterer.analyze_clusters()
    
    # Select seed incidents
    print(f"\n{'='*80}")
    print("STEP 4: Stratified Sampling")
    print(f"{'='*80}")
    seed_incidents = clusterer.select_seed_incidents()
    
    # Save all outputs
    print(f"\n{'='*80}")
    print("STEP 5: Saving Results")
    print(f"{'='*80}")
    clusterer.save_cluster_analysis(analysis)
    clusterer.save_distribution_csv(analysis)
    clusterer.save_individual_cluster_files(seed_incidents)
    clusterer.save_cluster_summary(seed_incidents)
    
    # Create visualizations
    print(f"\n{'='*80}")
    print("STEP 6: Creating Visualizations")
    print(f"{'='*80}")
    clusterer.create_visualizations(analysis)
    
    # Print detailed summary
    clusterer.print_detailed_summary(analysis)
    
    # Final message
    print("\n" + "="*80)
    print("🎉 CLUSTERING COMPLETE!")
    print("="*80)
    print(f"\n📁 Output files:")
    print(f"   Analysis: {CLUSTER_ANALYSIS_FILE}")
    print(f"   CSV Distribution: {CLUSTER_DISTRIBUTION_CSV}")
    print(f"   Cluster Summary: {CLUSTER_SUMMARY_FILE}")
    print(f"   Individual Clusters: {SEED_INCIDENTS_DIR}/*.json")
    if VISUALIZATION_AVAILABLE:
        print(f"   Visualizations: {VISUALIZATIONS_DIR}/*.png")
    print(f"\n✅ Ready for Phase 3: Synthetic Data Generation")
    print(f"   Run: python generate_synthetic.py")


if __name__ == "__main__":
    main()
