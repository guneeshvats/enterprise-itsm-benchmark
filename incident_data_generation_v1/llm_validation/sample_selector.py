"""
Sample Selector for LLM Validation
===================================

Selects stratified sample of incidents for validation testing.
Ensures all priority levels are represented proportionally.

Author: Guneesh
Date: February 2026
"""

import json
import random
from pathlib import Path
from typing import List, Dict

class IncidentSampleSelector:
    """
    Selects stratified sample of incidents for LLM validation
    """
    
    def __init__(self, incidents_file: str):
        """
        Load incidents data
        
        Args:
            incidents_file: Path to JSON file with all incidents
        """
        print(f"Loading incidents from {incidents_file}...")
        with open(incidents_file, 'r') as f:
            self.incidents = json.load(f)
        print(f"✓ Loaded {len(self.incidents)} incidents")
    
    def select_stratified_sample(self, 
                                n_total: int = 50,
                                stratify_by: str = 'priority',
                                seed: int = 42) -> List[Dict]:
        """
        Select stratified sample ensuring representation across priority levels
        
        Args:
            n_total: Total number of incidents to sample
            stratify_by: Field to stratify by (default: 'priority')
            seed: Random seed for reproducibility
            
        Returns:
            List of sampled incident dictionaries
        """
        random.seed(seed)
        
        print(f"\nSelecting {n_total} incidents stratified by {stratify_by}...")
        
        # Group incidents by stratification field
        groups = {}
        for inc in self.incidents:
            key = inc.get(stratify_by, 'Unknown')
            if key not in groups:
                groups[key] = []
            groups[key].append(inc)
        
        print(f"Found {len(groups)} {stratify_by} groups:")
        for key, items in sorted(groups.items()):
            print(f"  {key}: {len(items)} incidents")
        
        # For priority stratification, ensure we get 10 of each P1-P5
        if stratify_by == 'priority':
            sample = []
            per_priority = n_total // 5  # 50 / 5 = 10 per priority
            
            for priority in ['P1', 'P2', 'P3', 'P4', 'P5']:
                if priority in groups:
                    available = groups[priority]
                    n_sample = min(per_priority, len(available))
                    sampled = random.sample(available, n_sample)
                    sample.extend(sampled)
                    print(f"  Selected {n_sample} {priority} incidents")
                else:
                    print(f"  ⚠ No {priority} incidents available")
        else:
            # Proportional sampling for other fields
            sample = []
            for key, items in groups.items():
                proportion = len(items) / len(self.incidents)
                n_sample = max(1, int(n_total * proportion))
                n_sample = min(n_sample, len(items))
                sampled = random.sample(items, n_sample)
                sample.extend(sampled)
                print(f"  Selected {n_sample} from {key}")
        
        print(f"\n✓ Selected {len(sample)} incidents total")
        return sample
    
    def save_sample(self, sample: List[Dict], output_file: str):
        """
        Save sampled incidents to JSON file
        
        Args:
            sample: List of sampled incidents
            output_file: Path to output file
        """
        with open(output_file, 'w') as f:
            json.dump(sample, f, indent=2)
        print(f"✓ Saved {len(sample)} sampled incidents to {output_file}")
    
    def print_sample_summary(self, sample: List[Dict]):
        """Print summary statistics of sample"""
        print("\n" + "="*60)
        print("SAMPLE SUMMARY")
        print("="*60)
        
        # Priority distribution
        priority_counts = {}
        for inc in sample:
            p = inc.get('priority', 'Unknown')
            priority_counts[p] = priority_counts.get(p, 0) + 1
        
        print("\nPriority Distribution in Sample:")
        for p in ['P1', 'P2', 'P3', 'P4', 'P5']:
            count = priority_counts.get(p, 0)
            pct = (count / len(sample) * 100) if sample else 0
            print(f"  {p}: {count:2d} ({pct:5.1f}%)")
        
        # Category distribution
        category_counts = {}
        for inc in sample:
            c = inc.get('category', 'Unknown')
            category_counts[c] = category_counts.get(c, 0) + 1
        
        print("\nCategory Distribution in Sample:")
        for cat, count in sorted(category_counts.items(), key=lambda x: -x[1]):
            pct = (count / len(sample) * 100)
            print(f"  {cat:20s}: {count:2d} ({pct:5.1f}%)")
        
        print("="*60 + "\n")


def main():
    """Main execution"""
    import sys
    
    # Get input file
    if len(sys.argv) > 1:
        incidents_file = sys.argv[1]
    else:
        incidents_file = 'synthetic_incidents.json'
    
    if not Path(incidents_file).exists():
        print(f"Error: {incidents_file} not found!")
        sys.exit(1)
    
    # Select sample
    selector = IncidentSampleSelector(incidents_file)
    sample = selector.select_stratified_sample(n_total=50)
    
    # Print summary
    selector.print_sample_summary(sample)
    
    # Save sample
    selector.save_sample(sample, 'validation_sample.json')
    
    print("Next: Run llm_validator.py with validation_sample.json")


if __name__ == "__main__":
    main()
