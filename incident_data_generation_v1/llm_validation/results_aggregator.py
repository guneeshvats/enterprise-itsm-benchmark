"""
Results Aggregator for LLM Validation
=====================================

Aggregates and analyzes validation results from multiple LLMs.
Calculates metrics, finds common issues, and generates insights.

Author: Guneesh
Date: February 2026
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List
from collections import defaultdict

class ValidationResultsAggregator:
    """
    Aggregates and analyzes LLM validation results
    """
    
    def __init__(self, results_file: str):
        """
        Load validation results
        
        Args:
            results_file: Path to llm_validation_results.json
        """
        print(f"Loading validation results from {results_file}...")
        with open(results_file, 'r') as f:
            self.data = json.load(f)
        
        self.validations = self.data.get('validations', [])
        self.models_used = self.data.get('models_used', [])
        
        print(f"✓ Loaded {len(self.validations)} incident validations")
        print(f"  Models: {', '.join(self.models_used)}")
        
        self.aggregated_results = {}
    
    def aggregate_all(self) -> Dict:
        """Run all aggregation analyses"""
        print("\n" + "="*70)
        print("AGGREGATING VALIDATION RESULTS")
        print("="*70 + "\n")
        
        self.calculate_realism_scores()
        self.calculate_consistency_rates()
        self.calculate_completeness_rates()
        self.calculate_compliance_rates()
        self.analyze_model_agreement()
        self.categorize_issues()
        self.generate_recommendations()
        
        print("\n" + "="*70)
        print("AGGREGATION COMPLETE")
        print("="*70 + "\n")
        
        return self.aggregated_results
    
    def calculate_realism_scores(self):
        """Calculate average realism scores by model"""
        print("Calculating realism scores...")
        
        scores_by_model = defaultdict(list)
        
        for validation in self.validations:
            for model_key, evaluation in validation.get('evaluations', {}).items():
                if 'error' not in evaluation and 'realism_score' in evaluation:
                    scores_by_model[model_key].append(evaluation['realism_score'])
        
        realism_stats = {}
        for model, scores in scores_by_model.items():
            if scores:
                realism_stats[model] = {
                    'mean': round(np.mean(scores), 2),
                    'median': round(np.median(scores), 2),
                    'std': round(np.std(scores), 2),
                    'min': min(scores),
                    'max': max(scores),
                    'count': len(scores)
                }
        
        self.aggregated_results['realism_scores'] = realism_stats
        
        # Print summary
        print("\n  Realism Scores by Model:")
        print(f"  {'Model':<15} {'Mean':>6} {'Median':>8} {'Std':>6} {'Min':>5} {'Max':>5} {'Count':>6}")
        print(f"  {'-'*15} {'-'*6} {'-'*8} {'-'*6} {'-'*5} {'-'*5} {'-'*6}")
        
        for model, stats in realism_stats.items():
            print(f"  {model:<15} {stats['mean']:>6.2f} {stats['median']:>8.1f} "
                  f"{stats['std']:>6.2f} {stats['min']:>5} {stats['max']:>5} {stats['count']:>6}")
        
        # Overall average
        all_scores = [s for scores in scores_by_model.values() for s in scores]
        if all_scores:
            overall_mean = np.mean(all_scores)
            print(f"\n  Overall Average Realism: {overall_mean:.2f}/10")
            self.aggregated_results['overall_realism_score'] = round(overall_mean, 2)
    
    def calculate_consistency_rates(self):
        """Calculate consistency check pass rates"""
        print("\nCalculating consistency rates...")
        
        consistency_checks = [
            'priority_calculation',
            'category_subcategory',
            'category_assignment',
            'priority_resolution_time',
            'description_category'
        ]
        
        rates_by_model = defaultdict(lambda: defaultdict(list))
        
        for validation in self.validations:
            for model_key, evaluation in validation.get('evaluations', {}).items():
                if 'error' in evaluation:
                    continue
                
                checks = evaluation.get('consistency_checks', {})
                for check_name in consistency_checks:
                    check_result = checks.get(check_name, {})
                    if isinstance(check_result, dict) and 'pass' in check_result:
                        rates_by_model[model_key][check_name].append(check_result['pass'])
        
        # Calculate pass rates
        consistency_rates = {}
        for model, checks in rates_by_model.items():
            consistency_rates[model] = {}
            for check_name, results in checks.items():
                if results:
                    pass_rate = sum(results) / len(results) * 100
                    consistency_rates[model][check_name] = round(pass_rate, 1)
        
        self.aggregated_results['consistency_rates'] = consistency_rates
        
        # Print summary
        print("\n  Consistency Pass Rates by Model (%):")
        print(f"  {'Check':<30} ", end="")
        for model in sorted(consistency_rates.keys()):
            print(f"{model:<12}", end="")
        print()
        print(f"  {'-'*30} ", end="")
        for _ in consistency_rates.keys():
            print(f"{'-'*12}", end="")
        print()
        
        for check_name in consistency_checks:
            print(f"  {check_name:<30} ", end="")
            for model in sorted(consistency_rates.keys()):
                rate = consistency_rates[model].get(check_name, 0)
                print(f"{rate:>10.1f}% ", end="")
            print()
    
    def calculate_completeness_rates(self):
        """Calculate completeness pass rates"""
        print("\nCalculating completeness rates...")
        
        completeness_by_model = defaultdict(list)
        
        for validation in self.validations:
            for model_key, evaluation in validation.get('evaluations', {}).items():
                if 'error' not in evaluation and 'completeness_pass' in evaluation:
                    completeness_by_model[model_key].append(evaluation['completeness_pass'])
        
        completeness_rates = {}
        for model, results in completeness_by_model.items():
            if results:
                pass_rate = sum(results) / len(results) * 100
                completeness_rates[model] = round(pass_rate, 1)
        
        self.aggregated_results['completeness_rates'] = completeness_rates
        
        print("\n  Completeness Pass Rates:")
        for model, rate in completeness_rates.items():
            print(f"    {model}: {rate:.1f}%")
    
    def calculate_compliance_rates(self):
        """Calculate ServiceNow compliance rates"""
        print("\nCalculating ServiceNow compliance rates...")
        
        compliance_by_model = defaultdict(list)
        
        for validation in self.validations:
            for model_key, evaluation in validation.get('evaluations', {}).items():
                if 'error' not in evaluation and 'servicenow_compliant' in evaluation:
                    compliance_by_model[model_key].append(evaluation['servicenow_compliant'])
        
        compliance_rates = {}
        for model, results in compliance_by_model.items():
            if results:
                pass_rate = sum(results) / len(results) * 100
                compliance_rates[model] = round(pass_rate, 1)
        
        self.aggregated_results['compliance_rates'] = compliance_rates
        
        print("\n  ServiceNow Compliance Rates:")
        for model, rate in compliance_rates.items():
            print(f"    {model}: {rate:.1f}%")
    
    def analyze_model_agreement(self):
        """Analyze inter-model agreement"""
        print("\nAnalyzing inter-model agreement...")
        
        # For each incident, check if models agree on realism score (±1 point)
        agreements = []
        
        for validation in self.validations:
            evaluations = validation.get('evaluations', {})
            scores = []
            
            for model_key, evaluation in evaluations.items():
                if 'error' not in evaluation and 'realism_score' in evaluation:
                    scores.append(evaluation['realism_score'])
            
            if len(scores) >= 2:
                # Check if all scores are within 1 point of each other
                max_diff = max(scores) - min(scores)
                agreement = max_diff <= 1
                agreements.append(agreement)
        
        if agreements:
            agreement_rate = sum(agreements) / len(agreements) * 100
            self.aggregated_results['model_agreement_rate'] = round(agreement_rate, 1)
            print(f"  Inter-model agreement rate: {agreement_rate:.1f}%")
            print(f"  (Models agree within ±1 point on realism score)")
        else:
            print("  Insufficient data for agreement analysis")
    
    def categorize_issues(self):
        """Categorize and count issues found"""
        print("\nCategorizing issues...")
        
        issue_categories = defaultdict(int)
        all_weaknesses = []
        
        for validation in self.validations:
            for model_key, evaluation in validation.get('evaluations', {}).items():
                if 'error' in evaluation:
                    continue
                
                # Collect weaknesses
                weaknesses = evaluation.get('weaknesses', [])
                all_weaknesses.extend(weaknesses)
                
                # Count consistency failures
                checks = evaluation.get('consistency_checks', {})
                for check_name, result in checks.items():
                    if isinstance(result, dict) and not result.get('pass', True):
                        issue_categories[f"consistency_{check_name}"] += 1
                
                # Count low scores
                if evaluation.get('realism_score', 10) < 7:
                    issue_categories['low_realism_score'] += 1
        
        self.aggregated_results['issue_counts'] = dict(issue_categories)
        self.aggregated_results['all_weaknesses'] = all_weaknesses
        
        # Print top issues
        if issue_categories:
            print("\n  Top Issues Found:")
            sorted_issues = sorted(issue_categories.items(), key=lambda x: -x[1])
            for issue, count in sorted_issues[:10]:
                print(f"    {issue}: {count} occurrences")
        else:
            print("  No major issues found!")
    
    def generate_recommendations(self):
        """Generate actionable recommendations"""
        print("\nGenerating recommendations...")
        
        recommendations = []
        
        # Check average realism score
        overall_score = self.aggregated_results.get('overall_realism_score', 0)
        
        if overall_score >= 8.0:
            recommendations.append("✓ PASS: Data quality is excellent (≥8.0/10)")
            recommendations.append("Action: Proceed to benchmarking phase")
        elif overall_score >= 7.0:
            recommendations.append("⚠ MINOR ISSUES: Data quality is good but improvable (7.0-7.9/10)")
            recommendations.append("Action: Review common weaknesses and make targeted fixes")
        else:
            recommendations.append("✗ FAIL: Data quality needs improvement (<7.0/10)")
            recommendations.append("Action: Major revision of incident generator required")
        
        # Check consistency
        consistency_rates = self.aggregated_results.get('consistency_rates', {})
        if consistency_rates:
            avg_consistency = np.mean([
                np.mean(list(rates.values())) 
                for rates in consistency_rates.values()
            ])
            
            if avg_consistency < 90:
                recommendations.append(f"⚠ Consistency issues detected ({avg_consistency:.1f}% pass rate)")
                recommendations.append("Action: Review priority calculation and category mapping logic")
        
        # Check most common issues
        issue_counts = self.aggregated_results.get('issue_counts', {})
        if issue_counts:
            top_issue = max(issue_counts.items(), key=lambda x: x[1])
            if top_issue[1] > len(self.validations) * 0.1:  # Affects >10% of incidents
                recommendations.append(f"⚠ Common issue: {top_issue[0]} ({top_issue[1]} incidents)")
                recommendations.append(f"Action: Focus on fixing {top_issue[0]}")
        
        self.aggregated_results['recommendations'] = recommendations
        
        print("\n  Recommendations:")
        for rec in recommendations:
            print(f"    {rec}")
    
    def save_aggregated_results(self, output_file: str = 'aggregated_validation_results.json'):
        """Save aggregated results"""
        with open(output_file, 'w') as f:
            json.dump(self.aggregated_results, f, indent=2)
        print(f"\n✓ Saved aggregated results to {output_file}")
    
    def print_summary_report(self):
        """Print human-readable summary"""
        print("\n" + "="*70)
        print("VALIDATION SUMMARY REPORT")
        print("="*70 + "\n")
        
        print(f"Incidents Evaluated: {len(self.validations)}")
        print(f"Models Used: {', '.join(self.models_used)}")
        print(f"Evaluation Date: {self.data.get('evaluation_date', 'Unknown')}")
        
        print("\n" + "-"*70)
        print("OVERALL METRICS")
        print("-"*70)
        
        overall_score = self.aggregated_results.get('overall_realism_score', 0)
        print(f"Average Realism Score: {overall_score:.2f}/10")
        
        agreement_rate = self.aggregated_results.get('model_agreement_rate', 0)
        print(f"Inter-Model Agreement: {agreement_rate:.1f}%")
        
        # Consistency summary
        consistency_rates = self.aggregated_results.get('consistency_rates', {})
        if consistency_rates:
            all_rates = [rate for rates in consistency_rates.values() for rate in rates.values()]
            avg_consistency = np.mean(all_rates) if all_rates else 0
            print(f"Average Consistency Pass Rate: {avg_consistency:.1f}%")
        
        # Completeness summary
        completeness_rates = self.aggregated_results.get('completeness_rates', {})
        if completeness_rates:
            avg_completeness = np.mean(list(completeness_rates.values()))
            print(f"Average Completeness Pass Rate: {avg_completeness:.1f}%")
        
        # Compliance summary
        compliance_rates = self.aggregated_results.get('compliance_rates', {})
        if compliance_rates:
            avg_compliance = np.mean(list(compliance_rates.values()))
            print(f"Average ServiceNow Compliance: {avg_compliance:.1f}%")
        
        print("\n" + "-"*70)
        print("RECOMMENDATIONS")
        print("-"*70)
        
        for rec in self.aggregated_results.get('recommendations', []):
            print(f"  {rec}")
        
        print("\n" + "="*70 + "\n")


def main():
    """Main execution"""
    import sys
    
    # Check for results file
    if len(sys.argv) > 1:
        results_file = sys.argv[1]
    else:
        results_file = 'llm_validation_results.json'
    
    if not Path(results_file).exists():
        print(f"Error: {results_file} not found!")
        print("Run llm_validator.py first to generate validation results")
        sys.exit(1)
    
    # Aggregate results
    aggregator = ValidationResultsAggregator(results_file)
    results = aggregator.aggregate_all()
    
    # Save aggregated results
    aggregator.save_aggregated_results()
    
    # Print summary
    aggregator.print_summary_report()
    
    print("Next: Run report_generator.py to create markdown report")


if __name__ == "__main__":
    main()
