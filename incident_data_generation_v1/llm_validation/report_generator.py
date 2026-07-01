"""
Report Generator for LLM Validation Results
===========================================

Creates comprehensive markdown report from validation results.
Includes metrics, findings, visualizations, and recommendations.

Author: Guneesh
Date: February 2026
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict

class ValidationReportGenerator:
    """
    Generates professional markdown report from validation results
    """
    
    def __init__(self, 
                 raw_results_file: str,
                 aggregated_results_file: str):
        """
        Load validation results
        
        Args:
            raw_results_file: Path to llm_validation_results.json
            aggregated_results_file: Path to aggregated_validation_results.json
        """
        with open(raw_results_file, 'r') as f:
            self.raw_results = json.load(f)
        
        with open(aggregated_results_file, 'r') as f:
            self.aggregated = json.load(f)
        
        print(f"✓ Loaded validation results")
    
    def generate_report(self, output_file: str = 'LLM_VALIDATION_REPORT.md'):
        """Generate comprehensive markdown report"""
        
        print("Generating validation report...")
        
        report = self._build_report_content()
        
        with open(output_file, 'w') as f:
            f.write(report)
        
        print(f"✓ Report saved to {output_file}")
        return output_file
    
    def _build_report_content(self) -> str:
        """Build complete report content"""
        
        report = []
        
        # Header
        report.append("# LLM Validation Report")
        report.append("## Synthetic ITSM Incident Data Quality Assessment")
        report.append("")
        report.append(f"**Date:** {datetime.now().strftime('%B %d, %Y')}")
        report.append(f"**Incidents Evaluated:** {self.raw_results.get('incidents_evaluated', 0)}")
        report.append(f"**Models Used:** {', '.join(self.raw_results.get('models_used', []))}")
        report.append("")
        report.append("---")
        report.append("")
        
        # Executive Summary
        report.append("## Executive Summary")
        report.append("")
        
        overall_score = self.aggregated.get('overall_realism_score', 0)
        
        if overall_score >= 8.0:
            verdict = "✅ **PASS** - Data quality is excellent"
            color = "🟢"
        elif overall_score >= 7.0:
            verdict = "⚠️ **ACCEPTABLE** - Minor improvements needed"
            color = "🟡"
        else:
            verdict = "❌ **NEEDS REVISION** - Significant quality issues"
            color = "🔴"
        
        report.append(f"### Overall Assessment: {verdict}")
        report.append("")
        report.append(f"**Overall Realism Score:** {overall_score:.2f}/10 {color}")
        report.append("")
        
        # Key Metrics Table
        report.append("| Metric | Score | Status |")
        report.append("|--------|-------|--------|")
        report.append(f"| Average Realism | {overall_score:.2f}/10 | {self._get_status(overall_score, 7.0, 8.0)} |")
        
        agreement_rate = self.aggregated.get('model_agreement_rate', 0)
        report.append(f"| Inter-Model Agreement | {agreement_rate:.1f}% | {self._get_status(agreement_rate, 75, 85)} |")
        
        completeness_rates = self.aggregated.get('completeness_rates', {})
        if completeness_rates:
            avg_completeness = sum(completeness_rates.values()) / len(completeness_rates)
            report.append(f"| Completeness | {avg_completeness:.1f}% | {self._get_status(avg_completeness, 95, 98)} |")
        
        compliance_rates = self.aggregated.get('compliance_rates', {})
        if compliance_rates:
            avg_compliance = sum(compliance_rates.values()) / len(compliance_rates)
            report.append(f"| ServiceNow Compliance | {avg_compliance:.1f}% | {self._get_status(avg_compliance, 90, 95)} |")
        
        report.append("")
        report.append("---")
        report.append("")
        
        # Detailed Metrics
        report.append("## Detailed Metrics")
        report.append("")
        
        # Realism scores
        report.append("### Realism Scores by Model")
        report.append("")
        report.append("| Model | Mean | Median | Std Dev | Min | Max | Count |")
        report.append("|-------|------|--------|---------|-----|-----|-------|")
        
        realism_scores = self.aggregated.get('realism_scores', {})
        for model, stats in realism_scores.items():
            report.append(f"| {model} | {stats['mean']:.2f} | {stats['median']:.1f} | "
                        f"{stats['std']:.2f} | {stats['min']} | {stats['max']} | {stats['count']} |")
        
        report.append("")
        
        # Consistency rates
        report.append("### Consistency Check Pass Rates")
        report.append("")
        
        consistency_rates = self.aggregated.get('consistency_rates', {})
        if consistency_rates:
            # Get all check names
            all_checks = set()
            for rates in consistency_rates.values():
                all_checks.update(rates.keys())
            
            # Build table
            header = "| Check | " + " | ".join(consistency_rates.keys()) + " |"
            separator = "|-------|" + "|".join(["-------"] * len(consistency_rates)) + "|"
            
            report.append(header)
            report.append(separator)
            
            for check in sorted(all_checks):
                row = f"| {check} |"
                for model in consistency_rates.keys():
                    rate = consistency_rates[model].get(check, 0)
                    row += f" {rate:.1f}% |"
                report.append(row)
            
            report.append("")
        
        # Issues Found
        report.append("### Issues Categorized")
        report.append("")
        
        issue_counts = self.aggregated.get('issue_counts', {})
        if issue_counts:
            sorted_issues = sorted(issue_counts.items(), key=lambda x: -x[1])
            
            report.append("| Issue Type | Occurrences |")
            report.append("|------------|-------------|")
            
            for issue, count in sorted_issues:
                report.append(f"| {issue} | {count} |")
            
            report.append("")
        else:
            report.append("**No significant issues detected!** ✅")
            report.append("")
        
        report.append("---")
        report.append("")
        
        # Recommendations
        report.append("## Recommendations")
        report.append("")
        
        for rec in self.aggregated.get('recommendations', []):
            report.append(f"- {rec}")
        
        report.append("")
        report.append("---")
        report.append("")
        
        # Sample Evaluations
        report.append("## Sample Evaluations")
        report.append("")
        report.append("### High-Quality Incidents (Score ≥ 8)")
        report.append("")
        
        high_quality = self._find_high_quality_incidents(8)
        if high_quality:
            for inc_id, avg_score in high_quality[:3]:
                report.append(f"- **{inc_id}**: Average score {avg_score:.1f}/10")
        else:
            report.append("*No incidents scored ≥8/10*")
        
        report.append("")
        
        report.append("### Low-Quality Incidents (Score < 6)")
        report.append("")
        
        low_quality = self._find_low_quality_incidents(6)
        if low_quality:
            for inc_id, avg_score, issues in low_quality[:3]:
                report.append(f"- **{inc_id}**: Average score {avg_score:.1f}/10")
                report.append(f"  - Issues: {', '.join(issues[:3])}")
        else:
            report.append("*No incidents scored <6/10* ✅")
        
        report.append("")
        report.append("---")
        report.append("")
        
        # Next Steps
        report.append("## Next Steps")
        report.append("")
        
        if overall_score >= 8.0:
            report.append("1. ✓ **Data validated** - Quality is excellent")
            report.append("2. → **Scale to 1000-5000 incidents** for full benchmark")
            report.append("3. → **Generate KB articles** for context layer")
            report.append("4. → **Build ITSM simulation pipeline**")
            report.append("5. → **Begin LLM triage benchmarking**")
        elif overall_score >= 7.0:
            report.append("1. → **Review and fix common issues**")
            report.append("2. → **Re-validate subset (10-20 incidents)**")
            report.append("3. → **Scale to larger dataset**")
            report.append("4. → **Proceed to benchmarking**")
        else:
            report.append("1. → **Analyze root causes of low scores**")
            report.append("2. → **Redesign incident templates**")
            report.append("3. → **Regenerate dataset**")
            report.append("4. → **Full re-validation**")
        
        report.append("")
        report.append("---")
        report.append("")
        
        # Footer
        report.append(f"**Report Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        report.append("*This validation was performed using GPT-4, Gemini Pro, and Claude Opus to ensure objective, multi-model assessment of synthetic data quality.*")
        
        return "\n".join(report)
    
    def _get_status(self, value: float, warning_threshold: float, good_threshold: float) -> str:
        """Get status emoji based on thresholds"""
        if value >= good_threshold:
            return "✅"
        elif value >= warning_threshold:
            return "⚠️"
        else:
            return "❌"
    
    def _find_high_quality_incidents(self, threshold: float) -> List[tuple]:
        """Find incidents with high average scores"""
        incident_scores = []
        
        for validation in self.raw_results.get('validations', []):
            scores = []
            for evaluation in validation.get('evaluations', {}).values():
                if 'realism_score' in evaluation:
                    scores.append(evaluation['realism_score'])
            
            if scores:
                avg_score = sum(scores) / len(scores)
                if avg_score >= threshold:
                    incident_scores.append((validation['incident_id'], avg_score))
        
        return sorted(incident_scores, key=lambda x: -x[1])
    
    def _find_low_quality_incidents(self, threshold: float) -> List[tuple]:
        """Find incidents with low average scores and their issues"""
        incident_data = []
        
        for validation in self.raw_results.get('validations', []):
            scores = []
            all_weaknesses = []
            
            for evaluation in validation.get('evaluations', {}).values():
                if 'realism_score' in evaluation:
                    scores.append(evaluation['realism_score'])
                if 'weaknesses' in evaluation:
                    all_weaknesses.extend(evaluation['weaknesses'])
            
            if scores:
                avg_score = sum(scores) / len(scores)
                if avg_score < threshold:
                    incident_data.append((
                        validation['incident_id'], 
                        avg_score,
                        list(set(all_weaknesses))  # Unique issues
                    ))
        
        return sorted(incident_data, key=lambda x: x[1])


def main():
    """Main execution"""
    import sys
    
    # Check for files
    raw_file = 'llm_validation_results.json'
    agg_file = 'aggregated_validation_results.json'
    
    if not Path(raw_file).exists():
        print(f"Error: {raw_file} not found!")
        print("Run llm_validator.py and results_aggregator.py first")
        sys.exit(1)
    
    if not Path(agg_file).exists():
        print(f"Error: {agg_file} not found!")
        print("Run results_aggregator.py first")
        sys.exit(1)
    
    # Generate report
    generator = ValidationReportGenerator(raw_file, agg_file)
    report_file = generator.generate_report()
    
    print(f"\n✓ Report generated successfully: {report_file}")
    print("\nYou can now:")
    print("  1. Read the markdown report")
    print("  2. Present findings to your mentor")
    print("  3. Decide on next steps based on recommendations")


if __name__ == "__main__":
    main()
