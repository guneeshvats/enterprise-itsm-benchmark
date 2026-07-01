"""
Master Validation Pipeline
===========================

Runs complete LLM validation workflow:
1. Select stratified sample
2. Validate with GPT-4, Gemini, Claude Opus
3. Aggregate results
4. Generate report

Author: Guneesh
Date: February 2026
"""

import sys
from pathlib import Path
from sample_selector import IncidentSampleSelector
from llm_validator import LLMIncidentValidator
from results_aggregator import ValidationResultsAggregator
from report_generator import ValidationReportGenerator

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*70)
    print(text.center(70))
    print("="*70 + "\n")

def check_prerequisites():
    """Check if all required files exist"""
    required_files = [
        'synthetic_incidents.json',
        'SERVICENOW_ITSM_REFERENCE.md'
    ]
    
    missing = []
    for file in required_files:
        if not Path(file).exists():
            missing.append(file)
    
    if missing:
        print("❌ Missing required files:")
        for file in missing:
            print(f"  - {file}")
        return False
    
    return True

def run_validation_pipeline(incidents_file: str = 'synthetic_incidents.json'):
    """
    Run complete validation pipeline
    
    Args:
        incidents_file: Path to synthetic incidents JSON
    """
    
    print_header("LLM VALIDATION PIPELINE")
    print("This pipeline will:")
    print("  1. Select 50 stratified incidents")
    print("  2. Validate with GPT-4, Gemini, Claude Opus")
    print("  3. Aggregate results and calculate metrics")
    print("  4. Generate comprehensive markdown report")
    print("\n⚠️  NOTE: This will make ~150 API calls and may take 10-15 minutes")
    print("   (50 incidents × 3 models = 150 calls)")
    
    # Check prerequisites
    if not check_prerequisites():
        print("\n❌ Prerequisites not met. Exiting.")
        sys.exit(1)
    
    # ========== STEP 1: Sample Selection ==========
    print_header("STEP 1: SELECTING SAMPLE")
    
    selector = IncidentSampleSelector(incidents_file)
    sample = selector.select_stratified_sample(n_total=50)
    selector.print_sample_summary(sample)
    selector.save_sample(sample, 'validation_sample.json')
    
    print("✓ Sample selection complete")
    
    # ========== STEP 2: LLM Validation ==========
    print_header("STEP 2: LLM VALIDATION")
    
    print("This step will call 3 LLM APIs. Estimated time: 10-15 minutes")
    
    # Ask for confirmation
    response = input("\nProceed with LLM validation? (yes/no): ").lower()
    if response != 'yes':
        print("Validation cancelled. Sample saved to validation_sample.json")
        print("You can run llm_validator.py manually later.")
        sys.exit(0)
    
    validator = LLMIncidentValidator('SERVICENOW_ITSM_REFERENCE.md')
    validation_results = validator.validate_all_incidents(sample, delay_between_calls=1.0)
    validator.save_results(validation_results, 'llm_validation_results.json')
    
    print("✓ LLM validation complete")
    
    # ========== STEP 3: Results Aggregation ==========
    print_header("STEP 3: AGGREGATING RESULTS")
    
    aggregator = ValidationResultsAggregator('llm_validation_results.json')
    aggregated = aggregator.aggregate_all()
    aggregator.save_aggregated_results()
    aggregator.print_summary_report()
    
    print("✓ Results aggregation complete")
    
    # ========== STEP 4: Report Generation ==========
    print_header("STEP 4: GENERATING REPORT")
    
    generator = ValidationReportGenerator(
        'llm_validation_results.json',
        'aggregated_validation_results.json'
    )
    report_file = generator.generate_report()
    
    print("✓ Report generation complete")
    
    # ========== Final Summary ==========
    print_header("PIPELINE COMPLETE!")
    
    print("📊 Output Files Generated:")
    print("  1. validation_sample.json              - 50 sampled incidents")
    print("  2. llm_validation_results.json         - Raw LLM evaluations")
    print("  3. aggregated_validation_results.json  - Analyzed metrics")
    print("  4. LLM_VALIDATION_REPORT.md            - Comprehensive report")
    
    print("\n📈 Quick Summary:")
    overall_score = aggregated.get('overall_realism_score', 0)
    print(f"  Average Realism Score: {overall_score:.2f}/10")
    
    if overall_score >= 8.0:
        print("  Status: ✅ PASS - Excellent quality!")
    elif overall_score >= 7.0:
        print("  Status: ⚠️  ACCEPTABLE - Minor improvements needed")
    else:
        print("  Status: ❌ NEEDS WORK - Revise and regenerate")
    
    print("\n🎯 Next Steps:")
    print("  1. Read LLM_VALIDATION_REPORT.md")
    print("  2. Review recommendations")
    print("  3. Present findings to mentor")
    print("  4. Decide on next phase based on results")
    
    print("\n" + "="*70)


def main():
    """Main entry point"""
    import sys
    
    if len(sys.argv) > 1:
        incidents_file = sys.argv[1]
    else:
        incidents_file = 'synthetic_incidents.json'
    
    run_validation_pipeline(incidents_file)


if __name__ == "__main__":
    main()
