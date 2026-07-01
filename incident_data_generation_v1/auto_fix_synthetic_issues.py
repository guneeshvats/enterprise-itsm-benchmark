"""
Auto-Fix Synthetic Dataset Issues
- Reads validation results from validate_synthetic_dataset.py and llm_judge_synthetic.py
- Identifies records with actual issues (low scores, failed validations)
- Uses LLM to intelligently fix issues while preserving logical coherence
- Saves all records (fixed + unchanged) to updated_synthetic_dataset/
"""

import os
import json
import time
from typing import Dict, List, Any
from datetime import datetime
from tqdm import tqdm
from aide import AIDE

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SYNTHETIC_DATA_DIR = os.path.join(SCRIPT_DIR, "synthetic_data")
VALIDATION_DIR = os.path.join(SYNTHETIC_DATA_DIR, "validation")

# Input files
SYNTHETIC_FILE = os.path.join(SYNTHETIC_DATA_DIR, "synthetic_incidents.json")
VALIDATION_REPORT = os.path.join(VALIDATION_DIR, "validation_report.json")
JUDGE_REPORT = os.path.join(VALIDATION_DIR, "llm_judge_report.json")
# Note: Verify report not needed - Judge is a superset with more detail

# Output
UPDATED_DIR = os.path.join(SYNTHETIC_DATA_DIR, "updated_synthetic_dataset")
UPDATED_FILE = os.path.join(UPDATED_DIR, "synthetic_incidents_fixed.json")
FIX_LOG = os.path.join(UPDATED_DIR, "fix_log.json")

os.makedirs(UPDATED_DIR, exist_ok=True)


class SyntheticDataFixer:
    """Intelligently fix issues in synthetic incidents."""
    
    def __init__(self, model_name: str = "gpt-5.2"):
        self.model_name = model_name
        self.aide = AIDE()
        
        # Thresholds for what needs fixing (HIGHEST QUALITY SETTINGS)
        # These are set to achieve EXCELLENT final dataset quality
        self.thresholds = {
            # Rule-based validation thresholds
            'min_fill_rate': 85,           # Below 85% → needs completion (was 75%)
            'min_quality_score': 70,       # Below 70/100 → needs quality improvement (was 60)
            
            # LLM judge score thresholds
            'min_judge_score': 7.0,        # Below 7.0/10 → needs improvement (was 6.0)
            'min_dimension_score': 7.0,    # Any dimension below 7 → flag for improvement
            
            # Severity classification
            'major_severity_threshold': 5.0,    # Judge score below 5.0 = major issues
            'major_fill_threshold': 70,         # Fill rate below 70% = major issues
        }
        
        # Documentation: Complete criteria for sending to LLM
        self.fix_criteria_doc = """
        ═══════════════════════════════════════════════════════════════
        AUTO-FIX CRITERIA - COMPLETE THRESHOLD DOCUMENTATION
        ═══════════════════════════════════════════════════════════════
        
        An incident will be sent to LLM for fixing if ANY of these are true:
        
        ┌─ RULE-BASED VALIDATION (from validate_synthetic_dataset.py)
        │
        │  1. FIELD COMPLETENESS:
        │     ├─ Fill rate < 85% (missing/empty > 15% of 43 fields)
        │     ├─ Example: Missing 7+ fields out of 43
        │     └─ Severity: MAJOR if < 70%, MINOR if 70-85%
        │
        │  2. DATA QUALITY SCORE:
        │     ├─ Quality score < 70/100
        │     ├─ Checks: text lengths, array population, timestamps, priority logic
        │     └─ Severity: MINOR
        │
        ├─ LLM JUDGE SCORES (from llm_judge_synthetic.py)
        │
        │  3. OVERALL JUDGE SCORE:
        │     ├─ Normalized weighted score < 7.0/10
        │     ├─ Calculated from 7 dimensions with weights
        │     └─ Severity: MAJOR if < 5.0, MINOR if 5.0-7.0
        │
        │  4. INDIVIDUAL DIMENSIONS (any below threshold):
        │     ├─ Realism < 7.0/10 (weight: 1.5)
        │     ├─ Technical Accuracy < 7.0/10 (weight: 1.3)
        │     ├─ Narrative Coherence < 7.0/10 (weight: 1.2)
        │     ├─ Diversity from Seeds < 7.0/10 (weight: 1.0)
        │     ├─ Field Completeness Quality < 7.0/10 (weight: 1.1)
        │     ├─ Professional Writing < 7.0/10 (weight: 1.0)
        │     └─ Usability for Training < 7.0/10 (weight: 1.4)
        │
        └─ SEVERITY CLASSIFICATION:
           ├─ MAJOR: Requires immediate fixing (judge < 5.0 OR fill < 70%)
           ├─ MINOR: Should be improved (judge 5.0-7.0 OR quality < 70 OR fill 70-85%)
           └─ NONE: Excellent quality, no fixes needed
        
        ═══════════════════════════════════════════════════════════════
        EXAMPLES:
        ═══════════════════════════════════════════════════════════════
        
        Incident A:
        ├─ Fill: 92% ✓ (above 85%)
        ├─ Quality: 85/100 ✓ (above 70)
        ├─ Judge: 8.3/10 ✓ (above 7.0)
        └─ All dimensions: 7.5-9.0 ✓ (all above 7.0)
        → RESULT: NO FIXES (excellent quality)
        
        Incident B:
        ├─ Fill: 82% ✗ (below 85%)
        ├─ Quality: 75/100 ✓ (above 70)
        ├─ Judge: 7.2/10 ✓ (above 7.0)
        └─ All dimensions: 7.0-8.0 ✓
        → RESULT: FIX (fill rate issue - MINOR severity)
        
        Incident C:
        ├─ Fill: 88% ✓
        ├─ Quality: 90/100 ✓
        ├─ Judge: 6.5/10 ✗ (below 7.0)
        └─ Dimensions: Realism=5/10 ✗, Technical=8/10 ✓, others 7-9
        → RESULT: FIX (judge score + realism low - MINOR severity)
        
        Incident D:
        ├─ Fill: 65% ✗ (below 70%)
        ├─ Quality: 45/100 ✗
        ├─ Judge: 4.2/10 ✗ (below 5.0)
        └─ Multiple dimensions < 6
        → RESULT: FIX (multiple major issues - MAJOR severity)
        
        ═══════════════════════════════════════════════════════════════
        """
        
        self.fix_stats = {
            'total_incidents': 0,
            'problematic_incidents': 0,
            'fixed_incidents': 0,
            'failed_fixes': 0,
            'unchanged_incidents': 0,
        }
        
        self.fix_log = []
    
    def load_data(self):
        """Load synthetic data and validation results."""
        print("📂 Loading data and validation results...")
        
        # Load synthetic incidents
        with open(SYNTHETIC_FILE, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        
        # Extract incidents list
        if isinstance(raw_data, list):
            self.incidents = raw_data
        elif isinstance(raw_data, dict):
            if 'incidents' in raw_data:
                self.incidents = raw_data['incidents']
            elif 'records' in raw_data:
                self.incidents = raw_data['records']
            else:
                # Find the list
                for key, value in raw_data.items():
                    if isinstance(value, list) and len(value) > 0 and isinstance(value[0], dict):
                        self.incidents = value
                        break
        
        print(f"✅ Loaded {len(self.incidents)} incidents")
        
        # Load validation results
        self.validation_results = {}
        self.judge_results = {}
        
        if os.path.exists(VALIDATION_REPORT):
            with open(VALIDATION_REPORT, 'r') as f:
                val_data = json.load(f)
                for item in val_data.get('field_completeness', []):
                    self.validation_results[item['incident_id']] = item
                for item in val_data.get('data_quality', []):
                    if item['incident_id'] in self.validation_results:
                        self.validation_results[item['incident_id']].update(item)
        
        if os.path.exists(JUDGE_REPORT):
            with open(JUDGE_REPORT, 'r') as f:
                judge_data = json.load(f)
                for item in judge_data.get('incident_scores', []):
                    self.judge_results[item['incident_id']] = item
        
        print(f"✅ Loaded validation results")
    
    def identify_issues(self, incident: Dict, incident_id: str) -> Dict[str, Any]:
        """Identify specific issues with an incident."""
        issues = {
            'has_issues': False,
            'severity': 'none',  # none, minor, major
            'issues_list': [],
            'scores': {}
        }
        
        # Check rule-based validation
        if incident_id in self.validation_results:
            val = self.validation_results[incident_id]
            
            if val.get('fill_rate', 100) < self.thresholds['min_fill_rate']:
                issues['has_issues'] = True
                # Major if below 70%, minor if 70-85%
                if val.get('fill_rate', 0) < self.thresholds['major_fill_threshold']:
                    issues['severity'] = 'major'
                else:
                    issues['severity'] = 'minor' if issues['severity'] == 'none' else issues['severity']
                
                # Combine both missing (absent) and empty fields
                missing = val.get('missing_fields', [])
                empty = val.get('empty_fields', [])
                all_incomplete = list(set(missing + empty))  # Remove duplicates
                
                issues['issues_list'].append({
                    'type': 'incomplete_fields',
                    'details': f"Fill rate: {val.get('fill_rate', 0):.1f}% (threshold: {self.thresholds['min_fill_rate']}%)",
                    'missing_fields': all_incomplete,
                    'truly_missing': missing,  # Track fields that don't exist at all
                    'empty': empty  # Track fields that exist but are empty
                })
            
            if val.get('quality_score', 100) < self.thresholds['min_quality_score']:
                issues['has_issues'] = True
                if issues['severity'] == 'none':
                    issues['severity'] = 'minor'
                issues['issues_list'].append({
                    'type': 'quality_issues',
                    'details': f"Quality score: {val.get('quality_score', 0)} (threshold: {self.thresholds['min_quality_score']})",
                    'quality_issues': val.get('issues', [])
                })
            
            issues['scores']['fill_rate'] = val.get('fill_rate', 0)
            issues['scores']['quality_score'] = val.get('quality_score', 0)
        
        # Check LLM judge scores
        if incident_id in self.judge_results:
            judge = self.judge_results[incident_id]
            avg_score = judge.get('normalized_weighted_score', 0)
            
            if avg_score < self.thresholds['min_judge_score']:
                issues['has_issues'] = True
                # Major if below 5.0, minor if 5.0-7.0
                if avg_score < self.thresholds['major_severity_threshold']:
                    issues['severity'] = 'major'
                elif issues['severity'] == 'none':
                    issues['severity'] = 'minor'
                
                # Find lowest scoring dimensions
                low_dims = []
                for dim, data in judge.get('dimension_scores', {}).items():
                    if data.get('score', 10) < self.thresholds['min_dimension_score']:
                        low_dims.append({
                            'dimension': dim,
                            'score': data.get('score'),
                            'reasoning': data.get('reasoning', ''),
                            'weaknesses': data.get('weaknesses', '')
                        })
                
                if low_dims:
                    issues['issues_list'].append({
                        'type': 'low_quality_dimensions',
                        'details': f"Average score: {avg_score:.1f}/10 (threshold: {self.thresholds['min_judge_score']})",
                        'low_dimensions': low_dims
                    })
            
            issues['scores']['judge_score'] = avg_score
        
        return issues
    
    def create_fix_prompt(self, incident: Dict, issues: Dict) -> str:
        """Create targeted fix prompt based on specific issues."""
        incident_json = json.dumps(incident, indent=2)
        
        issues_description = "\n".join([
            f"- {issue['type']}: {issue['details']}" 
            for issue in issues['issues_list']
        ])
        
        prompt = f"""You are an expert ITSM data quality specialist. Your job is to make SURGICAL FIXES to specific issues while PRESERVING everything that's already good.

🚨 CRITICAL RULES:
1. DO NOT rewrite the entire incident
2. DO NOT change fields that are working fine
3. DO NOT alter the core problem/scenario
4. ONLY fix the specific issues listed below
5. PRESERVE the logical narrative flow

CURRENT INCIDENT:
{incident_json}

IDENTIFIED ISSUES (FIX ONLY THESE):
{issues_description}

YOUR TASK:
**PRESERVATION (Priority #1):**
- Keep ALL fields that don't have issues
- Keep the incident theme, problem type, affected systems
- Keep good descriptions, work notes, comments unchanged
- Maintain the existing narrative timeline
- Preserve technical details that are accurate

**SURGICAL FIXES (Priority #2):**
- ONLY modify fields that have identified issues
- Fill missing fields with contextually appropriate content
- Improve low-scoring dimensions without changing the story
- Fix contradictions (timestamps, priority) minimally
- Enhance vague details to be more specific

**LOGICAL COHERENCE (Priority #3):**
- Ensure description → investigation → resolution flow stays intact
- Work notes should show progression to resolution
- Comments should relate to the problem
- Activities should match the timeline

WHAT TO FIX (based on issues):
"""
        
        # Add specific fix guidance
        for issue in issues['issues_list']:
            if issue['type'] == 'incomplete_fields':
                prompt += f"\n- Fill missing fields: {', '.join(issue.get('missing_fields', [])[:10])}"
            elif issue['type'] == 'quality_issues':
                for qi in issue.get('quality_issues', []):
                    prompt += f"\n- {qi}"
            elif issue['type'] == 'low_quality_dimensions':
                for dim in issue.get('low_dimensions', []):
                    prompt += f"\n- Improve {dim['dimension']}: {dim.get('weaknesses', '')}"
        
        prompt += """

❌ DO NOT:
- Rewrite the entire incident from scratch
- Change the incident category, priority, or problem type
- Modify fields that aren't in the issues list
- Add unnecessary complexity
- Change placeholder names to different names
- Alter timestamps that are already logical
- Remove existing content unless it's problematic

✅ DO:
- Make minimal targeted changes to fix specific issues
- Fill ONLY empty fields that should have content
- Improve ONLY low-scoring dimensions mentioned
- Keep the same incident narrative and flow
- Use existing content as reference for additions
- Maintain consistency with unchanged fields

🎯 EXAMPLE:
If issue is "missing resolution_notes":
✅ GOOD: Add resolution that matches the problem described
❌ BAD: Rewrite the entire problem description

If issue is "technical accuracy score 4/10 - vague error messages":
✅ GOOD: Make error messages more specific (e.g., "timeout" → "ORA-12154 timeout")
❌ BAD: Change the whole technical scenario

Return the COMPLETE incident as valid JSON. Change ONLY what needs fixing, preserve everything else EXACTLY as is.
"""
        
        return prompt
    
    def fix_incident(self, incident: Dict, incident_id: str, issues: Dict, max_retries: int = 2) -> Dict:
        """Use LLM to intelligently fix the incident with retry logic."""
        print(f"\n  🔧 Fixing: {incident_id} ({issues['severity']} issues)")
        
        # Create fix prompt
        prompt = self.create_fix_prompt(incident, issues)
        
        for attempt in range(max_retries):
            try:
                # Exponential backoff on retries
                if attempt > 0:
                    time.sleep(1.5 * (2 ** attempt))
                
                # Call LLM
                response = self.aide.call_llm(
                    model=self.model_name,
                    payload={
                        "messages": [
                            {"role": "system", "content": "You are an expert ITSM data quality specialist. Fix issues while preserving logical coherence."},
                            {"role": "user", "content": prompt}
                        ],
                        "temperature": 0.5,  # Balanced
                        "max_completion_tokens": 4000
                    }
                )
                
                # Extract content
                content = self._extract_content(response)
                
                if not content or not content.strip():
                    print(f"    ⚠️  Empty response (attempt {attempt + 1})")
                    continue
                
                # Parse JSON
                content = content.strip()
                if content.startswith('```'):
                    content = content.split('```')[1]
                    if content.startswith('json'):
                        content = content[4:]
                    content = content.strip()
                
                fixed_incident = json.loads(content)
                
                # Add fix metadata
                if 'metadata' not in fixed_incident:
                    fixed_incident['metadata'] = {}
                
                fixed_incident['metadata']['auto_fixed'] = True
                fixed_incident['metadata']['fix_date'] = datetime.now().isoformat()
                fixed_incident['metadata']['original_issues'] = issues['issues_list']
                fixed_incident['metadata']['fix_model'] = self.model_name
                
                print(f"    ✅ Fixed successfully")
                
                self.fix_log.append({
                    'incident_id': incident_id,
                    'severity': issues['severity'],
                    'issues': issues['issues_list'],
                    'fix_status': 'success',
                    'timestamp': datetime.now().isoformat()
                })
                
                return fixed_incident
                
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"    ⚠️  Attempt {attempt + 1} failed: {str(e)[:80]}, retrying...")
                    continue
                
                print(f"    ❌ Fix failed after {max_retries} attempts: {str(e)[:100]}")
                
                self.fix_log.append({
                    'incident_id': incident_id,
                    'severity': issues['severity'],
                    'issues': issues['issues_list'],
                    'fix_status': 'failed',
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                })
                
                # Return original if fix fails
                return incident
        
        # Should not reach here, but safety fallback
        return incident
    
    def _extract_content(self, response: Any) -> str:
        """Extract content from AIDE response."""
        if isinstance(response, str):
            return response
        
        if isinstance(response, dict):
            if 'choices' in response:
                choices = response.get('choices', [])
                if isinstance(choices, list) and len(choices) > 0:
                    first_choice = choices[0]
                    if isinstance(first_choice, dict):
                        if 'message' in first_choice:
                            message = first_choice['message']
                            if isinstance(message, dict):
                                return message.get('content', '')
        
        return str(response)
    
    def print_criteria(self):
        """Print complete threshold criteria documentation."""
        print(self.fix_criteria_doc)
    
    def run_fixes(self):
        """Process all incidents and fix problematic ones."""
        print("\n" + "="*80)
        print(" AUTO-FIX SYNTHETIC DATASET ISSUES")
        print("="*80)
        print(f"\nModel: {self.model_name}")
        print(f"\n THRESHOLDS (HIGHEST QUALITY SETTINGS):")
        print(f"   Fill Rate: ≥{self.thresholds['min_fill_rate']}%")
        print(f"   Quality Score: ≥{self.thresholds['min_quality_score']}/100")
        print(f"   Judge Score: ≥{self.thresholds['min_judge_score']}/10")
        print(f"   Dimension Scores: All ≥{self.thresholds['min_dimension_score']}/10")
        print(f"\n See complete criteria: fixer.print_criteria()")
        
        # Load data
        self.load_data()
        
        self.fix_stats['total_incidents'] = len(self.incidents)
        
        print(f"\n Analyzing {len(self.incidents)} incidents...")
        
        # Process each incident
        fixed_incidents = []
        
        for idx, incident in enumerate(tqdm(self.incidents, desc="Processing", unit="incident")):
            # Get incident ID
            incident_id = f'incident_{idx+1}'
            if isinstance(incident, dict):
                if 'metadata' in incident and isinstance(incident.get('metadata'), dict):
                    incident_id = incident['metadata'].get('source_cluster', incident_id)
                elif 'incident_id' in incident:
                    incident_id = incident.get('incident_id', incident_id)
            
            # Identify issues
            issues = self.identify_issues(incident, incident_id)
            
            if issues['has_issues']:
                self.fix_stats['problematic_incidents'] += 1
                
                # Only fix if severity warrants it
                if issues['severity'] in ['minor', 'major']:
                    fixed = self.fix_incident(incident, incident_id, issues)
                    
                    # Deep comparison: check if LLM actually changed anything
                    # json.dumps is used because dict != comparison is shallow
                    incident_was_changed = (json.dumps(fixed, sort_keys=True) != json.dumps(incident, sort_keys=True))
                    
                    if incident_was_changed:
                        self.fix_stats['fixed_incidents'] += 1
                        fixed_incidents.append(fixed)
                    else:
                        self.fix_stats['failed_fixes'] += 1
                        fixed_incidents.append(incident)
                else:
                    fixed_incidents.append(incident)
            else:
                self.fix_stats['unchanged_incidents'] += 1
                fixed_incidents.append(incident)
    
        self.fixed_incidents = fixed_incidents
        
        print(f"\n✅ Processing complete!")
        print(f"   Total: {self.fix_stats['total_incidents']}")
        print(f"   Problematic: {self.fix_stats['problematic_incidents']}")
        print(f"   Fixed: {self.fix_stats['fixed_incidents']}")
        print(f"   Failed: {self.fix_stats['failed_fixes']}")
        print(f"   Unchanged: {self.fix_stats['unchanged_incidents']}")
    
    def save_results(self):
        """Save fixed incidents and logs."""
        print(f"\n💾 Saving results...")
        
        # Save fixed incidents
        output_data = {
            'generation_id': self.model_name,
            'total_records': len(self.fixed_incidents),
            'auto_fixed_count': self.fix_stats['fixed_incidents'],
            'fix_date': datetime.now().isoformat(),
            'statistics': self.fix_stats,
            'incidents': self.fixed_incidents
        }
    
        with open(UPDATED_FILE, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Saved fixed incidents: {UPDATED_FILE}")
        
        # Save fix log
        with open(FIX_LOG, 'w', encoding='utf-8') as f:
            json.dump({
                'statistics': self.fix_stats,
                'fix_log': self.fix_log,
                'timestamp': datetime.now().isoformat()
            }, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Saved fix log: {FIX_LOG}")


def main():
    """Main workflow."""
    print("\n" + "="*80)
    print("AUTO-FIX SYNTHETIC DATASET ISSUES")
    print("="*80)
    
    fixer = SyntheticDataFixer(model_name="gpt-5.2")
    
    # Print criteria documentation
    print("\n COMPLETE THRESHOLD CRITERIA:")
    fixer.print_criteria()
    
    # Run fixes
    fixer.run_fixes()
    
    # Save results
    fixer.save_results()
    
    print("\n" + "="*80)
    print("✅ AUTO-FIX COMPLETE!")
    print("="*80)
    print(f"\n📁 Output folder: {UPDATED_DIR}")
    print(f"   Fixed incidents: synthetic_incidents_fixed.json")
    print(f"   Fix log: fix_log.json")
    print(f"\n📊 Summary:")
    print(f"   {fixer.fix_stats['fixed_incidents']} incidents improved")
    print(f"   {fixer.fix_stats['unchanged_incidents']} incidents unchanged (already good)")
    print(f"   {fixer.fix_stats['failed_fixes']} fixes failed (kept original)")
    print()


if __name__ == "__main__":
    main()
