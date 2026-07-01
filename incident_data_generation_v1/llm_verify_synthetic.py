"""
LLM-as-a-Verifier: Binary Pass/Fail Validation
- Uses LLM to verify critical aspects of synthetic incidents
- Binary responses (YES/NO or PASS/FAIL)
- Focuses on: PII contextual detection, technical accuracy, logical consistency, realism
- Provides confidence scores and detailed failure reasons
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

# Input
SYNTHETIC_DATA_DIR = os.path.join(SCRIPT_DIR, "synthetic_data")
SYNTHETIC_FILE = os.path.join(SYNTHETIC_DATA_DIR, "synthetic_incidents.json")

# Output
VALIDATION_DIR = os.path.join(SYNTHETIC_DATA_DIR, "validation")
LLM_VERIFY_REPORT = os.path.join(VALIDATION_DIR, "llm_verification_report.json")
LLM_VERIFY_SUMMARY = os.path.join(VALIDATION_DIR, "llm_verification_summary.txt")

os.makedirs(VALIDATION_DIR, exist_ok=True)


class LLMVerifier:
    """LLM-based verification for synthetic incidents."""
    
    def __init__(self, model_name: str = "gpt-5.2", rate_limit_delay: float = 1.0):
        """Initialize verifier."""
        self.model_name = model_name
        self.rate_limit_delay = rate_limit_delay
        self.aide = AIDE()
        
        # Verification criteria with prompts
        self.verification_criteria = {
            "pii_completely_removed": {
                "weight": 10,  # Critical
                "prompt": """Analyze this SYNTHETIC ITSM incident for REAL personally identifiable information (PII):

INCIDENT DATA:
{incident_json}

IMPORTANT CONTEXT:
- This is SYNTHETIC data with DUMMY/PLACEHOLDER values
- Generic placeholder names (Michael Wilson, Sarah Brown, John Smith, Jane Doe) are ACCEPTABLE
- Generic emails (user@company.com, admin@domain.com) are ACCEPTABLE
- Generic locations (Building A, Floor 3, Remote Office) are ACCEPTABLE
- Generic department names (IT Department, Finance Department) are ACCEPTABLE
- Private IP ranges (10.x, 172.16-31.x, 192.168.x) are ACCEPTABLE
- Generic asset IDs (SRV-01, LAPTOP-123, APP-PRD-01) are ACCEPTABLE

ONLY FLAG AS FAIL IF YOU FIND:
1. REAL specific person names that could identify someone (e.g., "Barack Obama", "Elon Musk")
2. REAL company names (e.g., "Microsoft Corporation", "Amazon AWS")
3. REAL specific locations with street addresses or city names (e.g., "123 Main St, Dallas TX")
4. PUBLIC IP addresses or real domain names (e.g., "203.45.67.89", "salesforce.com")
5. REAL employee IDs or badge numbers that follow known patterns (e.g., "EMP-MSFT-12345")
6. REAL phone numbers with area codes and patterns
7. Contextual references to REAL people/places (e.g., "Called the Seattle office", "John from Microsoft")

ANSWER FORMAT:
Status: PASS or FAIL
Confidence: (0-100%)
Reasoning: (Brief explanation)
Violations: (List any REAL PII found, or "None" if clean)

Be REALISTIC - dummy/placeholder values are EXPECTED and should PASS.""",
                "passing_status": "PASS"
            },
            
            "technically_accurate": {
                "weight": 8,
                "prompt": """Evaluate the technical accuracy of this SYNTHETIC ITSM incident:

INCIDENT DATA:
{incident_json}

CHECK:
1. Error messages are realistic (accept generic or typical patterns)
2. Resolution steps are technically sound (don't require enterprise-specific details)
3. Root cause analysis makes technical sense (general IT knowledge)
4. Affected systems/configurations are plausible for enterprise IT
5. Troubleshooting steps follow reasonable progression
6. Technical terminology is used appropriately
7. Timestamps and sequences are realistic

ACCEPTABLE:
- Generic error codes (Error 500, 404, timeout)
- Standard IT procedures (restart service, clear cache, check logs)
- Common technology stacks (Windows Server, Linux, Oracle, SAP)
- Typical enterprise patterns

ONLY FAIL IF:
- Technical content is completely nonsensical
- Major logical impossibilities (e.g., "restarted the database to fix network cable")
- Serious terminology misuse

ANSWER FORMAT:
Status: PASS or FAIL
Confidence: (0-100%)
Reasoning: (Brief explanation)
Issues: (List major technical errors, or "None" if acceptable)

Be REASONABLE - minor generic patterns are acceptable for synthetic data.""",
                "passing_status": "PASS"
            },
            
            "logically_consistent": {
                "weight": 9,
                "prompt": """Check for logical consistency across all fields in this SYNTHETIC incident:

INCIDENT DATA:
{incident_json}

VERIFY (with reasonable flexibility):
1. Timestamps: opened_at <= resolved_at <= closed_at (or null if not reached)
2. Priority roughly matches impact + urgency (allow minor mismatches)
3. Resolution generally addresses the reported problem
4. State transitions are reasonable
5. Work notes show a coherent investigation flow
6. Comments relate to the issue theme
7. Activities timeline is chronological
8. SLA deadlines are reasonable for priority level
9. Assignment group is plausible for category
10. Escalation/reassignment counts aren't wildly wrong

ACCEPTABLE:
- Minor timestamp overlaps or gaps
- Slight priority/impact mismatches
- Generic work notes that don't perfectly mirror description
- Some placeholder values ("N/A", "None", nulls)

ONLY FAIL IF:
- MAJOR contradictions (resolved before opened)
- Completely unrelated resolution to problem
- Nonsensical state transitions (New -> Closed without In Progress)
- Timeline makes no sense

ANSWER FORMAT:
Status: PASS or FAIL
Confidence: (0-100%)
Reasoning: (Brief explanation)
Contradictions: (List MAJOR inconsistencies only, or "None")

Be REASONABLE - perfect alignment isn't expected for synthetic data.""",
                "passing_status": "PASS"
            },
            
            "realistic_scenario": {
                "weight": 7,
                "prompt": """Assess if this SYNTHETIC incident represents a plausible enterprise IT scenario:

INCIDENT DATA:
{incident_json}

EVALUATE:
1. Could this type of problem occur in enterprise IT?
2. Is the general scenario believable?
3. Would an IT professional recognize this pattern?
4. Do the resolution steps make practical sense?
5. Is the communication style professional?
6. Are the affected systems typical for enterprise?

ACCEPTABLE:
- Generic placeholder names and IDs
- Somewhat formulaic language
- Standard IT patterns and procedures
- Common enterprise technology mentions
- Professional but not overly detailed communication

ONLY FAIL IF:
- Completely impossible scenario (e.g., "quantum entanglement caused printer jam")
- Nonsensical technology mix
- Clearly fantasy or science fiction elements
- Would never happen in real enterprise IT

ANSWER FORMAT:
Status: PASS or FAIL
Confidence: (0-100%)
Reasoning: (Brief explanation)
Red Flags: (List impossibilities, or "None")

Be GENEROUS - synthetic data with placeholders can still represent realistic scenarios.""",
                "passing_status": "PASS"
            },
            
            "field_coherence": {
                "weight": 6,
                "prompt": """Verify that fields in this SYNTHETIC incident tell a reasonably coherent story:

INCIDENT DATA:
{incident_json}

CHECK (with flexibility):
1. Short description relates to detailed description theme
2. Detailed description connects to resolution approach
3. Root cause is plausible for the problem
4. Work notes show some investigation progress
5. Comments show user-technician interaction
6. Activities show incident lifecycle
7. Related records are thematically relevant (if present)
8. Error messages align with problem type

ACCEPTABLE:
- Work notes that are somewhat generic but relevant
- Comments that follow standard IT support patterns
- Some fields with placeholder values ("N/A", nulls)
- Minor thematic variations between fields
- Generic but contextually appropriate content

ONLY FAIL IF:
- Complete disconnect (description about email, resolution about hardware)
- Random unrelated content
- Fields contradict each other fundamentally
- Obvious copy-paste errors or mismatches

ANSWER FORMAT:
Status: PASS or FAIL
Confidence: (0-100%)
Reasoning: (Brief explanation)
Disconnects: (List major disconnections, or "None")

Be REASONABLE - synthetic data can have generic patterns while still being coherent.""",
                "passing_status": "PASS"
            }
        }
        
        self.results = {
            'verification_summary': {},
            'incident_verifications': [],
            'failed_incidents': [],
            'metadata': {}
        }
    
    def load_synthetic_data(self) -> List[Dict]:
        """Load synthetic incidents."""
        print("📂 Loading synthetic data...")
        
        if not os.path.exists(SYNTHETIC_FILE):
            print(f"❌ Synthetic data not found: {SYNTHETIC_FILE}")
            return []
        
        with open(SYNTHETIC_FILE, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        
        # Handle different formats
        if isinstance(raw_data, list):
            data = raw_data
        elif isinstance(raw_data, dict):
            if 'incidents' in raw_data:
                data = raw_data['incidents']
            elif 'synthetic_incidents' in raw_data:
                data = raw_data['synthetic_incidents']
            elif 'data' in raw_data:
                data = raw_data['data']
            else:
                data = []
                for key, value in raw_data.items():
                    if isinstance(value, list) and len(value) > 0 and isinstance(value[0], dict):
                        data = value
                        print(f"🔄 Found incidents in key: '{key}'")
                        break
                if not data:
                    print(f"❌ Could not find incidents. Keys: {list(raw_data.keys())}")
                    return []
        else:
            print(f"❌ Unexpected data format: {type(raw_data)}")
            return []
        
        print(f"✅ Loaded {len(data)} synthetic incidents")
        return data
    
    def verify_incident(self, incident: Dict, incident_id: str) -> Dict:
        """Verify a single incident across all criteria."""
        print(f"\n  🔍 Verifying: {incident_id}")
        
        # Prepare incident JSON for LLM
        incident_json = json.dumps(incident, indent=2)
        
        verification_result = {
            'incident_id': incident_id,
            'timestamp': datetime.now().isoformat(),
            'criteria_results': {},
            'overall_pass': True,
            'total_score': 0,
            'max_score': 0
        }
        
        # Save first incident ID for debug
        if '_first_incident_id' not in self.results:
            self.results['_first_incident_id'] = incident_id
        
        for criterion_name, criterion_config in self.verification_criteria.items():
            print(f"    Checking: {criterion_name}...", end=' ')
            
            # Prepare prompt
            prompt = criterion_config['prompt'].format(incident_json=incident_json)
            
            # Call LLM
            try:
                response = self.aide.call_llm(
                    model=self.model_name,
                    payload={
                        "messages": [
                            {"role": "system", "content": "You are an expert IT service management auditor. Provide precise, strict verification responses."},
                            {"role": "user", "content": prompt}
                        ],
                        "temperature": 0.3,  # Lower for consistency
                        "max_completion_tokens": 500
                    }
                )
                
                # Extract response
                content = self._extract_content(response)
                
                # DEBUG: Print LLM response
                if incident_id == self.results.get('_first_incident_id'):
                    print(f"\n  DEBUG - LLM Response for {criterion_name}:")
                    print(f"  {content[:300]}...")
                
                # Parse response
                status = "FAIL"
                confidence = 0
                reasoning = ""
                details = ""
                
                if content:
                    # Try to parse structured format
                    lines = content.split('\n')
                    for line in lines:
                        line = line.strip()
                        if not line:
                            continue
                        
                        if line.startswith('Status:') or line.startswith('**Status:**'):
                            status_text = line.split(':', 1)[1].strip().upper() if ':' in line else line.upper()
                            if 'PASS' in status_text:
                                status = "PASS"
                            elif 'FAIL' in status_text:
                                status = "FAIL"
                        elif line.startswith('Confidence:') or line.startswith('**Confidence:**'):
                            conf_text = line.split(':', 1)[1].strip() if ':' in line else line
                            try:
                                # Extract number
                                nums = [int(s) for s in conf_text.split() if s.replace('%', '').replace('-', '').isdigit()]
                                if nums:
                                    confidence = max(0, min(100, nums[0]))
                            except:
                                confidence = 50
                        elif line.startswith('Reasoning:') or line.startswith('**Reasoning:**'):
                            reasoning = line.split(':', 1)[1].strip() if ':' in line else ""
                        elif any(keyword in line for keyword in ['Violations:', 'Issues:', 'Contradictions:', 'Red Flags:', 'Disconnects:']):
                            details = line.split(':', 1)[1].strip() if ':' in line else ""
                    
                    # Fallback: if no Status found, check for PASS/FAIL in content
                    if status == "FAIL" and confidence == 0:
                        content_upper = content.upper()
                        if 'PASS' in content_upper and 'FAIL' not in content_upper:
                            status = "PASS"
                            confidence = 70  # Default moderate confidence
                        elif 'NO PII' in content_upper or 'CLEAN' in content_upper:
                            status = "PASS"
                            confidence = 80
                
                # Score
                weight = criterion_config['weight']
                score = weight if status == "PASS" else 0
                
                verification_result['criteria_results'][criterion_name] = {
                    'status': status,
                    'confidence': confidence,
                    'reasoning': reasoning,
                    'details': details,
                    'weight': weight,
                    'score': score
                }
                
                verification_result['total_score'] += score
                verification_result['max_score'] += weight
                
                if status == "FAIL":
                    verification_result['overall_pass'] = False
                
                print(f"{status} ({confidence}%)")
                
                # Rate limit
                time.sleep(self.rate_limit_delay)
                
            except Exception as e:
                print(f"ERROR: {str(e)[:50]}")
                verification_result['criteria_results'][criterion_name] = {
                    'status': 'ERROR',
                    'confidence': 0,
                    'reasoning': f"Verification failed: {str(e)}",
                    'details': '',
                    'weight': criterion_config['weight'],
                    'score': 0
                }
                verification_result['overall_pass'] = False
        
        return verification_result
    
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
    
    def run_verification(self) -> Dict:
        """Run LLM-based verification on all incidents."""
        print("\n" + "="*80)
        print("🔍 LLM-AS-A-VERIFIER: BINARY VALIDATION")
        print("="*80)
        print(f"\nModel: {self.model_name}")
        print(f"Criteria: {len(self.verification_criteria)}")
        
        # Load data
        incidents = self.load_synthetic_data()
        if not incidents:
            return {}
        
        print(f"\n🎯 Verifying {len(incidents)} incidents...")
        
        # Verify each incident
        passed_count = 0
        
        for incident in tqdm(incidents, desc="Verifying", unit="incident"):
            incident_id = incident.get('metadata', {}).get('source_cluster', 'unknown')
            
            verification = self.verify_incident(incident, incident_id)
            self.results['incident_verifications'].append(verification)
            
            if verification['overall_pass']:
                passed_count += 1
            else:
                self.results['failed_incidents'].append({
                    'incident_id': incident_id,
                    'failed_criteria': [k for k, v in verification['criteria_results'].items() if v['status'] != 'PASS'],
                    'score': verification['total_score'],
                    'max_score': verification['max_score']
                })
        
        # Calculate summary statistics
        total = len(incidents)
        
        criteria_stats = {}
        for criterion_name in self.verification_criteria.keys():
            passes = sum(1 for v in self.results['incident_verifications'] 
                        if v['criteria_results'].get(criterion_name, {}).get('status') == 'PASS')
            criteria_stats[criterion_name] = {
                'passed': passes,
                'failed': total - passes,
                'pass_rate': (passes / total) * 100 if total > 0 else 0
            }
        
        self.results['verification_summary'] = {
            'total_incidents': total,
            'passed_incidents': passed_count,
            'failed_incidents': total - passed_count,
            'overall_pass_rate': (passed_count / total) * 100 if total > 0 else 0,
            'criteria_stats': criteria_stats,
            'model_used': self.model_name,
            'verification_date': datetime.now().isoformat()
        }
        
        self.results['metadata'] = {
            'total_criteria': len(self.verification_criteria),
            'weighted_scoring': True,
            'strict_mode': True
        }
        
        print(f"\n✅ Verification complete!")
        print(f"   Overall Pass Rate: {passed_count}/{total} ({self.results['verification_summary']['overall_pass_rate']:.1f}%)")
        
        return self.results
    
    def save_results(self):
        """Save verification results."""
        print(f"\n💾 Saving results...")
        
        # Remove debug field
        results_to_save = {k: v for k, v in self.results.items() if k != '_first_incident_id'}
        
        # Save JSON report
        with open(LLM_VERIFY_REPORT, 'w', encoding='utf-8') as f:
            json.dump(results_to_save, f, indent=2, ensure_ascii=False)
        print(f"✅ Saved report: {LLM_VERIFY_REPORT}")
        
        # Save summary
        with open(LLM_VERIFY_SUMMARY, 'w', encoding='utf-8') as f:
            summary = self.results['verification_summary']
            
            f.write("="*80 + "\n")
            f.write("LLM-AS-A-VERIFIER: BINARY VALIDATION SUMMARY\n")
            f.write("="*80 + "\n\n")
            
            f.write(f"Model: {summary['model_used']}\n")
            f.write(f"Date: {summary['verification_date']}\n")
            f.write(f"Total Incidents: {summary['total_incidents']}\n\n")
            
            f.write("OVERALL RESULTS:\n")
            f.write(f"  ✅ Passed: {summary['passed_incidents']} ({summary['overall_pass_rate']:.1f}%)\n")
            f.write(f"  ❌ Failed: {summary['failed_incidents']} ({100-summary['overall_pass_rate']:.1f}%)\n\n")
            
            f.write("="*80 + "\n")
            f.write("CRITERIA BREAKDOWN:\n")
            f.write("="*80 + "\n\n")
            
            for criterion, stats in summary['criteria_stats'].items():
                status_icon = "✅" if stats['pass_rate'] >= 90 else "⚠️" if stats['pass_rate'] >= 70 else "❌"
                f.write(f"{status_icon} {criterion}:\n")
                f.write(f"   Passed: {stats['passed']}/{summary['total_incidents']} ({stats['pass_rate']:.1f}%)\n")
                f.write(f"   Failed: {stats['failed']}\n\n")
            
            f.write("="*80 + "\n")
            f.write("FAILED INCIDENTS:\n")
            f.write("="*80 + "\n\n")
            
            if self.results['failed_incidents']:
                for failed in self.results['failed_incidents']:
                    f.write(f"❌ {failed['incident_id']}\n")
                    f.write(f"   Score: {failed['score']}/{failed['max_score']}\n")
                    f.write(f"   Failed: {', '.join(failed['failed_criteria'])}\n\n")
            else:
                f.write("✅ No failures - all incidents passed verification!\n\n")
            
            f.write("="*80 + "\n")
        
        print(f"✅ Saved summary: {LLM_VERIFY_SUMMARY}")


def main():
    """Main verification workflow."""
    print("\n" + "="*80)
    print("LLM-AS-A-VERIFIER: BINARY PASS/FAIL VALIDATION")
    print("="*80)
    
    verifier = LLMVerifier(model_name="gpt-5.2", rate_limit_delay=1.0)
    
    # Run verification
    results = verifier.run_verification()
    
    if not results:
        print("❌ Verification failed")
        return
    
    # Save results
    verifier.save_results()
    
    print("\n" + "="*80)
    print("✅ LLM VERIFICATION COMPLETE!")
    print("="*80)
    print(f"\n📁 Output files:")
    print(f"   {LLM_VERIFY_REPORT}")
    print(f"   {LLM_VERIFY_SUMMARY}")
    print()


if __name__ == "__main__":
    main()
