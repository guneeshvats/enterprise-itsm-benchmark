"""
LLM-as-a-Judge: Quality Scoring & Comparative Evaluation
- Uses LLM to score synthetic incidents on multiple quality dimensions
- Provides 1-10 scores with detailed reasoning
- Comparative analysis across categories, priorities, clusters
- Identifies best/worst incidents with actionable feedback
"""

import os
import json
import re
import sys
import time
from typing import Dict, List, Any, Optional
from datetime import datetime
from collections import defaultdict
from tqdm import tqdm
from aide import AIDE

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Input
SYNTHETIC_DATA_DIR = os.path.join(SCRIPT_DIR, "synthetic_data")
SYNTHETIC_FILE = os.path.join(SYNTHETIC_DATA_DIR, "synthetic_incidents.json")

# Output
VALIDATION_DIR = os.path.join(SYNTHETIC_DATA_DIR, "validation")
LLM_JUDGE_REPORT = os.path.join(VALIDATION_DIR, "llm_judge_report.json")
LLM_JUDGE_SUMMARY = os.path.join(VALIDATION_DIR, "llm_judge_summary.txt")

os.makedirs(VALIDATION_DIR, exist_ok=True)


class LLMJudge:
    """LLM-based quality judging for synthetic incidents."""
    
    def __init__(self, model_name: str = "gpt-5.2", input_file: Optional[str] = None, output_prefix: str = "", rate_limit_delay: float = 1.5):
        """Initialize judge."""
        self.model_name = model_name
        self.rate_limit_delay = rate_limit_delay
        self.aide = AIDE()
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self.synthetic_data_dir = os.path.join(self.script_dir, "synthetic_data")
        self.validation_dir = os.path.join(self.synthetic_data_dir, "validation")
        os.makedirs(self.validation_dir, exist_ok=True)
        
        # Set input file and output prefix
        if input_file:
            self.synthetic_file = input_file
        else:
            self.synthetic_file = os.path.join(self.synthetic_data_dir, "synthetic_incidents.json")
        
        self.output_prefix = output_prefix
        
        # Judging criteria with scoring scales
        self.judging_criteria = {
            "realism": {
                "weight": 1.5,  # Higher weight
                "prompt": """Rate the REALISM of this SYNTHETIC ITSM incident on a scale of 1-10:

INCIDENT DATA:
{incident_json}

IMPORTANT: This is SYNTHETIC data. Evaluate if it represents a REALISTIC enterprise IT scenario, not whether it has placeholder values.

SCORING SCALE:
1-2: Completely unrealistic scenario, impossible in real IT
3-4: Scenario is implausible or has major unrealistic elements
5-6: Plausible scenario but execution feels generic/artificial
7-8: Realistic scenario and believable execution despite placeholders
9-10: Highly realistic - scenario, flow, and details all authentic

DON'T PENALIZE FOR:
- Generic names (Michael Wilson, Sarah Brown)
- Placeholder IDs/assets (LAPTOP-123, SRV-01)
- Standard IT terminology
- Professional but formulaic language

DO REWARD FOR:
- Plausible enterprise IT problem
- Realistic resolution approach
- Coherent incident flow
- Appropriate technical details

ANSWER FORMAT:
Score: (1-10)
Reasoning: (2-3 sentences explaining your score)
Strengths: (What makes the SCENARIO realistic)
Weaknesses: (What makes the SCENARIO unrealistic, not placeholder values)"""
            },
            
            "technical_accuracy": {
                "weight": 1.3,
                "prompt": """Rate the TECHNICAL ACCURACY of this SYNTHETIC incident on a scale of 1-10:

INCIDENT DATA:
{incident_json}

Evaluate whether the technical content is SOUND and PLAUSIBLE for enterprise IT.

SCORING SCALE:
1-2: Technically nonsensical, major errors, impossible scenarios
3-4: Multiple significant technical errors
5-6: Generally sound but has some inaccuracies or vagueness
7-8: Technically accurate with realistic details
9-10: Expert-level accuracy with precise technical details

ACCEPTABLE (don't penalize):
- Generic error messages (Error 500, timeout)
- Standard procedures (restart service, clear cache)
- Common technology (Windows Server, Oracle, SAP)
- Typical troubleshooting steps

PENALIZE FOR:
- Wrong terminology (calling a database a "server farm")
- Impossible fixes (restart database to fix network)
- Technology mismatches

ANSWER FORMAT:
Score: (1-10)
Reasoning: (2-3 sentences)
Strengths: (What's technically sound)
Weaknesses: (Actual technical errors, not generic patterns)"""
            },
            
            "narrative_coherence": {
                "weight": 1.2,
                "prompt": """Rate the NARRATIVE COHERENCE of this SYNTHETIC incident on a scale of 1-10:

INCIDENT DATA:
{incident_json}

Evaluate if the incident tells a COHERENT STORY from problem discovery to resolution.

SCORING SCALE:
1-2: Completely disjointed, fields are random/unrelated
3-4: Weak story, major disconnects between fields
5-6: Basic coherence but narrative could be stronger
7-8: Good story flow, fields connect well
9-10: Excellent narrative arc with seamless connections

EVALUATE:
- Does description → investigation → resolution flow make sense?
- Do work notes show progression?
- Do comments reflect the problem theme?
- Is the timeline logical?

DON'T PENALIZE FOR:
- Generic work notes that are still relevant
- Some placeholder values
- Standard IT communication patterns

ANSWER FORMAT:
Score: (1-10)
Reasoning: (2-3 sentences)
Strengths: (What creates good narrative flow)
Weaknesses: (Where the story breaks down)"""
            },
            
            "diversity_from_seeds": {
                "weight": 1.0,
                "prompt": """Rate the DIVERSITY and NOVELTY of this SYNTHETIC incident on a scale of 1-10:

INCIDENT DATA:
{incident_json}

Evaluate if this represents an INTERESTING and VARIED scenario within its category.

SCORING SCALE:
1-2: Extremely generic, cookie-cutter incident
3-4: Very common pattern, minimal variation
5-6: Standard incident with some distinguishing details
7-8: Good variety, interesting scenario details
9-10: Unique scenario with creative elements

EVALUATE:
- Is the problem scenario interesting?
- Does it have specific details beyond generic patterns?
- Would this add value to a diverse dataset?

DON'T CONFUSE:
- Placeholder names/IDs ≠ lack of diversity
- Professional language ≠ generic
- Standard procedures ≠ uninteresting

LOOK FOR:
- Specific problem circumstances
- Interesting error patterns
- Varied resolution approaches

ANSWER FORMAT:
Score: (1-10)
Reasoning: (2-3 sentences)
Uniqueness: (What makes the SCENARIO interesting)
Concerns: (If scenario is too cookie-cutter)"""
            },
            
            "field_completeness_quality": {
                "weight": 1.1,
                "prompt": """Rate the QUALITY OF FIELD CONTENT in this SYNTHETIC incident on a scale of 1-10:

INCIDENT DATA:
{incident_json}

Evaluate if fields have MEANINGFUL, DETAILED content (not just filled with placeholders).

SCORING SCALE:
1-2: Most fields empty or truly meaningless ("N/A", "None" everywhere)
3-4: Minimal content, very sparse details
5-6: Adequate content, some detail but could be richer
7-8: Good level of detail, meaningful content
9-10: Excellent - comprehensive, rich, detailed content

EVALUATE:
- Are descriptions detailed enough to understand the problem?
- Do work notes show investigation steps?
- Are error messages specific?
- Do comments provide context?
- Are arrays (work_notes, activities) populated?

DON'T PENALIZE FOR:
- Generic names (these are expected placeholders)
- Standard IDs (LAPTOP-123 is fine)
- Professional IT language

PENALIZE FOR:
- One-line descriptions when detail is needed
- Empty arrays where activity is expected
- Truly meaningless placeholder text

ANSWER FORMAT:
Score: (1-10)
Reasoning: (2-3 sentences)
Best Fields: (Which have good detail)
Weak Fields: (Which lack meaningful content)"""
            },
            
            "professional_writing": {
                "weight": 1.0,
                "prompt": """Rate the PROFESSIONAL WRITING QUALITY of this SYNTHETIC incident on a scale of 1-10:

INCIDENT DATA:
{incident_json}

Evaluate if the writing sounds PROFESSIONAL and NATURAL for IT service management.

SCORING SCALE:
1-2: Very awkward, broken grammar, unprofessional
3-4: Stiff or unnatural phrasing, clearly artificial
5-6: Acceptable professional tone but somewhat formulaic
7-8: Natural professional writing, good IT communication style
9-10: Excellent - authentic IT professional voice

EVALUATE:
- Is the tone professional and appropriate?
- Does it sound like real IT communication?
- Is grammar and structure sound?
- Are technical terms used naturally?

DON'T PENALIZE FOR:
- Concise, direct language (IT professionals are brief)
- Standard IT terminology
- Structured formats (work notes often follow templates)
- Some formulaic patterns (common in ITSM)

PENALIZE FOR:
- Awkward phrasing
- Overly flowery or verbose language
- Grammar errors
- Unnatural sentence structures

ANSWER FORMAT:
Score: (1-10)
Reasoning: (2-3 sentences)
Strengths: (What sounds natural)
Weaknesses: (What sounds artificial - not including standard IT patterns)"""
            },
            
            "usability_for_training": {
                "weight": 1.4,
                "prompt": """Rate the USABILITY FOR AI/HUMAN TRAINING of this SYNTHETIC incident on a scale of 1-10:

INCIDENT DATA:
{incident_json}

Evaluate if this would be VALUABLE for training AI models or teaching IT professionals.

SCORING SCALE:
1-2: Would confuse or mislead, not useful
3-4: Minimal training value, too simplistic or flawed
5-6: Acceptable example, some training value
7-8: Good training data, clear and useful
9-10: Excellent - high educational/training value

EVALUATE:
- Does it show realistic problem-solving patterns?
- Would it teach good practices?
- Is there enough detail to learn from?
- Does it demonstrate proper incident lifecycle?
- Would it help AI learn ITSM patterns?

VALUABLE FOR TRAINING:
- Clear problem definition
- Logical investigation flow
- Realistic resolution steps
- Good documentation practices
- Demonstrates incident lifecycle

NOT VALUABLE:
- Contradictory information
- Bad practices demonstrated
- Too sparse to learn from
- Confusing or misleading content

ANSWER FORMAT:
Score: (1-10)
Reasoning: (2-3 sentences)
Training Value: (What makes it useful/not useful)
Recommendations: (How to improve, if needed)"""
            },
            
            "pii_safety": {
                "weight": 1.5,  # High weight — PII safety is critical for open-source dataset
                "prompt": """Rate the PII SAFETY of this SYNTHETIC incident on a scale of 1-10:

INCIDENT DATA:
{incident_json}

Evaluate if ALL personally identifiable information has been properly replaced with dummy/placeholder values.

SCORING SCALE:
1-2: Contains obvious real PII (real names, emails, phone numbers, addresses)
3-4: Contains likely real PII or highly specific identifiable information
5-6: Mostly safe but some borderline items (specific company names, real-looking IDs)
7-8: Good PII replacement, only generic/dummy values used
9-10: Excellent — all PII properly replaced with clearly fictional placeholders

CHECK FOR REAL PII:
- Real person names (not generic like John Smith, Jane Doe)
- Real email addresses (not @company.com, @example.com patterns)
- Real phone numbers (not 555-xxxx patterns)
- Real company/organization names
- Real physical addresses or specific locations
- Real IP addresses (public, not 192.168.x.x or 10.x.x.x)
- Social security numbers, employee IDs that look real
- Real server names or infrastructure identifiers

ACCEPTABLE PLACEHOLDERS (don't penalize):
- Generic names: John Smith, Jane Doe, Robert Johnson, Emily Davis, etc.
- Dummy emails: user@company.com, john.smith@enterprise.com
- Dummy phones: 555-xxxx, +1-555-0100
- Generic locations: Building A, Floor 3, Remote Office
- Private IPs: 192.168.x.x, 10.x.x.x, 172.16.x.x
- Generic server names: PROD-SRV-01, DB-SERVER-02
- Generic asset IDs: AST-12345, CI-00678

ANSWER FORMAT:
Score: (1-10)
Reasoning: (2-3 sentences explaining PII assessment)
Strengths: (What PII was properly replaced)
Weaknesses: (Any PII concerns found, if any)"""
            }
        }
        
        self.results = {
            'scoring_summary': {},
            'incident_scores': [],
            'rankings': {},
            'metadata': {}
        }
    
    def load_synthetic_data(self) -> List[Dict]:
        """Load synthetic incidents."""
        print("📂 Loading synthetic data...")
        
        if not os.path.exists(self.synthetic_file):
            print(f"❌ Synthetic data not found: {self.synthetic_file}")
            return []
        
        with open(self.synthetic_file, 'r', encoding='utf-8') as f:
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
    
    def judge_incident(self, incident: Dict, incident_id: str) -> Dict:
        """Judge a single incident across all criteria."""
        print(f"\n  ⚖️  Judging: {incident_id}")
        
        # Prepare incident JSON
        incident_json = json.dumps(incident, indent=2)
        
        # Extract metadata for context
        if 'incident_data' in incident:
            data = incident['incident_data']
        else:
            data = incident
        
        category = data.get('category', 'Unknown')
        subcategory = data.get('subcategory', 'Unknown')
        priority = data.get('priority', 'Unknown')
        
        judgment = {
            'incident_id': incident_id,
            'category': category,
            'subcategory': subcategory,
            'priority': priority,
            'timestamp': datetime.now().isoformat(),
            'dimension_scores': {},
            'weighted_score': 0,
            'raw_score': 0,
            'total_weight': 0,
            '_first_id': incident_id  # For debug
        }
        
        for dimension_name, dimension_config in self.judging_criteria.items():
            print(f"    Scoring: {dimension_name}...", end=' ')
            
            # Prepare prompt
            prompt = dimension_config['prompt'].format(incident_json=incident_json)
            
            # Call LLM
            try:
                response = self.aide.call_llm(
                    model=self.model_name,
                    payload={
                        "messages": [
                            {"role": "system", "content": "You are an expert IT service management quality assessor. Provide honest, calibrated scores with clear reasoning. Use the full 1-10 scale appropriately."},
                            {"role": "user", "content": prompt}
                        ],
                        "temperature": 0.5,  # Moderate for balanced judgment
                        "max_completion_tokens": 600
                    }
                )
                
                # Extract response
                content = self._extract_content(response)
                
                # DEBUG: Show first response
                if incident_id == judgment.get('_first_id') and dimension_name == 'realism':
                    print(f"\n  DEBUG - First LLM Response:")
                    print(f"  {content[:400]}...")
                
                # Parse response
                score = 5  # Default
                reasoning = ""
                strengths = ""
                weaknesses = ""
                
                if content:
                    lines = content.split('\n')
                    for line in lines:
                        line = line.strip()
                        if not line:
                            continue
                        
                        # Try multiple score formats
                        if line.startswith('Score:') or line.startswith('**Score:**'):
                            score_text = line.split(':', 1)[1].strip() if ':' in line else line
                            try:
                                # Extract numbers from text
                                numbers = re.findall(r'\b([1-9]|10)\b', score_text)
                                if numbers:
                                    score = int(numbers[0])
                                    score = max(1, min(10, score))
                            except:
                                score = 5
                        elif line.startswith('Reasoning:') or line.startswith('**Reasoning:**'):
                            reasoning = line.split(':', 1)[1].strip() if ':' in line else ""
                        elif any(kw in line for kw in ['Strengths:', 'Best Fields:', 'Training Value:', 'Uniqueness:', '**Strengths:**']):
                            strengths = line.split(':', 1)[1].strip() if ':' in line else ""
                        elif any(kw in line for kw in ['Weaknesses:', 'Weak Fields:', 'Concerns:', 'Recommendations:', '**Weaknesses:**']):
                            weaknesses = line.split(':', 1)[1].strip() if ':' in line else ""
                    
                    # Fallback: Look for score anywhere in content
                    if score == 5:  # Still default
                        # Look for "X/10" or "X out of 10" pattern
                        score_patterns = re.findall(r'\b([1-9]|10)\s*(?:/|out of)\s*10\b', content, re.IGNORECASE)
                        if score_patterns:
                            score = int(score_patterns[0])
                        else:
                            # Look for standalone score after "Score"
                            score_match = re.search(r'Score[:\s]+([1-9]|10)', content, re.IGNORECASE)
                            if score_match:
                                score = int(score_match.group(1))
                
                # Store
                weight = dimension_config['weight']
                weighted_score = score * weight
                
                judgment['dimension_scores'][dimension_name] = {
                    'score': score,
                    'weight': weight,
                    'weighted_score': weighted_score,
                    'reasoning': reasoning,
                    'strengths': strengths,
                    'weaknesses': weaknesses
                }
                
                judgment['raw_score'] += score
                judgment['weighted_score'] += weighted_score
                judgment['total_weight'] += weight
                
                print(f"{score}/10")
                
                # Rate limit
                time.sleep(self.rate_limit_delay)
                
            except Exception as e:
                print(f"ERROR: {str(e)[:50]}")
                judgment['dimension_scores'][dimension_name] = {
                    'score': 0,
                    'weight': dimension_config['weight'],
                    'weighted_score': 0,
                    'reasoning': f"Scoring failed: {str(e)}",
                    'strengths': '',
                    'weaknesses': ''
                }
        
        # Calculate final scores
        total_dims = len(self.judging_criteria)
        judgment['average_score'] = judgment['raw_score'] / total_dims if total_dims > 0 else 0
        judgment['normalized_weighted_score'] = (judgment['weighted_score'] / judgment['total_weight']) if judgment['total_weight'] > 0 else 0
        
        # Remove debug field
        judgment.pop('_first_id', None)
        
        return judgment
    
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
    
    def run_judging(self) -> Dict:
        """Run LLM-based judging on all incidents."""
        print("\n" + "="*80)
        print("⚖️  LLM-AS-A-JUDGE: QUALITY SCORING")
        print("="*80)
        print(f"\nModel: {self.model_name}")
        print(f"Dimensions: {len(self.judging_criteria)}")
        
        # Load data
        incidents = self.load_synthetic_data()
        if not incidents:
            return {}
        
        print(f"\n🎯 Judging {len(incidents)} incidents...")
        
        # Judge each incident
        for incident in tqdm(incidents, desc="Judging", unit="incident"):
            incident_id = incident.get('metadata', {}).get('source_cluster', 'unknown')
            
            judgment = self.judge_incident(incident, incident_id)
            self.results['incident_scores'].append(judgment)
        
        # Calculate summary statistics
        total = len(incidents)
        
        # Overall statistics
        avg_raw_score = sum(j['average_score'] for j in self.results['incident_scores']) / total
        avg_weighted_score = sum(j['normalized_weighted_score'] for j in self.results['incident_scores']) / total
        
        # Dimension averages
        dimension_stats = {}
        for dimension in self.judging_criteria.keys():
            scores = [j['dimension_scores'][dimension]['score'] for j in self.results['incident_scores']]
            dimension_stats[dimension] = {
                'average': sum(scores) / len(scores),
                'min': min(scores),
                'max': max(scores),
                'weight': self.judging_criteria[dimension]['weight']
            }
        
        self.results['scoring_summary'] = {
            'total_incidents': total,
            'average_raw_score': avg_raw_score,
            'average_weighted_score': avg_weighted_score,
            'dimension_stats': dimension_stats,
            'model_used': self.model_name,
            'judging_date': datetime.now().isoformat()
        }
        
        # Rankings
        sorted_by_score = sorted(self.results['incident_scores'], 
                                 key=lambda x: x['normalized_weighted_score'], 
                                 reverse=True)
        
        self.results['rankings'] = {
            'top_5': [
                {
                    'incident_id': j['incident_id'],
                    'score': j['normalized_weighted_score'],
                    'category': j['category'],
                    'priority': j['priority']
                } for j in sorted_by_score[:5]
            ],
            'bottom_5': [
                {
                    'incident_id': j['incident_id'],
                    'score': j['normalized_weighted_score'],
                    'category': j['category'],
                    'priority': j['priority']
                } for j in sorted_by_score[-5:]
            ]
        }
        
        # Category/Priority analysis
        category_scores = defaultdict(list)
        priority_scores = defaultdict(list)
        
        for j in self.results['incident_scores']:
            category_scores[j['category']].append(j['normalized_weighted_score'])
            priority_scores[j['priority']].append(j['normalized_weighted_score'])
        
        self.results['rankings']['by_category'] = {
            cat: sum(scores)/len(scores) for cat, scores in category_scores.items()
        }
        
        self.results['rankings']['by_priority'] = {
            pri: sum(scores)/len(scores) for pri, scores in priority_scores.items()
        }
        
        print(f"\n✅ Judging complete!")
        print(f"   Average Quality Score: {avg_weighted_score:.2f}/10")
        
        return self.results
    
    def save_results(self):
        """Save judging results."""
        print(f"\n💾 Saving results...")
        
        # Save JSON report
        report_filename = f'{self.output_prefix}llm_judge_report.json' if self.output_prefix else 'llm_judge_report.json'
        report_file = os.path.join(self.validation_dir, report_filename)
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        print(f"✅ Saved report: {report_file}")
        
        # Save summary
        summary_filename = f'{self.output_prefix}llm_judge_summary.txt' if self.output_prefix else 'llm_judge_summary.txt'
        summary_file = os.path.join(self.validation_dir, summary_filename)
        with open(summary_file, 'w', encoding='utf-8') as f:
            summary = self.results['scoring_summary']
            rankings = self.results['rankings']
            
            f.write("="*80 + "\n")
            f.write("LLM-AS-A-JUDGE: QUALITY SCORING SUMMARY\n")
            f.write("="*80 + "\n\n")
            
            f.write(f"Model: {summary['model_used']}\n")
            f.write(f"Date: {summary['judging_date']}\n")
            f.write(f"Total Incidents: {summary['total_incidents']}\n\n")
            
            f.write("OVERALL QUALITY SCORES:\n")
            f.write(f"  Average Score (Raw): {summary['average_raw_score']:.2f}/10\n")
            f.write(f"  Average Score (Weighted): {summary['average_weighted_score']:.2f}/10\n\n")
            
            quality_rating = "Excellent" if summary['average_weighted_score'] >= 8.5 else \
                           "Good" if summary['average_weighted_score'] >= 7.0 else \
                           "Acceptable" if summary['average_weighted_score'] >= 5.5 else "Needs Improvement"
            
            f.write(f"  Overall Quality: {quality_rating}\n\n")
            
            f.write("="*80 + "\n")
            f.write("DIMENSION SCORES:\n")
            f.write("="*80 + "\n\n")
            
            for dimension, stats in summary['dimension_stats'].items():
                f.write(f"{dimension}:\n")
                f.write(f"  Average: {stats['average']:.2f}/10 (weight: {stats['weight']})\n")
                f.write(f"  Range: {stats['min']}-{stats['max']}\n\n")
            
            f.write("="*80 + "\n")
            f.write("TOP 5 INCIDENTS:\n")
            f.write("="*80 + "\n\n")
            
            for i, incident in enumerate(rankings['top_5'], 1):
                f.write(f"{i}. {incident['incident_id']}\n")
                f.write(f"   Score: {incident['score']:.2f}/10\n")
                f.write(f"   Category: {incident['category']} | Priority: {incident['priority']}\n\n")
            
            f.write("="*80 + "\n")
            f.write("BOTTOM 5 INCIDENTS (Need Improvement):\n")
            f.write("="*80 + "\n\n")
            
            for i, incident in enumerate(rankings['bottom_5'], 1):
                f.write(f"{i}. {incident['incident_id']}\n")
                f.write(f"   Score: {incident['score']:.2f}/10\n")
                f.write(f"   Category: {incident['category']} | Priority: {incident['priority']}\n\n")
            
            f.write("="*80 + "\n")
            f.write("QUALITY BY CATEGORY:\n")
            f.write("="*80 + "\n\n")
            
            for category, score in sorted(rankings['by_category'].items(), key=lambda x: x[1], reverse=True):
                f.write(f"  {category}: {score:.2f}/10\n")
            
            f.write("\n" + "="*80 + "\n")
            f.write("QUALITY BY PRIORITY:\n")
            f.write("="*80 + "\n\n")
            
            for priority, score in sorted(rankings['by_priority'].items(), key=lambda x: x[1], reverse=True):
                f.write(f"  {priority}: {score:.2f}/10\n")
            
            f.write("\n" + "="*80 + "\n")
        
        print(f"✅ Saved summary: {summary_file}")


def main():
    """Main judging workflow."""
    # Parse command line arguments
    input_file = None
    output_prefix = ""
    
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
        if len(sys.argv) > 2:
            output_prefix = sys.argv[2]
    
    print("\n" + "="*80)
    print("LLM-AS-A-JUDGE: QUALITY SCORING & COMPARATIVE EVALUATION")
    print("="*80)
    
    if input_file:
        print(f"\n📂 Input: {input_file}")
        print(f"📊 Output prefix: '{output_prefix}'" if output_prefix else "📊 Output prefix: (none)")
    
    judge = LLMJudge(model_name="gpt-5.2", input_file=input_file, output_prefix=output_prefix, rate_limit_delay=1.5)
    
    # Run judging
    results = judge.run_judging()
    
    if not results:
        print("❌ Judging failed")
        return
    
    # Save results
    judge.save_results()
    
    print("\n" + "="*80)
    print("✅ LLM JUDGING COMPLETE!")
    print("="*80)
    print(f"\n📁 Output files:")
    print(f"   {LLM_JUDGE_REPORT}")
    print(f"   {LLM_JUDGE_SUMMARY}")
    print()


if __name__ == "__main__":
    main()
