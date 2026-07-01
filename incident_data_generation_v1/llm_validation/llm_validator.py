"""
LLM Validator for Synthetic ITSM Incident Data
==============================================

Uses GPT-4, Gemini Pro, and Claude Opus to validate:
- Realism of incident descriptions
- Field consistency
- ServiceNow compliance
- Overall data quality

Author: Guneesh
Date: February 2026
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
import os

# LLM API imports
try:
    import openai
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
    print("⚠ OpenAI not installed. Run: pip install openai")

try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False
    print("⚠ Anthropic not installed. Run: pip install anthropic")

try:
    import google.generativeai as genai
    HAS_GOOGLE = True
except ImportError:
    HAS_GOOGLE = False
    print("⚠ Google AI not installed. Run: pip install google-generativeai")


class LLMIncidentValidator:
    """
    Validates synthetic incident data using multiple LLMs
    """
    
    def __init__(self, 
                 servicenow_reference_file: str,
                 openai_api_key: Optional[str] = None,
                 anthropic_api_key: Optional[str] = None,
                 google_api_key: Optional[str] = None):
        """
        Initialize validator with API keys
        
        Args:
            servicenow_reference_file: Path to ServiceNow reference markdown
            openai_api_key: OpenAI API key (or set OPENAI_API_KEY env var)
            anthropic_api_key: Anthropic API key (or set ANTHROPIC_API_KEY env var)
            google_api_key: Google API key (or set GOOGLE_API_KEY env var)
        """
        # Load ServiceNow reference
        with open(servicenow_reference_file, 'r') as f:
            self.servicenow_reference = f.read()
        print(f"✓ Loaded ServiceNow reference from {servicenow_reference_file}")
        
        # Setup API clients
        self.setup_api_clients(openai_api_key, anthropic_api_key, google_api_key)
    
    def setup_api_clients(self, openai_key, anthropic_key, google_key):
        """Setup API clients for each LLM"""
        
        # OpenAI
        if HAS_OPENAI:
            openai.api_key = openai_key or os.getenv('OPENAI_API_KEY')
            if openai.api_key:
                self.has_gpt4 = True
                print("✓ OpenAI (GPT-4) configured")
            else:
                self.has_gpt4 = False
                print("⚠ OpenAI API key not found")
        else:
            self.has_gpt4 = False
        
        # Anthropic
        if HAS_ANTHROPIC:
            key = anthropic_key or os.getenv('ANTHROPIC_API_KEY')
            if key:
                self.anthropic_client = anthropic.Anthropic(api_key=key)
                self.has_claude = True
                print("✓ Anthropic (Claude Opus) configured")
            else:
                self.has_claude = False
                print("⚠ Anthropic API key not found")
        else:
            self.has_claude = False
        
        # Google
        if HAS_GOOGLE:
            key = google_key or os.getenv('GOOGLE_API_KEY')
            if key:
                genai.configure(api_key=key)
                self.gemini_model = genai.GenerativeModel('gemini-pro')
                self.has_gemini = True
                print("✓ Google AI (Gemini Pro) configured")
            else:
                self.has_gemini = False
                print("⚠ Google API key not found")
        else:
            self.has_gemini = False
    
    def validate_with_gpt4(self, incident: Dict) -> Dict:
        """Validate incident using GPT-4"""
        if not self.has_gpt4:
            return {"error": "GPT-4 not available"}
        
        prompt = self._build_realism_prompt(incident)
        
        try:
            response = openai.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "You are a ServiceNow ITSM expert evaluating synthetic incident data quality."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                response_format={"type": "json_object"}
            )
            
            result = json.loads(response.choices[0].message.content)
            result['model'] = 'GPT-4o'
            result['timestamp'] = datetime.now().isoformat()
            return result
            
        except Exception as e:
            print(f"  ✗ GPT-4 error: {e}")
            return {"error": str(e), "model": "GPT-4o"}
    
    def validate_with_claude(self, incident: Dict) -> Dict:
        """Validate incident using Claude Opus"""
        if not self.has_claude:
            return {"error": "Claude not available"}
        
        prompt = self._build_realism_prompt(incident)
        
        try:
            message = self.anthropic_client.messages.create(
                model="claude-opus-4-20250514",
                max_tokens=2000,
                temperature=0.3,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            
            # Parse JSON from response
            response_text = message.content[0].text
            
            # Remove markdown json fences if present
            if response_text.strip().startswith('```'):
                response_text = response_text.split('```')[1]
                if response_text.startswith('json'):
                    response_text = response_text[4:]
            
            result = json.loads(response_text.strip())
            result['model'] = 'Claude Opus 4'
            result['timestamp'] = datetime.now().isoformat()
            return result
            
        except Exception as e:
            print(f"  ✗ Claude error: {e}")
            return {"error": str(e), "model": "Claude Opus 4"}
    
    def validate_with_gemini(self, incident: Dict) -> Dict:
        """Validate incident using Gemini Pro"""
        if not self.has_gemini:
            return {"error": "Gemini not available"}
        
        prompt = self._build_realism_prompt(incident)
        
        try:
            response = self.gemini_model.generate_content(
                prompt,
                generation_config={
                    'temperature': 0.3,
                    'max_output_tokens': 2000
                }
            )
            
            # Parse JSON from response
            response_text = response.text
            
            # Remove markdown json fences if present
            if response_text.strip().startswith('```'):
                response_text = response_text.split('```')[1]
                if response_text.startswith('json'):
                    response_text = response_text[4:]
            
            result = json.loads(response_text.strip())
            result['model'] = 'Gemini Pro'
            result['timestamp'] = datetime.now().isoformat()
            return result
            
        except Exception as e:
            print(f"  ✗ Gemini error: {e}")
            return {"error": str(e), "model": "Gemini Pro"}
    
    def _build_realism_prompt(self, incident: Dict) -> str:
        """Build comprehensive validation prompt"""
        
        # Extract key fields for display
        inc_summary = {
            "incident_id": incident.get("incident_id"),
            "short_description": incident.get("short_description"),
            "detailed_description": incident.get("detailed_description"),
            "priority": incident.get("priority"),
            "urgency": incident.get("urgency"),
            "impact": incident.get("impact"),
            "category": incident.get("category"),
            "subcategory": incident.get("subcategory"),
            "assignment_group": incident.get("assignment_group"),
            "state": incident.get("state"),
            "resolution_time_hours": incident.get("resolution_time_hours"),
            "sla_breach": incident.get("sla_breach")
        }
        
        prompt = f"""You are a ServiceNow ITSM expert evaluating synthetic incident data quality.

CONTEXT:
- ServiceNow is an enterprise IT Service Management platform
- Incidents are IT issues reported by users (employees)
- Real incidents range from simple (password resets) to critical (production outages)
- This is synthetic data created for benchmarking LLM performance on incident triage

SERVICENOW OFFICIAL STANDARDS:
{self.servicenow_reference[:3000]}

INCIDENT TO EVALUATE:
{json.dumps(inc_summary, indent=2)}

EVALUATION TASK:
Evaluate this incident across 4 dimensions:

1. REALISM (Score 1-10)
   - Does the description sound like a real user wrote it?
   - Are error messages plausible?
   - Does urgency/severity match the problem description?
   - Are contextual details natural?
   - Overall: Could this be a real incident?
   
   Rating Guide:
   9-10: Indistinguishable from real incident
   7-8: Realistic with minor issues
   5-6: Somewhat realistic but noticeable problems
   3-4: Clearly synthetic/unrealistic
   1-2: Completely unrealistic

2. CONSISTENCY CHECK
   Check these relationships (Pass/Fail each):
   a) Priority calculation: Given urgency={incident.get('urgency')} and impact={incident.get('impact')}, 
      is priority={incident.get('priority')} correct per ServiceNow matrix?
   b) Category-Subcategory: Is "{incident.get('subcategory')}" valid under "{incident.get('category')}"?
   c) Category-Assignment: Does "{incident.get('assignment_group')}" make sense for "{incident.get('category')}"?
   d) Priority-Resolution Time: Is {incident.get('resolution_time_hours')}h realistic for {incident.get('priority')}?
   e) Description-Category: Does the problem described match category "{incident.get('category')}"?

3. COMPLETENESS
   - Are all required ServiceNow fields present?
   - Is any field improperly formatted or empty?

4. SERVICENOW COMPLIANCE
   - Does priority follow official lookup matrix?
   - Is category from base system or reasonable custom addition?
   - Is state valid (New/In Progress/On Hold/Resolved/Closed)?

CRITICAL: You must respond with ONLY a valid JSON object, no markdown fences or preamble.

Provide your evaluation in this EXACT JSON format:
{{
  "realism_score": <1-10 integer>,
  "realism_explanation": "<brief explanation of score>",
  "strengths": ["<strength 1>", "<strength 2>"],
  "weaknesses": ["<weakness 1>", "<weakness 2>"],
  
  "consistency_checks": {{
    "priority_calculation": {{"pass": true/false, "issue": "<explanation if fail>"}},
    "category_subcategory": {{"pass": true/false, "issue": ""}},
    "category_assignment": {{"pass": true/false, "issue": ""}},
    "priority_resolution_time": {{"pass": true/false, "issue": ""}},
    "description_category": {{"pass": true/false, "issue": ""}}
  }},
  
  "completeness_pass": true/false,
  "servicenow_compliant": true/false,
  
  "overall_assessment": "<one sentence summary>",
  "recommendation": "<how to improve if score < 8>"
}}

Remember: Respond with ONLY the JSON object, nothing else."""
        
        return prompt
    
    def validate_all_incidents(self, 
                               incidents: List[Dict],
                               use_gpt4: bool = True,
                               use_claude: bool = True,
                               use_gemini: bool = True,
                               delay_between_calls: float = 1.0) -> Dict:
        """
        Validate all incidents with selected models
        
        Args:
            incidents: List of incidents to validate
            use_gpt4: Whether to use GPT-4
            use_claude: Whether to use Claude
            use_gemini: Whether to use Gemini
            delay_between_calls: Seconds to wait between API calls
            
        Returns:
            Dictionary with all validation results
        """
        results = {
            'incidents_evaluated': len(incidents),
            'evaluation_date': datetime.now().isoformat(),
            'models_used': [],
            'validations': []
        }
        
        # Determine which models to use
        models_to_use = []
        if use_gpt4 and self.has_gpt4:
            models_to_use.append('gpt4')
            results['models_used'].append('GPT-4o')
        if use_claude and self.has_claude:
            models_to_use.append('claude')
            results['models_used'].append('Claude Opus 4')
        if use_gemini and self.has_gemini:
            models_to_use.append('gemini')
            results['models_used'].append('Gemini Pro')
        
        if not models_to_use:
            print("❌ No LLM APIs available! Configure at least one API key.")
            return results
        
        print(f"\n{'='*70}")
        print(f"VALIDATING {len(incidents)} INCIDENTS")
        print(f"Models: {', '.join(results['models_used'])}")
        print(f"{'='*70}\n")
        
        total_calls = len(incidents) * len(models_to_use)
        current_call = 0
        
        for i, incident in enumerate(incidents, 1):
            incident_id = incident.get('incident_id', f'INC-{i}')
            priority = incident.get('priority', 'Unknown')
            
            print(f"\n[{i}/{len(incidents)}] Validating {incident_id} ({priority})...")
            
            incident_results = {
                'incident_id': incident_id,
                'priority': priority,
                'category': incident.get('category'),
                'evaluations': {}
            }
            
            # Validate with each model
            if 'gpt4' in models_to_use:
                current_call += 1
                print(f"  [{current_call}/{total_calls}] GPT-4...", end=" ", flush=True)
                result = self.validate_with_gpt4(incident)
                incident_results['evaluations']['gpt4'] = result
                print(f"Score: {result.get('realism_score', 'N/A')}/10" if 'error' not in result else "ERROR")
                time.sleep(delay_between_calls)
            
            if 'claude' in models_to_use:
                current_call += 1
                print(f"  [{current_call}/{total_calls}] Claude...", end=" ", flush=True)
                result = self.validate_with_claude(incident)
                incident_results['evaluations']['claude'] = result
                print(f"Score: {result.get('realism_score', 'N/A')}/10" if 'error' not in result else "ERROR")
                time.sleep(delay_between_calls)
            
            if 'gemini' in models_to_use:
                current_call += 1
                print(f"  [{current_call}/{total_calls}] Gemini...", end=" ", flush=True)
                result = self.validate_with_gemini(incident)
                incident_results['evaluations']['gemini'] = result
                print(f"Score: {result.get('realism_score', 'N/A')}/10" if 'error' not in result else "ERROR")
                time.sleep(delay_between_calls)
            
            results['validations'].append(incident_results)
        
        print(f"\n{'='*70}")
        print(f"✓ VALIDATION COMPLETE - {len(incidents)} incidents evaluated")
        print(f"{'='*70}\n")
        
        return results
    
    def save_results(self, results: Dict, output_file: str):
        """Save validation results to JSON"""
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"✓ Saved validation results to {output_file}")


def main():
    """Main execution"""
    import sys
    
    # Check for sample file
    if len(sys.argv) > 1:
        sample_file = sys.argv[1]
    else:
        sample_file = 'validation_sample.json'
    
    if not Path(sample_file).exists():
        print(f"Error: {sample_file} not found!")
        print("Run sample_selector.py first to create validation sample")
        sys.exit(1)
    
    # Check for ServiceNow reference
    reference_file = 'SERVICENOW_ITSM_REFERENCE.md'
    if not Path(reference_file).exists():
        print(f"Error: {reference_file} not found!")
        sys.exit(1)
    
    # Load sample
    with open(sample_file, 'r') as f:
        sample = json.load(f)
    
    print(f"Loaded {len(sample)} incidents for validation")
    
    # Check API keys
    print("\nChecking API keys...")
    print("  OpenAI API Key:", "✓ Found" if os.getenv('OPENAI_API_KEY') else "✗ Not found (set OPENAI_API_KEY)")
    print("  Anthropic API Key:", "✓ Found" if os.getenv('ANTHROPIC_API_KEY') else "✗ Not found (set ANTHROPIC_API_KEY)")
    print("  Google API Key:", "✓ Found" if os.getenv('GOOGLE_API_KEY') else "✗ Not found (set GOOGLE_API_KEY)")
    
    # Initialize validator
    validator = LLMIncidentValidator(reference_file)
    
    # Run validation
    results = validator.validate_all_incidents(sample, delay_between_calls=1.0)
    
    # Save results
    validator.save_results(results, 'llm_validation_results.json')
    
    print("\nNext: Run results_aggregator.py to analyze validation results")


if __name__ == "__main__":
    main()
