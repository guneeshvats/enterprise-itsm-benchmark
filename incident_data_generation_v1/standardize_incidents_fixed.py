"""
Standardize incident records from extracted data.
- Reads extracted JSON files from each customer folder
- Fills/standardizes missing fields using LLM (category, subcategory, impact, urgency, priority, assignment_group)
- Keeps ALL original fields and adds standardized ones
- Saves standardized JSON files per customer folder
- Creates a master JSON with all standardized records
"""

import os
import json
import time
from typing import Dict, List, Any, Optional
from datetime import datetime
from tqdm import tqdm
from aide import AIDE

# Standard taxonomies for ITSM — comprehensive coverage of real-world categories
STANDARD_CATEGORIES = {
    'Software': [
        'Operating System', 'Application', 'Email', 'CRM', 'Database', 'Installation',
        'Licensing', 'Conferencing', 'Update/Patch', 'Browser', 'Productivity Suite',
        'ERP', 'Custom Application', 'Integration', 'Virtualization'
    ],
    'Hardware': [
        'Laptop', 'Desktop', 'Monitor', 'Printer', 'Peripheral', 'Phone', 'Server',
        'Storage', 'Physical Security', 'Docking Station', 'Mobile Device', 'Tablet',
        'Scanner', 'UPS/Power', 'Thin Client'
    ],
    'Network': [
        'VPN', 'WiFi', 'Performance', 'Infrastructure', 'File Sharing', 'Server',
        'DNS', 'Firewall', 'Connectivity', 'Load Balancer', 'Proxy', 'WAN/LAN',
        'Switch/Router', 'Bandwidth', 'SSL/Certificate'
    ],
    'Database': [
        'Connectivity', 'Performance', 'Data Integrity', 'Backup/Recovery',
        'Configuration', 'Replication', 'Migration', 'Corruption', 'Capacity'
    ],
    'Cloud': [
        'AWS', 'Azure', 'GCP', 'SaaS Application', 'Cloud Storage', 'Cloud Compute',
        'Cloud Networking', 'Cloud Security', 'Container/Kubernetes', 'Serverless',
        'Cloud Migration', 'Multi-Cloud'
    ],
    'Identity/Access Management': [
        'Active Directory', 'SSO', 'MFA', 'Account Lockout', 'Password Reset',
        'Permission/Role', 'LDAP', 'OAuth/SAML', 'Certificate Management',
        'Privileged Access', 'Group Policy'
    ],
    'Telephony/VoIP': [
        'Desk Phone', 'Softphone', 'VoIP', 'Conference Bridge', 'Call Quality',
        'Voicemail', 'Call Routing', 'SIP/PBX', 'Teams/Zoom Calling'
    ],
    'Backup/Recovery': [
        'Backup Failure', 'Data Recovery', 'Disaster Recovery', 'Snapshot',
        'Tape/Archive', 'Replication Failure', 'RPO/RTO Breach'
    ],
    'Printing': [
        'Network Printer', 'Local Printer', 'Print Queue', 'Print Driver',
        'Scanner', 'Multi-Function Device', 'Print Server'
    ],
    'Mobile Device Management': [
        'MDM Enrollment', 'App Deployment', 'Device Policy', 'Remote Wipe',
        'BYOD', 'Corporate Device', 'Mobile Email'
    ],
    'Inquiry/Help': [
        'General', 'Email Setup', 'Password Reset', 'How-To', 'Training',
        'Account Setup', 'Onboarding', 'Offboarding', 'Status Inquiry'
    ],
    'Request': [
        'Access Request', 'Hardware Request', 'Software Request', 'Service Request',
        'Information', 'Change Request', 'New Account', 'License Request',
        'Equipment Return', 'Data Request'
    ],
    'Security': [
        'Access Violation', 'Malware', 'Phishing', 'Data Breach', 'Policy Violation',
        'Vulnerability', 'Ransomware', 'Intrusion Detection', 'DLP Alert',
        'Suspicious Activity', 'Compliance', 'Encryption'
    ],
    'Service Disruption': [
        'Outage', 'Degradation', 'Scheduled Maintenance', 'Capacity Issue',
        'Service Unavailable', 'Partial Outage', 'Performance Degradation'
    ]
}

STANDARD_GROUPS = [
    'Service Desk', 'Desktop Support', 'Hardware Support', 'Network Operations',
    'Email Support', 'Database Administration', 'SAP Support', 'CRM Support',
    'Web Services', 'Application Support', 'Security Operations', 'Server Operations',
    'DevOps Team', 'Unified Communications', 'File Services', 'Asset Management',
    'Facilities', 'Cloud Operations', 'Identity Management', 'Telecom Team',
    'Backup/Recovery Team', 'Print Services', 'Mobile Device Management',
    'Infrastructure Engineering', 'Platform Engineering', 'Release Management',
    'Change Management', 'Incident Management', 'Problem Management',
    'End User Computing', 'Data Center Operations', 'Storage Team',
    'Virtualization Team', 'Compliance Team', 'Information Security'
]

# Paths configuration - use dynamic paths relative to script location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)  # Parent of data_generation folder

# Look for extracted_data folder - try multiple possible locations
if os.path.exists(os.path.join(BASE_DIR, "extracted_data")):
    # If extracted_data is at parent level (incident_data_generation/extracted_data)
    EXTRACTED_DATA_DIR = os.path.join(BASE_DIR, "extracted_data")
    STANDARDIZED_DIR = os.path.join(BASE_DIR, "standardized_data")
else:
    # Otherwise look in the script directory
    EXTRACTED_DATA_DIR = os.path.join(SCRIPT_DIR, "extracted_data")
    STANDARDIZED_DIR = os.path.join(SCRIPT_DIR, "standardized_data")

MASTER_FILE = os.path.join(STANDARDIZED_DIR, "all_standardized_incidents.json")

print(f"\n🔧 Path Configuration:")
print(f"   Script directory: {SCRIPT_DIR}")
print(f"   Looking for extracted data in: {EXTRACTED_DATA_DIR}/<customer>/extracted_incidents.json")
print(f"   Will save standardized data to: {STANDARDIZED_DIR}")

# Create output directory
try:
    os.makedirs(STANDARDIZED_DIR, exist_ok=True)
    print(f"✅ Output directory ready: {STANDARDIZED_DIR}")
except PermissionError as e:
    print(f"❌ Permission Error: Cannot create directory {STANDARDIZED_DIR}")
    print(f"   Error: {e}")
    print(f"   Please check your permissions or run from a different location.")
    exit(1)

# List of all customers to process
CUSTOMERS = [
    'aeiprod', 'am', 'anaplan', 'arnalldev', 'cfaprod', 'cookg', 'foca',
    'irm', 'nvidia', 'nyiso', 'patterson', 'pure', 'puresandbox', 'radian',
    'sdzwa', 'tdwilliamsontest', 'vallen', 'victra', 'zoominfo'
]


class IncidentStandardizer:
    """Standardize incident fields using LLM."""
    
    def __init__(self, model_name: str = "gpt-5.2", rate_limit_delay: float = 0.5, max_retries: int = 3):
        """
        Initialize the standardizer.
        
        Args:
            model_name: Model to use (e.g., "gpt-5.2", "GPT-4.1", "Claude 3.5 Sonnet 20241022 v2")
            rate_limit_delay: Delay in seconds between API calls (default: 0.5)
            max_retries: Maximum number of retries for failed API calls (default: 3)
        """
        self.model_name = model_name
        self.rate_limit_delay = rate_limit_delay
        self.max_retries = max_retries
        self.aide = AIDE()
        self.stats = {
            'total_records': 0,
            'successfully_standardized': 0,
            'failed_standardization': 0,
            'already_complete': 0,
            'api_errors': 0,
            'retries': 0
        }
    
    def read_extracted_incidents(self, customer_name: str) -> List[Dict]:
        """Read extracted incidents from a customer's JSON file."""
        json_file = os.path.join(EXTRACTED_DATA_DIR, customer_name, 'extracted_incidents.json')
        
        if not os.path.exists(json_file):
            print(f"⚠️  No data found for {customer_name} at {json_file}")
            return []
        
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                records = data.get('records', [])
                print(f"  ✅ Found {len(records)} records for {customer_name}")
                return records
        except Exception as e:
            print(f"❌ Error reading file for {customer_name}: {str(e)}")
            return []
    
    def create_standardization_prompt(self, incident: Dict) -> List[Dict]:
        """
        Create the messages payload for AIDE's call_llm() with field standardization.
        """
        system_message = """You are an expert ITSM (IT Service Management) incident classifier and field standardizer.

Your task is to analyze an incident record and standardize/fill the following fields:
- category (high-level category)
- subcategory (specific subcategory that matches the category)
- impact (1-High, 2-Medium, 3-Low)
- urgency (1-High, 2-Medium, 3-Low)
- priority (P1-Critical through P5-Planning)
- assignment_group (standardized support group name)

**CRITICAL RULES:**
1. If a field already has a reasonable value, keep it or map it to the closest standard value
2. If a field is missing or unclear, infer it from the incident description and other context
3. Return ONLY a valid JSON object with these exact fields
4. Do NOT add markdown formatting, code blocks, or extra text
5. Ensure subcategory matches the chosen category

**STANDARD CATEGORIES & SUBCATEGORIES:**
{standard_categories}

**STANDARD ASSIGNMENT GROUPS:**
{standard_groups}

**IMPACT SCALE (scope of effect):**
- 1-High: Enterprise-wide or multiple departments affected
- 2-Medium: Single department or group affected  
- 3-Low: Single user affected

**URGENCY SCALE (speed needed):**
- 1-High: Business-critical, no workaround available
- 2-Medium: Significant impact but workaround exists
- 3-Low: Minimal effect, can wait for resolution

**PRIORITY MATRIX (Impact × Urgency):**
```
        Urgency:    1-High      2-Medium    3-Low
Impact:
1-High             P1 (1)      P2 (2)      P3 (3)
2-Medium           P2 (2)      P3 (3)      P4 (4)
3-Low              P3 (3)      P4 (4)      P5 (5)
```

**PRIORITY DEFINITIONS:**
- P1-Critical: Severe business impact, immediate action required
- P2-High: Significant impact on business unit
- P3-Moderate: Limited impact, needs attention
- P4-Low: Minor disruption, can be scheduled
- P5-Planning: No immediate impact, future consideration

**OUTPUT FORMAT (return ONLY this JSON, nothing else):**
{{
    "category": "one of the standard categories",
    "subcategory": "matching subcategory from that category",
    "impact": "1-High" or "2-Medium" or "3-Low",
    "urgency": "1-High" or "2-Medium" or "3-Low",
    "priority": "P1-Critical (1)" or "P2-High (2)" or "P3-Moderate (3)" or "P4-Low (4)" or "P5-Planning (5)",
    "assignment_group": "one of the standard groups",
    "reasoning": "brief explanation of your classification decisions"
}}
"""
        
        # Format the system message with our standards
        system_message = system_message.format(
            standard_categories=json.dumps(STANDARD_CATEGORIES, indent=2),
            standard_groups=json.dumps(STANDARD_GROUPS, indent=2)
        )
        
        # Create user message with incident data
        user_message = f"""Analyze this incident record and return standardized field values:

**INCIDENT DATA:**
{json.dumps(incident, indent=2, ensure_ascii=False)}

Return ONLY the JSON object with standardized fields."""
        
        return [
            {"role": "system", "content": [{"type": "text", "text": system_message}]},
            {"role": "user", "content": [{"type": "text", "text": user_message}]}
        ]
    
    def standardize_incident(self, incident: Dict) -> Dict:
        """
        Standardize an incident's fields using LLM and merge with original record.
        Keeps ALL original fields and adds/updates standardized fields.
        Includes retry logic with exponential backoff.
        """
        try:
            # Check if already has all required fields with reasonable values
            required_fields = ['category', 'subcategory', 'impact', 'urgency', 'priority', 'assignment_group']
            
            # Check in the correct location (nested incident_data or root)
            if 'incident_data' in incident and isinstance(incident['incident_data'], dict):
                has_all = all(incident['incident_data'].get(field) for field in required_fields)
            else:
                has_all = all(incident.get(field) for field in required_fields)
            
            if has_all:
                # Already complete, just add metadata
                self.stats['already_complete'] += 1
                merged_record = incident.copy()
                
                # Add metadata in the correct location
                if 'incident_data' in merged_record and isinstance(merged_record['incident_data'], dict):
                    merged_record['incident_data']['standardization_status'] = 'already_complete'
                    merged_record['incident_data']['standardization_date'] = datetime.now().isoformat()
                else:
                    merged_record['standardization_status'] = 'already_complete'
                    merged_record['standardization_date'] = datetime.now().isoformat()
                
                return merged_record
            
            # Create prompt
            messages = self.create_standardization_prompt(incident)
            
            # Retry logic with exponential backoff
            content = None
            last_error = None
            
            for attempt in range(self.max_retries):
                try:
                    # Add rate limiting delay (except for first attempt)
                    if attempt > 0:
                        wait_time = self.rate_limit_delay * (2 ** attempt)  # Exponential backoff
                        time.sleep(wait_time)
                        self.stats['retries'] += 1
                    
                    # Call AIDE's LLM
                    response = self.aide.call_llm(
                        model=self.model_name,
                        payload={
                            "messages": messages,
                            "temperature": 0.1,
                            "max_completion_tokens": 1000
                        }
                    )
                    
                    # Extract content from response
                    content = self._extract_content_from_response(response)
                    
                    if content:
                        break  # Success! Exit retry loop
                    else:
                        last_error = "Empty response from LLM"
                        if attempt < self.max_retries - 1:
                            continue  # Try again
                        else:
                            raise ValueError(last_error)
                
                except Exception as e:
                    last_error = str(e)
                    self.stats['api_errors'] += 1
                    if attempt < self.max_retries - 1:
                        # Not the last attempt, continue to retry
                        continue
                    else:
                        # Last attempt failed, raise the error
                        raise
            
            # Add small delay between successful calls to avoid rate limiting
            time.sleep(self.rate_limit_delay)
            
            if not content:
                raise ValueError(last_error or "Empty response from LLM")
            
            # Parse JSON response
            content = content.strip()
            
            # Remove markdown code blocks if present
            if content.startswith('```'):
                content = content.split('```')[1]
                if content.startswith('json'):
                    content = content[4:]
                content = content.strip()
            
            standardized_fields = json.loads(content)
            
            # Validate that we got the expected fields
            if not isinstance(standardized_fields, dict):
                raise ValueError(f"Expected dict, got {type(standardized_fields)}")
            
            # Create merged record with ALL original fields (deep copy to preserve everything)
            merged_record = incident.copy()
            
            # Check if we have nested incident_data structure
            if 'incident_data' in merged_record and isinstance(merged_record['incident_data'], dict):
                # Update fields INSIDE incident_data where all the fields are
                for field in required_fields:
                    if field in standardized_fields and standardized_fields[field]:
                        merged_record['incident_data'][field] = standardized_fields[field]
                
                # Add metadata fields to incident_data
                merged_record['incident_data']['standardization_status'] = 'success'
                merged_record['incident_data']['standardization_date'] = datetime.now().isoformat()
                merged_record['incident_data']['standardization_reasoning'] = standardized_fields.get('reasoning', '')
                merged_record['incident_data']['standardization_model'] = self.model_name
            else:
                # Flat structure - update at root level
                for field in required_fields:
                    if field in standardized_fields and standardized_fields[field]:
                        merged_record[field] = standardized_fields[field]
                
                # Add metadata fields at root level
                merged_record['standardization_status'] = 'success'
                merged_record['standardization_date'] = datetime.now().isoformat()
                merged_record['standardization_reasoning'] = standardized_fields.get('reasoning', '')
                merged_record['standardization_model'] = self.model_name
            
            # Verify structure is preserved
            if 'incident_data' in merged_record:
                incident_data_fields = len(merged_record['incident_data'].keys())
                # Should have all original fields + new standardization fields
                if incident_data_fields < 30:  # Sanity check
                    print(f"\n⚠️ WARNING: incident_data seems incomplete! Only {incident_data_fields} fields")
            
            self.stats['successfully_standardized'] += 1
            return merged_record
            
        except Exception as e:
            print(f"⚠️  Error standardizing incident: {str(e)}")
            self.stats['failed_standardization'] += 1
            
            # Return original record with error metadata
            merged_record = incident.copy()
            
            # Add error metadata in the correct location
            if 'incident_data' in merged_record and isinstance(merged_record['incident_data'], dict):
                merged_record['incident_data']['standardization_status'] = 'failed'
                merged_record['incident_data']['standardization_error'] = str(e)
                merged_record['incident_data']['standardization_date'] = datetime.now().isoformat()
            else:
                merged_record['standardization_status'] = 'failed'
                merged_record['standardization_error'] = str(e)
                merged_record['standardization_date'] = datetime.now().isoformat()
            
            return merged_record
    
    def _extract_content_from_response(self, response: Any) -> Optional[str]:
        """
        Extract content from AIDE LLM response (handles various response formats).
        Based on the pattern from llm_extractor_final.py
        """
        content = None
        
        # If response is a string, try to parse it as JSON first
        if isinstance(response, str):
            try:
                response = json.loads(response)
            except json.JSONDecodeError:
                return response  # Return as-is if not JSON
        
        # If response is a dict, extract content
        if isinstance(response, dict):
            # Try to extract from choices array (OpenAI format)
            if 'choices' in response:
                choices = response.get('choices', [])
                if isinstance(choices, list) and len(choices) > 0:
                    first_choice = choices[0]
                    if isinstance(first_choice, dict):
                        # Try message.content
                        if 'message' in first_choice:
                            message = first_choice['message']
                            if isinstance(message, dict):
                                content = message.get('content')
                        # Try text field
                        elif 'text' in first_choice:
                            content = first_choice['text']
            
            # Try direct content field
            if not content and 'content' in response:
                content = response['content']
            
            # Try text field
            if not content and 'text' in response:
                content = response['text']
            
            # Try message.content at root level
            if not content and 'message' in response:
                msg = response['message']
                if isinstance(msg, dict):
                    content = msg.get('content')
        
        elif isinstance(response, str):
            content = response
        
        return content.strip() if content else None
    
    def process_customer(self, customer_name: str) -> List[Dict]:
        """Process all incidents for a customer."""
        print(f"\n{'='*70}")
        print(f"Processing {customer_name}")
        print(f"{'='*70}")
        
        # Read extracted incidents
        incidents = self.read_extracted_incidents(customer_name)
        if not incidents:
            return []
        
        self.stats['total_records'] += len(incidents)
        
        # Standardize each incident with progress bar
        standardized = []
        print(f"\n📊 Standardizing {len(incidents)} incidents for {customer_name}...")
        
        # Debug: Show field count for first incident
        if incidents:
            first_incident = incidents[0]
            print(f"   🔍 Input: First incident has {len(first_incident.keys())} fields")
            print(f"   🔑 Sample fields: {list(first_incident.keys())[:10]}...")
        
        for idx, incident in enumerate(tqdm(incidents, desc=f"  {customer_name}", unit="incident")):
            std_incident = self.standardize_incident(incident)
            standardized.append(std_incident)
            
            # Debug: Show field count for first processed incident
            if idx == 0:
                print(f"   ✅ Output: First standardized incident has {len(std_incident.keys())} fields")
                print(f"   🔑 Sample fields: {list(std_incident.keys())[:10]}...")
        
        # Save customer's standardized records
        self.save_standardized_records(customer_name, standardized)
        
        return standardized
    
    def save_standardized_records(self, customer_name: str, records: List[Dict]) -> None:
        """Save standardized records for a customer."""
        # Create customer output directory
        customer_dir = os.path.join(STANDARDIZED_DIR, customer_name)
        os.makedirs(customer_dir, exist_ok=True)
        
        # Save to customer's standardized file
        output_file = os.path.join(customer_dir, 'standardized_incidents.json')
        
        output_data = {
            'customer': customer_name,
            'standardization_date': datetime.now().isoformat(),
            'model_used': self.model_name,
            'total_records': len(records),
            'records': records
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ Saved {len(records)} standardized records to {output_file}")
    
    def create_master_file(self, all_incidents: List[Dict]) -> None:
        """Create a master JSON file with all standardized incidents."""
        master_data = {
            'creation_date': datetime.now().isoformat(),
            'model_used': self.model_name,
            'total_records': len(all_incidents),
            'statistics': self.stats,
            'records': all_incidents
        }
        
        with open(MASTER_FILE, 'w', encoding='utf-8') as f:
            json.dump(master_data, f, indent=2, ensure_ascii=False)
        
        file_size_mb = os.path.getsize(MASTER_FILE) / (1024 * 1024)
        print(f"\n✨ Created master file: {MASTER_FILE}")
        print(f"📊 File size: {file_size_mb:.2f} MB")
        print(f"📈 Total records: {len(all_incidents)}")


def main():
    """Main standardization process."""
    print("\n" + "="*70)
    print("INCIDENT FIELD STANDARDIZATION")
    print("="*70)
    
    # Configuration
    MODEL_NAME = "gpt-5.2"  # Recommended: "gpt-5.2" for highest quality standardization
    RATE_LIMIT_DELAY = 0.5  # Delay between API calls in seconds
    MAX_RETRIES = 3  # Maximum retry attempts for failed calls
    
    print(f"\n🔧 Configuration:")
    print(f"   Model: {MODEL_NAME}")
    print(f"   Rate limit delay: {RATE_LIMIT_DELAY}s between calls")
    print(f"   Max retries: {MAX_RETRIES} attempts per record")
    print(f"   Input directory: {EXTRACTED_DATA_DIR}")
    print(f"   Output directory: {STANDARDIZED_DIR}")
    
    # Check which customers have data
    valid_customers = []
    print(f"\n🔍 Checking data for {len(CUSTOMERS)} customers:")
    
    for customer in CUSTOMERS:
        data_file = os.path.join(EXTRACTED_DATA_DIR, customer, 'extracted_incidents.json')
        if os.path.exists(data_file):
            print(f"  ✅ {customer} - Found data")
            valid_customers.append(customer)
        else:
            print(f"  ❌ {customer} - No data found")
    
    if not valid_customers:
        print("\n❌ No customers have extracted data! Run extraction first.")
        return
    
    print(f"\n📂 Will process {len(valid_customers)} customers with data")
    
    # Initialize standardizer
    standardizer = IncidentStandardizer(
        model_name=MODEL_NAME,
        rate_limit_delay=RATE_LIMIT_DELAY,
        max_retries=MAX_RETRIES
    )
    all_incidents = []
    
    # Process each valid customer
    for customer in valid_customers:
        standardized = standardizer.process_customer(customer)
        if standardized:
            all_incidents.extend(standardized)
    
    if not all_incidents:
        print("\n❌ No incidents found in any customer data!")
        return
    
    # Create master file
    standardizer.create_master_file(all_incidents)
    
    # Print final statistics
    print("\n" + "="*70)
    print("🎉 STANDARDIZATION COMPLETE!")
    print("="*70)
    print(f"📊 Statistics:")
    print(f"   Total records processed: {standardizer.stats['total_records']}")
    print(f"   Successfully standardized: {standardizer.stats['successfully_standardized']}")
    print(f"   Already complete: {standardizer.stats['already_complete']}")
    print(f"   Failed: {standardizer.stats['failed_standardization']}")
    print(f"   API errors encountered: {standardizer.stats['api_errors']}")
    print(f"   Retry attempts made: {standardizer.stats['retries']}")
    
    # Calculate success rate
    total_attempted = standardizer.stats['successfully_standardized'] + standardizer.stats['failed_standardization']
    if total_attempted > 0:
        success_rate = (standardizer.stats['successfully_standardized'] / total_attempted) * 100
        print(f"   Success rate: {success_rate:.1f}%")
    
    print(f"\n📁 Output locations:")
    print(f"   Per-customer files: {STANDARDIZED_DIR}/<customer>/standardized_incidents.json")
    print(f"   Master file: {MASTER_FILE}")
    
    if standardizer.stats['failed_standardization'] > 0:
        print(f"\n⚠️  Note: {standardizer.stats['failed_standardization']} records failed standardization.")
        print(f"   These are saved with 'standardization_status': 'failed' in the output files.")
        print(f"   You can filter and retry them later if needed.")
    
    print("\n✅ Ready for next step: Clustering by Category + Subcategory + Priority")


if __name__ == "__main__":
    main()
