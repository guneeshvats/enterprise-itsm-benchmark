"""
Phase 3: Synthetic Data Generation with PII Replacement
- Reads seed incidents from cluster files
- Uses LLM to generate synthetic incidents (1 per cluster)
- Strong prompts for PII replacement (names, emails, phones, IDs, locations)
- Saves final synthetic dataset
- Validation is handled in Phase 4 (later)
"""

import os
import json
import time
from typing import Dict, List, Any, Optional
from datetime import datetime
from tqdm import tqdm
from aide import AIDE

# Paths configuration
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)

# Look for standardized_data folder
if os.path.exists(os.path.join(BASE_DIR, "standardized_data")):
    STANDARDIZED_DIR = os.path.join(BASE_DIR, "standardized_data")
else:
    STANDARDIZED_DIR = os.path.join(SCRIPT_DIR, "standardized_data")

CLUSTERS_DIR = os.path.join(STANDARDIZED_DIR, "clusters")
SEED_INCIDENTS_DIR = os.path.join(CLUSTERS_DIR, "seed_incidents")
CLUSTER_SUMMARY_FILE = os.path.join(CLUSTERS_DIR, "cluster_summary.json")

SYNTHETIC_DIR = os.path.join(STANDARDIZED_DIR, "synthetic_data")
SYNTHETIC_OUTPUT_FILE = os.path.join(SYNTHETIC_DIR, "synthetic_incidents.json")
GENERATION_LOG_FILE = os.path.join(SYNTHETIC_DIR, "generation_log.json")

# Create output directory
os.makedirs(SYNTHETIC_DIR, exist_ok=True)


class SyntheticIncidentGenerator:
    """Generate synthetic incidents using LLM with strong PII replacement."""
    
    def __init__(self, model_name: str = "gpt-5.2", rate_limit_delay: float = 1.5, max_retries: int = 3,
                 records_per_cluster: int = 1, target_total: int = None):
        """
        Initialize the generator.
        
        Args:
            model_name: LLM model to use (recommended: "gpt-5.2", "GPT-4.1", or "Claude 3.7 Sonnet 20250219 v1")
            rate_limit_delay: Delay between API calls in seconds
            max_retries: Maximum retry attempts per generation
            records_per_cluster: Base number of synthetic records per cluster (default: 1)
            target_total: Target total records; overrides records_per_cluster with proportional scaling
        """
        self.model_name = model_name
        self.rate_limit_delay = rate_limit_delay
        self.max_retries = max_retries
        self.records_per_cluster = records_per_cluster
        self.target_total = target_total
        self.aide = AIDE()
        
        self.stats = {
            'total_clusters': 0,
            'total_generation_slots': 0,
            'successful_generations': 0,
            'failed_generations': 0,
            'api_errors': 0,
            'retries': 0
        }
    
    def load_cluster_summary(self) -> Dict:
        """Load cluster summary to get list of clusters ready for synthesis."""
        if not os.path.exists(CLUSTER_SUMMARY_FILE):
            print(f"❌ Cluster summary not found: {CLUSTER_SUMMARY_FILE}")
            print("   Please run cluster_incidents_v2.py first!")
            return None
        
        try:
            with open(CLUSTER_SUMMARY_FILE, 'r', encoding='utf-8') as f:
                summary = json.load(f)
                print(f"✅ Loaded cluster summary")
                print(f"   Total clusters: {summary['total_clusters']}")
                print(f"   Ready for synthesis: {len([c for c in summary['clusters_ready_for_synthesis'] if c['ready_for_synthesis']])}")
                return summary
        except Exception as e:
            print(f"❌ Error loading cluster summary: {str(e)}")
            return None
    
    def load_seed_incidents(self, cluster_file_path: str) -> List[Dict]:
        """Load seed incidents from a cluster file."""
        try:
            with open(cluster_file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data.get('seed_incidents', [])
        except Exception as e:
            print(f"❌ Error loading {cluster_file_path}: {str(e)}")
            return []
    
    def calculate_records_per_cluster(self, ready_clusters: List[Dict]) -> Dict[str, int]:
        """
        Calculate how many synthetic records to generate per cluster.
        If target_total is set, distributes proportionally by cluster seed count.
        Otherwise uses the fixed records_per_cluster value.
        
        Returns:
            Dict mapping cluster_id -> number of records to generate
        """
        if self.target_total and len(ready_clusters) > 0:
            # Proportional distribution based on seed count
            total_seeds = sum(c.get('seed_count', 1) for c in ready_clusters)
            records_map = {}
            allocated = 0
            
            for cluster in ready_clusters:
                cid = cluster['cluster_id']
                seed_count = cluster.get('seed_count', 1)
                # Proportional allocation with minimum of 1
                proportion = seed_count / total_seeds if total_seeds > 0 else 1 / len(ready_clusters)
                n_records = max(1, round(self.target_total * proportion))
                records_map[cid] = n_records
                allocated += n_records
            
            # Adjust to hit exact target (add/remove from largest clusters)
            diff = self.target_total - allocated
            sorted_clusters = sorted(records_map.items(), key=lambda x: x[1], reverse=True)
            idx = 0
            while diff != 0:
                cid = sorted_clusters[idx % len(sorted_clusters)][0]
                if diff > 0:
                    records_map[cid] += 1
                    diff -= 1
                elif diff < 0 and records_map[cid] > 1:
                    records_map[cid] -= 1
                    diff += 1
                idx += 1
                if idx > len(sorted_clusters) * 10:  # Safety: avoid infinite loop
                    break
            
            return records_map
        else:
            # Fixed number per cluster
            return {c['cluster_id']: self.records_per_cluster for c in ready_clusters}
    
    def create_synthetic_prompt(self, cluster_id: str, category: str, subcategory: str, 
                                priority: str, seed_incidents: List[Dict],
                                variation_index: int = 0, total_variations: int = 1) -> List[Dict]:
        """
        Create comprehensive prompt for synthetic incident generation with PII replacement.
        Includes detailed descriptions for all 43 ITSM incident fields.
        """
        
        system_message = """You are an expert ITSM (IT Service Management) synthetic data generator. Your task is to create production-quality synthetic incident records that are indistinguishable from real incidents but contain ZERO real PII or identifiable information.

**YOUR CRITICAL MISSION:**
Generate 1 NEW, completely synthetic incident that is similar in pattern to the provided examples but with:
1. ✅ A DIFFERENT technical scenario/problem (not a copy!)
2. ✅ ALL PII (Personally Identifiable Information) replaced with realistic dummy values
3. ✅ Complete, realistic field values
4. ✅ Maintains the same category, subcategory, and priority as examples
5. ✅ This is variation {variation_index+1} of {total_variations} — make it DISTINCTLY DIFFERENT from other variations

**MANDATORY PII REPLACEMENT RULES:**

All personally identifiable information and real organizational data MUST be replaced with realistic dummy values:

**NAMES AND IDENTITIES:**
- Names: Use "John Smith", "Jane Doe", "Robert Johnson", "Emily Davis", "Michael Wilson", "Sarah Brown", "David Miller", "Lisa Anderson"
- Employee IDs: Use "EMP001", "EMP002", "USER12345", "STF-00456"
- User IDs: Use "jsmith", "jdoe", "rjohnson" (generic patterns)
- NO real person names or identifiers

**CONTACT INFORMATION:**
- Emails: Use "user1@company.com", "john.smith@company.com", "support@techcorp.com", "it.help@enterprise.com"
- Phone Numbers: Use "+1-555-0100", "+1-555-0101", "555-1234", "(555) 123-4567" (555 prefix is reserved for fiction)
- NO real email addresses or phone numbers

**LOCATIONS AND FACILITIES:**
- Physical locations: Use "Building A - Floor 3", "Building B - Floor 5", "Remote Office", "Main Campus", "Data Center 1", "West Coast Office"
- Departments: Use "Finance Department", "HR Department", "Sales Division", "IT Department", "Operations Team"
- NO real building names, addresses, or specific geographic locations

**ORGANIZATIONAL DATA:**
- Company names: Use "ACME Corporation", "TechCorp Inc.", "Global Systems", "Enterprise Co.", "Digital Solutions LLC"
- Business services: Use "Email Service", "CRM Application", "File Sharing Platform", "Customer Portal"
- NO real company or client names

**TECHNICAL IDENTIFIERS:**
- IP Addresses: Use private ranges only: "192.168.1.100", "10.0.0.50", "172.16.0.25"
- Server names: Use "PROD-SRV-01", "DB-SERVER-02", "APP-HOST-03", "WEB-CLUSTER-01"
- Asset IDs: Use "AST-12345", "HW-00678", "SW-LIC-456"
- Configuration Items: Use generic patterns "EMAIL-SRV-PROD", "CRM-APP-01", "FILE-SHARE-SYS"
- NO real server names, IPs, or asset identifiers

**QUALITY REQUIREMENTS:**
- Create production-quality data indistinguishable from real incidents
- Use realistic error messages, symptoms, and technical details
- Include typical troubleshooting steps and resolution procedures
- Add plausible work notes, comments, and activity timeline
- Use appropriate IT/ITSM terminology and jargon
- Fill ALL fields with realistic values (even if null in seed examples)

**DIVERSITY REQUIREMENTS:**
- Create a COMPLETELY DIFFERENT technical scenario than the seed examples
- Vary the problem symptoms, error messages, and affected components
- Use different (dummy) people, locations, and organizational details
- Change the specific technical context while maintaining the cluster's category/priority

**COMPREHENSIVE FIELD DESCRIPTIONS:**

**CRITICAL: Fill ALL 43 fields with realistic values. Do NOT use null unless it is logically impossible for that specific incident scenario.**

For each field below, you MUST provide a realistic value:

**CORE DESCRIPTION FIELDS:**
- short_description: One-line summary of the issue (50-100 characters)
- detailed_description: Full problem description with symptoms, error messages, steps taken by user (200-500 words)

**CATEGORIZATION FIELDS:**
- category: Main category (from cluster: {category})
- subcategory: Specific subcategory (from cluster: {subcategory})
- priority: Priority level (from cluster: {priority})
- urgency: Time sensitivity ("1-High", "2-Medium", "3-Low", "4-Planning")
- impact: Business impact ("1-High", "2-Medium", "3-Low", "4-Minor")
- severity: Technical severity level ("1-Critical", "2-High", "3-Moderate", "4-Low") - always provide a value

**STATUS AND LIFECYCLE:**
- state: Current status (use "Resolved" or "Closed" for completed incidents)
- closure_code: How resolved ("Solved (Permanently)", "Solved (Workaround)", "Not Solved (Not Reproducible)", etc.)

**ASSIGNMENT AND OWNERSHIP:**
- assignment_group: Support team assigned (e.g., "Application Support", "Network Operations", "Desktop Support")
- assigned_to: Technician name (DUMMY: "John Smith", "Jane Doe", etc.)
- resolved_by: Who fixed it (DUMMY name)
- opened_by: Who created ticket (DUMMY name)

**AFFECTED PARTIES:**
- affected_user: End user experiencing issue (DUMMY name)
- contact_type: How reported ("Email", "Phone", "Self-Service", "Walk-in", "Chat")

**LOCATION AND ORGANIZATION:**
- location: Physical or remote location (DUMMY: "Building A - Floor 3", "Remote Office")
- department: User's department (DUMMY: "Finance Department", "IT Department")

**TECHNICAL DETAILS:**
- affected_ci: Configuration Item affected (DUMMY: "PROD-SRV-01", "EMAIL-APP-02")
- affected_ci_id: Asset ID (DUMMY: "AST-12345", "CI-00678")
- business_service: Business service impacted ("Email Service", "CRM Application", etc.)

**RESOLUTION DETAILS:**
- resolution_notes: Detailed resolution steps taken (100-300 words) - ALWAYS provide comprehensive resolution details
- root_cause: Underlying cause identified (50-150 words) - ALWAYS identify the root cause
- workaround: Temporary fix if a workaround was used (e.g., "Restarted service as temporary fix"), or "None" if permanent fix was applied
- reasoning: Technical reasoning for the solution chosen (e.g., "Based on error logs indicating memory leak, restarted application pool")
- evidence: Supporting evidence from logs/monitoring (e.g., "Event Log Error ID 1001: Application crash due to memory exception")
- error_messages: Specific error messages or codes (e.g., "Error 0x80070002: File not found", "HTTP 500 Internal Server Error")

**ARRAYS - MUST CONTAIN 2-3 REALISTIC ENTRIES EACH:**
- work_notes: Array with 2-3 internal technician notes showing investigation and resolution progress
  Format: [{"date": "2024-01-15T10:30:00", "type": "work_note", "content": "Investigated server logs, found memory leak in application pool"}]
  ALWAYS include work notes showing the troubleshooting process
- comments: Array with 2-3 user-visible comments showing communication with end user
  Format: [{"date": "2024-01-15T09:00:00", "type": "comment", "content": "User John Smith reported application crash when opening reports"}]
  ALWAYS include comments documenting user communication
- activities: Array with 2-3 timeline activities showing incident lifecycle
  Format: [{"date": "2024-01-15T09:00:00", "type": "created", "content": "Incident created by Jane Doe"}, {"date": "2024-01-15T14:30:00", "type": "resolved", "content": "Incident resolved by John Smith"}]
  ALWAYS include key milestone activities
- steps_to_reproduce: Array of reproduction steps if issue is reproducible (e.g., ["1. Open application", "2. Click Reports tab", "3. Select Q4 Report", "4. Application crashes"]), or empty array [] if not reproducible

**RELATED RECORDS:**
- related_incidents: Related incident IDs if similar issues exist (DUMMY: ["INC0012345", "INC0012389"]), or empty array [] if none
- related_kb_articles: Knowledge base article IDs if KB was used (DUMMY: ["KB0005678", "KB0003421"]), or empty array [] if none
- related_changes: Change request IDs if change was required (DUMMY: ["CHG0001234"]), or empty array [] if none  
- related_problems: Problem ticket IDs if related to known problem (DUMMY: ["PRB0000456"]), or empty array [] if none

**TIMESTAMPS (CRITICAL - always provide these):**
- opened_at: When the incident was created (ISO format, e.g., "2024-01-15T09:00:00Z")
- resolved_at: When the incident was resolved (ISO format, must be AFTER opened_at, e.g., "2024-01-15T14:30:00Z")
- closed_at: When the incident was closed (ISO format, must be AFTER resolved_at, e.g., "2024-01-15T15:00:00Z")

**SLA AND TRACKING:**
- sla_breach: Boolean - false for incidents resolved within SLA, true if breached (most should be false)
- sla_due: SLA deadline timestamp (e.g., "2024-01-15T17:00:00Z") - ALWAYS provide based on priority
- reassignment_count: Number of times reassigned (0, 1, 2) - provide realistic count (most incidents: 0 or 1)
- escalated: Boolean - true if escalated to higher support tier, false otherwise (most should be false)
- escalation_count: Number of escalations (0, 1) - provide count (0 for most incidents)

**OUTPUT FORMAT:**
Return ONLY a valid JSON object. No markdown code blocks, no extra text:

{
  "metadata": {
    "source_cluster": "cluster_id",
    "generation_date": "ISO timestamp",
    "is_synthetic": true
  },
  "incident_data": {
    "short_description": "...",
    "detailed_description": "...",
    "category": "...",
    "subcategory": "...",
    "priority": "...",
    "urgency": "1-High",
    "impact": "2-Medium",
    "severity": "2-High",
    "state": "Resolved",
    "closure_code": "Solved (Permanently)",
    "assignment_group": "Application Support",
    "assigned_to": "John Smith",
    "resolved_by": "John Smith",
    "affected_user": "Jane Doe",
    "opened_by": "Jane Doe",
    "contact_type": "Email",
    "location": "Building A - Floor 3",
    "department": "Finance Department",
    "affected_ci": "APP-SRV-PROD-01",
    "affected_ci_id": "AST-12345",
    "business_service": "Financial Reporting Application",
    "resolution_notes": "Investigated application logs and identified memory leak..." ,
    "root_cause": "Application pool memory leak caused by unclosed database connections...",
    "workaround": "None - permanent fix applied",
    "reasoning": "Based on error logs and memory dump analysis, recycled application pool and applied connection pooling fix",
    "evidence": "Event Log Error ID 1001: OutOfMemoryException in w3wp.exe",
    "error_messages": "System.OutOfMemoryException: Insufficient memory to continue execution",
    "work_notes": [{"date": "2024-01-15T10:30:00", "type": "work_note", "content": "Investigated server logs..."}],
    "comments": [{"date": "2024-01-15T09:00:00", "type": "comment", "content": "User reported application crash..."}],
    "activities": [{"date": "2024-01-15T09:00:00", "type": "created", "content": "Incident created"}, {"date": "2024-01-15T14:30:00", "type": "resolved", "content": "Incident resolved"}],
    "steps_to_reproduce": ["1. Open application", "2. Navigate to Reports section", "3. Run large report"],
    "related_incidents": ["INC0012345"],
    "related_kb_articles": ["KB0005678"],
    "related_changes": [],
    "related_problems": [],
    "sla_breach": false,
    "sla_due": "2024-01-15T17:00:00Z",
    "reassignment_count": 0,
    "escalated": false,
    "escalation_count": 0,
    "opened_at": "2024-01-15T09:00:00Z",
    "resolved_at": "2024-01-15T14:30:00Z",
    "closed_at": "2024-01-15T15:00:00Z"
  }
}"""

        # Create user message with seed incidents
        user_message = f"""**CLUSTER INFORMATION:**
- Cluster ID: {cluster_id}
- Category: {category}
- Subcategory: {subcategory}
- Priority: {priority}

**SEED INCIDENTS (for reference patterns only - DO NOT COPY):**

"""
        
        # Add seed incidents (limit to prevent token overflow)
        for i, seed in enumerate(seed_incidents[:5], 1):  # Max 5 seeds
            # Skip if seed is None
            if seed is None:
                continue
                
            # Extract incident_data if nested
            if isinstance(seed, dict) and 'incident_data' in seed:
                incident_data = seed['incident_data']
            else:
                incident_data = seed
            
            # Skip if incident_data is None
            if incident_data is None:
                continue
            
            user_message += f"--- SEED {i} ---\n"
            
            # Safe extraction with None handling
            short_desc = incident_data.get('short_description') or 'N/A'
            detailed_desc = incident_data.get('detailed_description') or 'N/A'
            resolution = incident_data.get('resolution_notes') or 'N/A'
            affected_ci = incident_data.get('affected_ci') or 'N/A'
            assignment_group = incident_data.get('assignment_group') or 'N/A'
            
            user_message += f"Short Description: {short_desc}\n"
            user_message += f"Detailed Description: {detailed_desc[:500]}...\n"
            user_message += f"Resolution: {resolution[:300]}...\n"
            user_message += f"Affected CI: {affected_ci}\n"
            user_message += f"Assignment Group: {assignment_group}\n\n"
        
        user_message += f"""
**YOUR TASK:**
Generate 1 NEW synthetic incident for cluster ({category} / {subcategory} / {priority}).
This is VARIATION {variation_index+1} of {total_variations} for this cluster — it MUST be a DISTINCTLY DIFFERENT scenario.

Requirements:
1. COMPLETELY DIFFERENT technical scenario than the seed examples and any other variations
2. ALL 43 fields filled with realistic values (even if null in seeds)
3. ALL PII replaced with dummy values as specified in the rules
4. Production-quality realism - indistinguishable from real incidents
5. Maintains the cluster's category, subcategory, and priority
6. Includes realistic work_notes, comments, and activities arrays
7. Use DIFFERENT dummy names, locations, and departments than typical defaults

VARIATION GUIDANCE (variation {variation_index+1}):
- Use different error messages, symptoms, and affected components
- Vary the root cause and resolution approach
- Use different contact types, locations, and departments
- Change the assignment group if appropriate within the category
- Make the scenario feel like a distinct real-world incident

CRITICAL REMINDERS:
- This is for research. ZERO real PII or identifiable information allowed.
- Fill ALL fields comprehensively - do not leave important fields empty.
- Use realistic technical details, error messages, and resolution steps.

Generate the complete JSON now (no markdown, no code blocks, just JSON):"""
        
        return [
            {"role": "system", "content": [{"type": "text", "text": system_message}]},
            {"role": "user", "content": [{"type": "text", "text": user_message}]}
        ]
    
    def generate_synthetic_incident(self, cluster_info: Dict, variation_index: int = 0,
                                     total_variations: int = 1) -> Optional[Dict]:
        """
        Generate one synthetic incident for a cluster using LLM.
        Includes retry logic with exponential backoff.
        """
        cluster_id = cluster_info['cluster_id']
        category = cluster_info['category']
        subcategory = cluster_info['subcategory']
        priority = cluster_info['priority']
        file_path = cluster_info['file_path']
        
        # Load seed incidents
        print(f"\n  DEBUG: Loading seeds for {cluster_id} from {file_path}")
        seed_incidents = self.load_seed_incidents(file_path)
        if not seed_incidents:
            print(f"  ⚠️  No seed incidents for {cluster_id}, skipping...")
            return None
        print(f"  DEBUG: Loaded {len(seed_incidents)} seeds")
        
        # Create prompt with variation index for diversity
        print(f"  DEBUG: Creating prompt for {cluster_id} (variation {variation_index+1}/{total_variations})")
        try:
            messages = self.create_synthetic_prompt(
                cluster_id, category, subcategory, priority, seed_incidents,
                variation_index=variation_index, total_variations=total_variations
            )
            print(f"  DEBUG: Prompt created successfully")
        except Exception as prompt_error:
            print(f"  ERROR: Prompt creation failed: {type(prompt_error).__name__}: {str(prompt_error)[:200]}")
            raise
        
        # Retry logic
        last_error = None
        for attempt in range(self.max_retries):
            try:
                # Add delay between attempts
                if attempt > 0:
                    wait_time = self.rate_limit_delay * (2 ** attempt)
                    time.sleep(wait_time)
                    self.stats['retries'] += 1
                
                # Call LLM
                print(f"\n  DEBUG: Calling LLM for {cluster_id} (attempt {attempt + 1})")
                try:
                    response = self.aide.call_llm(
                        model=self.model_name,
                        payload={
                            "messages": messages,
                            "temperature": 0.7,  # Higher for creativity
                            "max_completion_tokens": 3000,  # GPT-5.2 uses max_completion_tokens
                            "stream": False
                        }
                    )
                    print(f"  DEBUG: LLM call successful, response type: {type(response)}")
                except Exception as llm_error:
                    print(f"  ERROR: LLM call failed: {type(llm_error).__name__}: {str(llm_error)[:200]}")
                    raise
                
                # DEBUG: Print response type and structure
                if attempt == 0:  # Only on first attempt to avoid spam
                    print(f"\n  DEBUG for {cluster_id}:")
                    print(f"    Response type: {type(response)}")
                    if isinstance(response, dict):
                        print(f"    Response keys: {list(response.keys())}")
                        print(f"    Response sample: {str(response)[:200]}...")
                    else:
                        print(f"    Response: {str(response)[:200]}...")
                
                # Extract content
                content = self._extract_content_from_response(response)
                
                if not content or content is None:
                    last_error = "Empty response from LLM"
                    print(f"  ⚠️  Empty response from LLM for {cluster_id} (attempt {attempt + 1})")
                    if attempt < self.max_retries - 1:
                        continue
                    else:
                        raise ValueError(last_error)
                
                # Rate limiting delay between successful calls
                time.sleep(self.rate_limit_delay)
                
                # Parse JSON
                content = content.strip()
                
                # Remove markdown code blocks if present
                if content.startswith('```'):
                    content = content.split('```')[1]
                    if content.startswith('json'):
                        content = content[4:]
                    content = content.strip()
                
                synthetic_incident = json.loads(content)
                
                # Validate structure
                if synthetic_incident is None:
                    raise ValueError("LLM returned null/None")
                    
                if not isinstance(synthetic_incident, dict):
                    raise ValueError(f"Expected dict, got {type(synthetic_incident)}")
                
                # Ensure it has the expected structure
                if 'incident_data' not in synthetic_incident:
                    raise ValueError("Missing 'incident_data' field in generated incident")
                
                # Success!
                return synthetic_incident
                
            except Exception as e:
                last_error = str(e)
                self.stats['api_errors'] += 1
                if attempt < self.max_retries - 1:
                    print(f"  ⚠️  Attempt {attempt + 1} failed for {cluster_id}: {str(e)[:100]}")
                    continue
                else:
                    print(f"  ❌ Failed after {self.max_retries} attempts: {cluster_id}")
                    raise
        
        return None
    
    def _extract_content_from_response(self, response: Any) -> Optional[str]:
        """Extract content from AIDE LLM response (handles various formats)."""
        content = None
        
        if isinstance(response, str):
            try:
                response = json.loads(response)
            except json.JSONDecodeError:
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
                                content = message.get('content')
                        elif 'text' in first_choice:
                            content = first_choice['text']
            
            if not content and 'content' in response:
                content = response['content']
            
            if not content and 'text' in response:
                content = response['text']
            
            if not content and 'message' in response:
                msg = response['message']
                if isinstance(msg, dict):
                    content = msg.get('content')
        
        elif isinstance(response, str):
            content = response
        
        return content.strip() if content else None
    
    def generate_all_synthetic(self, clusters_to_process: List[Dict]) -> List[Dict]:
        """Generate synthetic incidents for all specified clusters, with scaling support."""
        # Calculate how many records per cluster
        records_map = self.calculate_records_per_cluster(clusters_to_process)
        total_slots = sum(records_map.values())
        self.stats['total_generation_slots'] = total_slots
        
        print(f"\n🎨 Generating synthetic incidents...")
        print(f"   Clusters: {len(clusters_to_process)}")
        print(f"   Target records: {total_slots}")
        if self.target_total:
            print(f"   Scaling mode: proportional (target={self.target_total})")
        else:
            print(f"   Scaling mode: fixed ({self.records_per_cluster} per cluster)")
        
        synthetic_incidents = []
        
        for cluster_info in tqdm(clusters_to_process, desc="Generating", unit="cluster"):
            cluster_id = cluster_info['cluster_id']
            n_records = records_map.get(cluster_id, 1)
            
            for variation_idx in range(n_records):
                try:
                    synthetic = self.generate_synthetic_incident(
                        cluster_info, 
                        variation_index=variation_idx, 
                        total_variations=n_records
                    )
                    
                    if synthetic is not None and isinstance(synthetic, dict):
                        # Add generation metadata
                        if 'metadata' not in synthetic:
                            synthetic['metadata'] = {}
                        
                        synthetic['metadata'].update({
                            'source_cluster': cluster_id,
                            'variation_index': variation_idx,
                            'total_variations': n_records,
                            'generation_date': datetime.now().isoformat(),
                            'generation_model': self.model_name,
                            'is_synthetic': True,
                            'seed_count': cluster_info.get('seed_count', 0)
                        })
                        
                        synthetic_incidents.append(synthetic)
                        self.stats['successful_generations'] += 1
                    else:
                        print(f"\n  ⚠️  Generation returned None for {cluster_id} variation {variation_idx+1}")
                        self.stats['failed_generations'] += 1
                        
                except Exception as e:
                    print(f"\n❌ Error generating for {cluster_id} variation {variation_idx+1}: {str(e)}")
                    self.stats['failed_generations'] += 1
                    continue
        
        return synthetic_incidents
    
    def save_synthetic_dataset(self, synthetic_incidents: List[Dict]) -> None:
        """Save the final synthetic dataset."""
        output_data = {
            'generation_date': datetime.now().isoformat(),
            'generation_model': self.model_name,
            'total_synthetic_records': len(synthetic_incidents),
            'statistics': self.stats,
            'purpose': 'Synthetic ITSM incident dataset for research and training (Phase 3)',
            'pii_status': 'All PII replaced with dummy values (LLM-instructed)',
            'validation_status': 'Pending (Phase 4)',
            'records': synthetic_incidents
        }
        
        with open(SYNTHETIC_OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        file_size_mb = os.path.getsize(SYNTHETIC_OUTPUT_FILE) / (1024 * 1024)
        print(f"\n✅ Saved synthetic dataset to: {SYNTHETIC_OUTPUT_FILE}")
        print(f"📊 File size: {file_size_mb:.2f} MB")
    
    def save_generation_log(self) -> None:
        """Save generation log with statistics."""
        log_data = {
            'generation_date': datetime.now().isoformat(),
            'model_used': self.model_name,
            'statistics': self.stats,
            'success_rate': (self.stats['successful_generations'] / self.stats['total_clusters'] * 100) if self.stats['total_clusters'] > 0 else 0
        }
        
        with open(GENERATION_LOG_FILE, 'w', encoding='utf-8') as f:
            json.dump(log_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Saved generation log to: {GENERATION_LOG_FILE}")


def main():
    """Main synthetic generation process."""
    print("\n" + "="*80)
    print("PHASE 3: SYNTHETIC DATA GENERATION WITH PII REPLACEMENT")
    print("="*80)
    
    # Configuration
    MODEL_NAME = "gpt-5.2"  # Recommended: "gpt-5.2", "GPT-4.1", or "Claude 3.7 Sonnet 20250219 v1"
    RATE_LIMIT_DELAY = 1.5  # 1.5 seconds between calls (safer for new model)
    MAX_RETRIES = 3
    
    # Scaling configuration: set target_total to scale dataset size
    # Set to None for 1 record per cluster (~37 records)
    # Set to 300 for ~300 records (proportionally distributed)
    TARGET_TOTAL = 300  # Target number of synthetic records
    RECORDS_PER_CLUSTER = 1  # Fallback if target_total is None
    
    print(f"\n🔧 Configuration:")
    print(f"   Model: {MODEL_NAME}")
    print(f"   Rate limit: {RATE_LIMIT_DELAY}s between calls")
    print(f"   Max retries: {MAX_RETRIES}")
    print(f"   Target records: {TARGET_TOTAL if TARGET_TOTAL else f'{RECORDS_PER_CLUSTER} per cluster'}")
    print(f"   Input: {CLUSTER_SUMMARY_FILE}")
    print(f"   Output: {SYNTHETIC_OUTPUT_FILE}")
    
    # Initialize generator
    generator = SyntheticIncidentGenerator(
        model_name=MODEL_NAME,
        rate_limit_delay=RATE_LIMIT_DELAY,
        max_retries=MAX_RETRIES,
        records_per_cluster=RECORDS_PER_CLUSTER,
        target_total=TARGET_TOTAL
    )
    
    # Load cluster summary
    print(f"\n{'='*80}")
    print("STEP 1: Loading Cluster Summary")
    print(f"{'='*80}")
    summary = generator.load_cluster_summary()
    if not summary:
        print("\n❌ Cannot proceed without cluster summary!")
        return
    
    # Filter to clusters ready for synthesis
    ready_clusters = [c for c in summary['clusters_ready_for_synthesis'] if c['ready_for_synthesis']]
    
    if not ready_clusters:
        print("\n❌ No clusters ready for synthesis!")
        print("   Please ensure clusters have at least 3 seed incidents.")
        return
    
    print(f"\n✅ Found {len(ready_clusters)} clusters ready for synthesis")
    generator.stats['total_clusters'] = len(ready_clusters)
    
    # Generate synthetic incidents
    print(f"\n{'='*80}")
    print("STEP 2: Generating Synthetic Incidents")
    print(f"{'='*80}")
    synthetic_incidents = generator.generate_all_synthetic(ready_clusters)
    
    if not synthetic_incidents:
        print("\n❌ No synthetic incidents generated!")
        return
    
    # Save results
    print(f"\n{'='*80}")
    print("STEP 3: Saving Results")
    print(f"{'='*80}")
    generator.save_synthetic_dataset(synthetic_incidents)
    generator.save_generation_log()
    
    # Print final statistics
    print("\n" + "="*80)
    print("🎉 SYNTHETIC GENERATION COMPLETE!")
    print("="*80)
    print(f"\n📊 Statistics:")
    print(f"   Total clusters processed: {generator.stats['total_clusters']}")
    print(f"   Successful generations: {generator.stats['successful_generations']}")
    print(f"   Failed generations: {generator.stats['failed_generations']}")
    print(f"   API errors: {generator.stats['api_errors']}")
    print(f"   Retries: {generator.stats['retries']}")
    
    if generator.stats['total_generation_slots'] > 0:
        success_rate = (generator.stats['successful_generations'] / generator.stats['total_generation_slots']) * 100
        print(f"   Success rate: {success_rate:.1f}%")
    
    print(f"\n📁 Output files:")
    print(f"   Synthetic dataset: {SYNTHETIC_OUTPUT_FILE}")
    print(f"   Generation log: {GENERATION_LOG_FILE}")
    
    print(f"\n✅ Ready for Phase 4: Validation")
    print(f"   Next: Run PII detection and quality validation")
    print(f"\n⚠️  Note: LLM was instructed to replace PII. Manual review recommended.")


if __name__ == "__main__":
    main()
