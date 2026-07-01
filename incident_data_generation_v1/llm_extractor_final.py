"""
Final LLM-based incident data extractor with comprehensive field extraction.
Reads from pre-saved JSON files and extracts structured incident data.
"""

import os
import json
import re
from datetime import datetime
from typing import Dict, List, Any, Optional
from tqdm import tqdm
from aide import AIDE, EVAL


class ComprehensiveIncidentExtractor:
    """Extract comprehensive incident data using AIDE's LLM interface."""
    
    def __init__(self, model_name: str = "gpt-5.2"):
        """
        Initialize the extractor.
        
        Args:
            model_name: Model to use (recommended: "gpt-5.2", "GPT-4.1", "Claude 3.5 Sonnet 20241022 v2")
        """
        self.model_name = model_name
        self.aide = AIDE()
        self.eval = EVAL()
        
        self.stats = {
            'total_records': 0,
            'filtered_out': 0,
            'sent_to_llm': 0,
            'successfully_extracted': 0,
            'failed_extraction': 0,
            'api_errors': 0
        }
    
    def smart_filter(self, prompt_text: str, response_text: str = None) -> Dict[str, Any]:
        """
        Smart filter to check if prompt/response has useful information.
        """
        combined_text = prompt_text or ""
        if response_text:
            combined_text += " " + response_text
        
        if len(combined_text.strip()) < 50:
            return {'pass': False, 'reason': 'too_short'}
        
        # Check for key incident-related keywords (expanded list to avoid skipping valid records)
        required_keywords = [
            'incident', 'issue', 'problem', 'error', 'request',
            'description', 'priority', 'severity', 'ticket',
            'resolution', 'resolved', 'assigned', 'category',
            'impact', 'urgency', 'service', 'outage', 'failure',
            'troubleshoot', 'escalat', 'workaround', 'root cause',
            'affected', 'restore', 'fix', 'patch', 'update',
            'configuration', 'network', 'server', 'application',
            'user report', 'support', 'helpdesk', 'service desk'
        ]
        
        text_lower = combined_text.lower()
        keyword_count = sum(1 for kw in required_keywords if kw in text_lower)
        
        # Relaxed threshold: only 1 keyword needed (was 2) to avoid filtering valid records
        if keyword_count < 1:
            return {'pass': False, 'reason': 'missing_keywords'}
        
        # Check if it has structured sections
        has_structure = any([
            'SHORT_DESCRIPTION' in combined_text,
            'DESCRIPTION' in combined_text,
            'Short description' in combined_text,
            'PRIORITY' in combined_text,
            'Severity' in combined_text,
            'ACTIVITY' in combined_text,
            'Resolution' in combined_text
        ])
        
        word_count = len(combined_text.split())
        
        if word_count < 30:
            return {'pass': False, 'reason': 'too_few_words'}
        
        # Calculate quality score (relaxed thresholds to avoid skipping valid records)
        quality_score = 0
        if has_structure:
            quality_score += 3
        if keyword_count >= 2:
            quality_score += 2
        elif keyword_count >= 1:
            quality_score += 1
        if word_count > 100:
            quality_score += 1
        if word_count > 500:
            quality_score += 1
        
        # Lowered threshold from 3 to 2 to avoid filtering out valid incident records
        if quality_score >= 2:
            return {
                'pass': True,
                'quality_score': quality_score,
                'has_structure': has_structure,
                'keyword_count': keyword_count,
                'word_count': word_count
            }
        else:
            return {'pass': False, 'reason': 'low_quality_score', 'score': quality_score}
    
    def create_extraction_prompt(self, prompt_text: str, response_text: str = None) -> List[Dict]:
        """
        Create the messages payload for AIDE's call_llm() with comprehensive field extraction.
        """
        system_message = """You are an expert IT Service Management (ITSM) analyst specializing in extracting structured incident data from ServiceNow records.

Your task is to carefully analyze the provided incident information (from both the PROMPT and RESPONSE fields) and extract ALL available fields into a clean, structured JSON format.

**CRITICAL RULES:**
1. Extract ONLY information that is EXPLICITLY stated in the text
2. Do NOT infer, assume, or make up any information
3. **IMPORTANT: Include ALL fields in the output, even if empty. Use null for missing values.**
4. Use exact values as they appear (don't paraphrase or summarize unless necessary)
5. For dates/times, preserve the original format if present
6. Clean up any PII (emails, phone numbers) by replacing with generic placeholders like "user@company.com"
7. Return ONLY valid JSON with no markdown formatting, no additional text, no code blocks
8. **Pay special attention to Configuration Items (CIs), Impacted Services, and Affected CIs - these are often mentioned in the text**

**FIELDS TO EXTRACT:**

**Core Incident Information:**
- short_description (string): Brief one-line summary of the incident (typically 5-15 words)
- detailed_description (string): Full detailed description of the issue, including symptoms, error messages, and context
- category (string): High-level category (e.g., "Hardware", "Software", "Network", "Database", "Security")
- subcategory (string): More specific subcategory (e.g., "Laptop", "VPN", "Oracle", "Access Control")

**Priority and Severity:**
- priority (string): Priority level exactly as stated (e.g., "P1", "P2", "HIGH_PRIORITY", "Medium", "1 - Critical")
- urgency (string): Urgency level (e.g., "High", "Medium", "Low", "1 - High", "3 - Low")
- impact (string): Business impact level (e.g., "High", "Medium", "Low", "1 - High", "3 - Low")
- severity (string): Severity rating (e.g., "1 - High", "2 - Medium", "3 - Low", "4 - Low")

**Status and State:**
- state (string): Current state of the incident (e.g., "New", "In Progress", "Resolved", "Closed", "Pending", "On Hold")
- closure_code (string): How the incident was closed (e.g., "Solved (Permanently)", "Solved (Workaround)", "Closed/Resolved by Caller", "Not Solved (Not Reproducible)")

**Assignment Information:**
- assignment_group (string): Team/group assigned to handle the incident (e.g., "Network Operations", "Database Team", "Service Desk")
- assigned_to (string): Individual person assigned (name only, no email)
- resolved_by (string): Person who resolved the incident (name only)

**User and Location:**
- affected_user (string): Username or name of the affected user
- opened_by (string): Username or name of person who opened the ticket
- contact_type (string): How the incident was reported (e.g., "Phone", "Email", "Self-Service Portal", "Walk-in")
- location (string): Physical or logical location (e.g., "Building A - Floor 3", "Remote - Home Office", "New York Office")
- department (string): Department of affected user (e.g., "Engineering", "Finance", "HR", "Sales")

**Technical Details:**
- affected_ci (string): Configuration Item affected (e.g., "PROD-DB-01", "VPN Gateway 1", "Email Server")
- affected_ci_id (string): CI identifier if present (e.g., "CI-DB-001", "SYS12345")
- business_service (string): Business service impacted (e.g., "Email Service", "CRM Application", "Payroll System")

**Resolution Information:**
- resolution_notes (string): Detailed notes on how the incident was resolved
- root_cause (string): Identified root cause of the incident
- work_notes (array of strings): List of work notes/updates from agents (extract up to 10 most important)
- comments (array of strings): List of comments from users or agents (extract up to 5 most important)

**Activities and Timeline:**
- activities (array of objects): Key activities with structure: [{"date": "YYYY-MM-DD HH:MM:SS", "type": "work_note|comment|system", "content": "activity text"}]
  Extract up to 10 most significant activities in chronological order

**Related Items:**
- related_incidents (array of strings): Related incident IDs (e.g., ["INC0012345", "INC0012346"])
- related_kb_articles (array of strings): Related knowledge base article IDs (e.g., ["KB0001234", "KB0001235"])
- related_changes (array of strings): Related change request IDs if mentioned (e.g., ["CHG0001234"])
- related_problems (array of strings): Related problem IDs if mentioned (e.g., ["PRB0001234"])

**SLA and Metrics:**
- sla_breach (boolean): Whether SLA was breached (true/false)
- sla_due (string): SLA due date/time if mentioned
- reassignment_count (integer): Number of times reassigned if mentioned
- escalated (boolean): Whether incident was escalated (true/false)
- escalation_count (integer): Number of escalations if mentioned

**Additional Context:**
- reasoning (string): Any reasoning or analysis provided in the response
- evidence (string): Any evidence or supporting information mentioned
- error_messages (array of strings): Specific error messages mentioned
- steps_to_reproduce (array of strings): Steps to reproduce the issue if provided
- workaround (string): Temporary workaround if mentioned

**EXAMPLE OUTPUT FORMAT:**
{
  "short_description": "Unable to access email on mobile device",
  "detailed_description": "User reports that Outlook mobile app shows 'Cannot connect to server' error since this morning. Tried restarting phone and reinstalling app with no success. User needs email access for client meetings today.",
  "category": "Software",
  "subcategory": "Email",
  "priority": "P2",
  "urgency": "High",
  "impact": "Medium",
  "severity": "2 - Medium",
  "state": "Resolved",
  "closure_code": "Solved (Permanently)",
  "assignment_group": "Service Desk",
  "assigned_to": "John Smith",
  "resolved_by": "John Smith",
  "affected_user": "jane.doe",
  "opened_by": "jane.doe",
  "contact_type": "Phone",
  "location": "New York Office",
  "department": "Sales",
  "affected_ci": "Exchange Server 01",
  "affected_ci_id": null,
  "business_service": "Email Service",
  "resolution_notes": "Reset user's mobile device partnership on Exchange server. User confirmed email is now syncing properly.",
  "root_cause": "Corrupted mobile device partnership on Exchange server",
  "work_notes": [
    "Verified user credentials are correct",
    "Checked Exchange server logs - found sync errors for this device",
    "Reset mobile device partnership",
    "User confirmed issue resolved"
  ],
  "comments": null,
  "activities": [
    {"date": "2024-01-15 09:30:00", "type": "system", "content": "Ticket created"},
    {"date": "2024-01-15 09:45:00", "type": "work_note", "content": "Verified user credentials are correct"},
    {"date": "2024-01-15 10:15:00", "type": "work_note", "content": "Reset mobile device partnership"},
    {"date": "2024-01-15 10:30:00", "type": "comment", "content": "Issue resolved, email syncing now"}
  ],
  "related_incidents": null,
  "related_kb_articles": ["KB0012345"],
  "related_changes": null,
  "related_problems": null,
  "sla_breach": false,
  "sla_due": null,
  "reassignment_count": null,
  "escalated": false,
  "escalation_count": null,
  "reasoning": null,
  "evidence": null,
  "error_messages": null,
  "steps_to_reproduce": null,
  "workaround": null
}

**IMPORTANT NOTES:**
- **MUST include ALL fields listed above in your output, even if the value is null**
- Do NOT make up realistic-sounding values - only extract what's actually there
- If a field is not present in the source data, set it to null
- For arrays (work_notes, activities, etc.), extract the most important/relevant items, not everything. If no items exist, set to null or empty array []
- Preserve technical terminology and error messages exactly as they appear
- If multiple values exist for a field, choose the most recent or most relevant one
- **Pay special attention to Configuration Items (CIs) and Impacted Services - look for phrases like "Affected CIs", "Impacted Services/CIs", "Configuration Items"**
"""
        
        # Construct the user message with both prompt and response
        user_message_parts = []
        
        if prompt_text:
            user_message_parts.append(f"**INCIDENT PROMPT (Original Request/Description):**\n{prompt_text}")
        
        if response_text:
            user_message_parts.append(f"\n\n**INCIDENT RESPONSE (LLM-Generated Summary/Analysis):**\n{response_text}")
        
        user_message = "\n".join(user_message_parts)
        user_message += "\n\n**TASK:** Extract all available fields from the above information and return ONLY the JSON output with no additional text."
        
        # Format for AIDE's call_llm
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": system_message}]
            },
            {
                "role": "user",
                "content": [{"type": "text", "text": user_message}]
            }
        ]
        
        return messages
    
    def extract_with_llm(self, prompt_text: str, response_text: str = None, 
                        max_retries: int = 2) -> Optional[Dict[str, Any]]:
        """
        Extract incident data using AIDE's LLM.
        """
        messages = self.create_extraction_prompt(prompt_text, response_text)
        
        for attempt in range(max_retries):
            try:
                # Call AIDE's LLM
                response = self.aide.call_llm(
                    model=self.model_name,
                    payload={
                        "messages": messages,
                        "temperature": 0.1,
                        "max_completion_tokens": 3000
                    }
                )
                
                # Debug: Print response structure on first attempt
                if attempt == 0:
                    print(f"\n[DEBUG] Response type: {type(response)}")
                    if isinstance(response, dict):
                        print(f"[DEBUG] Response keys: {list(response.keys())}")
                
                # Extract content from response
                content = None
                
                # First, check if response is a JSON string and parse it
                if isinstance(response, str):
                    try:
                        response = json.loads(response)
                    except json.JSONDecodeError:
                        # If it's not valid JSON, treat it as plain text content
                        content = response
                
                if isinstance(response, dict):
                    # Try to extract from choices array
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
                
                # If still no content, something is wrong
                if not content:
                    print(f"\n[ERROR] Could not extract content from response")
                    print(f"[ERROR] Response structure: {json.dumps(response, indent=2)[:500]}...")
                    continue
                
                content = content.strip()
                
                if not content or len(content) < 10:
                    print(f"⚠️  Empty or invalid content from LLM (attempt {attempt + 1})")
                    continue
                
                # Debug: Show what content looks like
                if attempt == 0:
                    print(f"[DEBUG] Content type: {type(content)}")
                    print(f"[DEBUG] Content length: {len(content)}")
                    print(f"[DEBUG] Content preview (first 300 chars): {content[:300]}...")
                    # Check if content is a JSON string containing the full response
                    if content.startswith('{') and '"choices"' in content[:500]:
                        print(f"[ERROR] Content is the full API response JSON, not message.content!")
                        print(f"[ERROR] This means content extraction failed")
                
                # Remove markdown code blocks if present
                content = re.sub(r'```json\s*', '', content)
                content = re.sub(r'```\s*$', '', content)
                content = re.sub(r'^```\s*', '', content)
                content = content.strip()
                
                # IMPORTANT: content should already be the text from message.content
                # It should be a JSON string like: {"short_description": "...", "priority": "..."}
                # NOT the full API response
                
                # Try to parse content directly as JSON first
                try:
                    extracted_data = json.loads(content)
                    # Validate it's incident data, not API response
                    if isinstance(extracted_data, dict) and not ('choices' in extracted_data or 'usage' in extracted_data):
                        print(f"✅ Successfully extracted JSON with {len(extracted_data)} fields")
                        print(f"[DEBUG] Extracted incident fields: {list(extracted_data.keys())[:5]}")
                        return extracted_data
                    else:
                        print(f"⚠️  Parsed JSON but it contains API response fields, not incident data")
                except json.JSONDecodeError:
                    # If direct parsing fails, try to extract JSON from text
                    pass
                
                # Fallback: Extract JSON from text using regex
                json_match = re.search(r'\{.*\}', content, re.DOTALL)
                if json_match:
                    json_str = json_match.group(0)
                    try:
                        extracted_data = json.loads(json_str)
                        # Validate it's incident data
                        if isinstance(extracted_data, dict) and not ('choices' in extracted_data or 'usage' in extracted_data):
                            print(f"✅ Successfully extracted JSON with {len(extracted_data)} fields")
                            print(f"[DEBUG] Extracted incident fields: {list(extracted_data.keys())[:5]}")
                            return extracted_data
                        else:
                            print(f"⚠️  Extracted JSON contains API response fields, not incident data")
                            continue
                    except json.JSONDecodeError as je:
                        print(f"⚠️  JSON decode error: {str(je)}")
                        print(f"[DEBUG] Problematic JSON (first 300 chars): {json_str[:300]}...")
                        continue
                else:
                    print(f"⚠️  No JSON found in LLM response (attempt {attempt + 1})")
                    print(f"[DEBUG] Content (first 500 chars): {content[:500]}...")
                    continue
                        
            except json.JSONDecodeError as e:
                print(f"⚠️  JSON decode error (attempt {attempt + 1}): {str(e)}")
                continue
            except Exception as e:
                print(f"❌ API error (attempt {attempt + 1}): {str(e)}")
                self.stats['api_errors'] += 1
                if attempt == max_retries - 1:
                    return None
                continue
        
        return None
    
    def process_customer(self, customer_name: str, input_dir: str, output_dir: str,
                        max_records: Optional[int] = None) -> None:
        """
        Process records for a single customer.
        """
        input_file = os.path.join(input_dir, customer_name, 'raw_incidents.json')
        
        if not os.path.exists(input_file):
            print(f"❌ Input file not found: {input_file}")
            return
        
        print(f"\n{'='*60}")
        print(f"Processing customer: {customer_name}")
        print(f"{'='*60}")
        
        # Load input data
        print(f"📂 Loading: {input_file}")
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        records = data.get('records', [])
        print(f"✅ Loaded {len(records)} records")
        
        if len(records) == 0:
            print(f"⚠️  No records to process for {customer_name}")
            return
        
        # Limit records if specified
        if max_records:
            records = records[:max_records]
            print(f"📊 Processing first {max_records} records")
        
        # Process records
        extracted_records = []
        customer_stats = {
            'total': len(records),
            'filtered_out': 0,
            'sent_to_llm': 0,
            'success': 0,
            'failed': 0
        }
        
        print(f"\n🔍 Filtering and extracting...")
        for idx, record in enumerate(tqdm(records, desc=f"{customer_name}", unit="record")):
            try:
                prompt_text = record.get('prompt', '')
                response_text = record.get('response', '')
                
                # Smart filter
                filter_result = self.smart_filter(prompt_text, response_text)
                
                if not filter_result['pass']:
                    customer_stats['filtered_out'] += 1
                    continue
                
                # Extract with LLM
                customer_stats['sent_to_llm'] += 1
                extracted_data = self.extract_with_llm(prompt_text, response_text)
                
                # Debug: Check what we got back
                print(f"\n[DEBUG] Type of extracted_data: {type(extracted_data)}")
                if isinstance(extracted_data, dict):
                    print(f"[DEBUG] Keys in extracted_data: {list(extracted_data.keys())[:10]}")
                
                if extracted_data:
                    # Validate that extracted_data is clean (not raw API response)
                    if isinstance(extracted_data, dict):
                        # Check if it contains API response fields (bad)
                        if 'choices' in extracted_data or 'usage' in extracted_data or 'prompt_filter_results' in extracted_data:
                            print(f"\n[ERROR] extracted_data contains raw API response fields! Skipping record.")
                            customer_stats['failed'] += 1
                            continue
                    
                    # Add metadata from original record
                    output_record = {
                        'metadata': {
                            'sys_id': record.get('sys_id'),
                            'source_log': record.get('source_log'),
                            'sys_created_on': record.get('sys_created_on'),
                            'source_log_created_on': record.get('source_log_created_on'),
                            'model_used_for_generation': record.get('model'),
                            'extraction_model': self.model_name,
                            'extraction_quality': filter_result.get('quality_score'),
                            'extracted_at': datetime.now().isoformat(),
                            'skill_application_name': record.get('skill_application_name'),
                            'skill_application_version': record.get('skill_application_version'),
                            'status': record.get('status')
                        },
                        'incident_data': extracted_data
                    }
                    
                    extracted_records.append(output_record)
                    customer_stats['success'] += 1
                else:
                    customer_stats['failed'] += 1
                
                # Save incrementally every 10 records
                if len(extracted_records) % 10 == 0 and len(extracted_records) > 0:
                    self._save_intermediate(customer_name, extracted_records, output_dir)
                    
            except Exception as e:
                print(f"\n❌ Error processing record {idx}: {str(e)}")
                customer_stats['failed'] += 1
                continue
        
        # Final save
        if len(extracted_records) > 0:
            self._save_final(customer_name, extracted_records, customer_stats, output_dir)
        else:
            print(f"⚠️  No records extracted for {customer_name}")
    
    def process_multiple_customers(self, customer_list: List[str], input_dir: str, 
                                   output_dir: str, max_records_per_customer: Optional[int] = None) -> None:
        """
        Process multiple customers.
        """
        print("\n" + "="*60)
        print("LLM-BASED INCIDENT EXTRACTION")
        print("="*60)
        print(f"Model: {self.model_name}")
        print(f"Customers: {len(customer_list)}")
        print(f"Input directory: {input_dir}")
        print(f"Output directory: {output_dir}")
        print(f"Max records per customer: {max_records_per_customer if max_records_per_customer else 'ALL'}")
        print("="*60)
        
        for idx, customer in enumerate(customer_list, 1):
            print(f"\n[{idx}/{len(customer_list)}] Processing {customer}...")
            try:
                self.process_customer(customer, input_dir, output_dir, max_records_per_customer)
            except Exception as e:
                print(f"❌ Fatal error for {customer}: {str(e)}")
                continue
        
        print("\n" + "="*60)
        print("✅ ALL CUSTOMERS PROCESSED")
        print("="*60)
    
    def _save_intermediate(self, customer_name: str, records: List[Dict], output_dir: str) -> None:
        """Save intermediate results."""
        customer_output_dir = os.path.join(output_dir, customer_name)
        os.makedirs(customer_output_dir, exist_ok=True)
        
        temp_file = os.path.join(customer_output_dir, 'extracted_incidents_temp.json')
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump({
                'customer': customer_name,
                'extraction_date': datetime.now().isoformat(),
                'record_count': len(records),
                'records': records
            }, f, indent=2, ensure_ascii=False)
    
    def _save_final(self, customer_name: str, records: List[Dict], stats: Dict, output_dir: str) -> None:
        """Save final results."""
        customer_output_dir = os.path.join(output_dir, customer_name)
        os.makedirs(customer_output_dir, exist_ok=True)
        
        output_file = os.path.join(customer_output_dir, 'extracted_incidents.json')
        
        output_data = {
            'customer': customer_name,
            'extraction_date': datetime.now().isoformat(),
            'model_used': self.model_name,
            'statistics': stats,
            'record_count': len(records),
            'records': records
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
        
        print(f"\n✅ Saved {len(records)} records to {output_file}")
        print(f"📊 File size: {file_size_mb:.2f} MB")
        print(f"📈 Statistics: {stats}")


def main():
    """Main execution function."""
    
    # Configuration
    MODEL_NAME = "gpt-5.2"  # Best quality for final dataset
    # Other options:
    # "GPT-4.1" - Good balance of quality and cost
    # "Claude 3.5 Sonnet 20241022 v2" - High quality alternative
    # "GPT4o" - Balanced option
    
    # Paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    INPUT_DIR = os.path.join(script_dir, "raw_data")
    OUTPUT_DIR = os.path.join(script_dir, "extracted_data")
    
    # Customers to process (add your customers here)
    CUSTOMERS = [
        'cfaprod',
        'nvidia',
        'radian'
        # Add more customers as needed
    ]
    
    # Limit for testing (set to None to process all records per customer)
    MAX_RECORDS_PER_CUSTOMER = None  # None = process ALL records per customer (for test do 50 maybe)
    
    print(f"\n🔍 Available models:")
    eval_client = EVAL()
    print("Recommended models for extraction:")
    print("  - GPT-4.1 (high quality, recommended)")
    print("  - Claude 3.5 Sonnet 20241022 v2 (best quality)")
    print("  - GPT4o (balanced)")
    print("  - claude_large (high quality)")
    print()
    
    # Initialize extractor
    extractor = ComprehensiveIncidentExtractor(model_name=MODEL_NAME)
    
    # Process customers
    extractor.process_multiple_customers(
        customer_list=CUSTOMERS,
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        max_records_per_customer=MAX_RECORDS_PER_CUSTOMER
    )
    
    print("\n✅ Extraction complete!")
    print(f"Check output in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
