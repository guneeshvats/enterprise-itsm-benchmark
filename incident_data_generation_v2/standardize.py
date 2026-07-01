"""
Standardize Incidents — V2 Pipeline
=====================================
Uses GPT-5.2 to assign standard category, subcategory, and assignment_group
to validated extracted records. Batches 5 incidents per LLM call for efficiency.

Input:  extracted_data/_validated_extracted.json
Output: standardized_data/_standardized_master.json
        standardized_data/_standardization_progress.json (resume checkpoint)

Run on AIDE:
  python standardize_v2.py              # Full run (resume-safe)
  python standardize_v2.py --test       # Test with 10 records
  python standardize_v2.py --resume     # Resume from last checkpoint
"""

import os
import sys
import json
import time
import traceback
from datetime import datetime
from typing import Dict, List, Any, Optional
from aide import AIDE


# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXTRACTED_DIR = os.path.join(BASE_DIR, 'extracted_data')
VALIDATED_FILE = os.path.join(EXTRACTED_DIR, '_validated_extracted.json')
STANDARDIZED_DIR = os.path.join(BASE_DIR, 'standardized_data')
OUTPUT_FILE = os.path.join(STANDARDIZED_DIR, '_standardized_master.json')
PROGRESS_FILE = os.path.join(STANDARDIZED_DIR, '_standardization_progress.json')


# ============================================================
# Standard ITSM Taxonomy
# ============================================================
STANDARD_CATEGORIES = {
    'Software': [
        'Operating System', 'Application', 'Email', 'CRM', 'Database', 'Installation',
        'Licensing', 'Conferencing', 'Update/Patch', 'Browser', 'Productivity Suite',
        'ERP', 'Custom Application', 'Integration', 'Virtualization'
    ],
    'Hardware': [
        'Laptop', 'Desktop', 'Monitor', 'Printer', 'Peripheral', 'Phone', 'Server',
        'Storage', 'Docking Station', 'Mobile Device', 'Tablet', 'Scanner', 'UPS/Power'
    ],
    'Network': [
        'VPN', 'WiFi', 'Performance', 'Infrastructure', 'File Sharing', 'DNS',
        'Firewall', 'Connectivity', 'Load Balancer', 'Proxy', 'WAN/LAN',
        'Switch/Router', 'Bandwidth', 'SSL/Certificate'
    ],
    'Database': [
        'Connectivity', 'Performance', 'Data Integrity', 'Backup/Recovery',
        'Configuration', 'Replication', 'Migration', 'Corruption', 'Capacity'
    ],
    'Cloud': [
        'AWS', 'Azure', 'GCP', 'SaaS Application', 'Cloud Storage', 'Cloud Compute',
        'Cloud Networking', 'Cloud Security', 'Container/Kubernetes', 'Serverless'
    ],
    'Identity/Access Management': [
        'Active Directory', 'SSO', 'MFA', 'Account Lockout', 'Password Reset',
        'Permission/Role', 'LDAP', 'OAuth/SAML', 'Certificate Management',
        'Privileged Access', 'Group Policy'
    ],
    'Telephony/VoIP': [
        'Desk Phone', 'Softphone', 'VoIP', 'Conference Bridge', 'Call Quality',
        'Voicemail', 'Call Routing', 'Teams/Zoom Calling'
    ],
    'Backup/Recovery': [
        'Backup Failure', 'Data Recovery', 'Disaster Recovery', 'Snapshot',
        'Replication Failure', 'RPO/RTO Breach'
    ],
    'Printing': [
        'Network Printer', 'Local Printer', 'Print Queue', 'Print Driver',
        'Multi-Function Device', 'Print Server'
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
        'Information', 'Change Request', 'New Account', 'License Request'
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
    'Cloud Operations', 'Identity Management', 'Telecom Team',
    'Backup/Recovery Team', 'Print Services', 'Mobile Device Management',
    'Infrastructure Engineering', 'Platform Engineering', 'Release Management',
    'End User Computing', 'Data Center Operations', 'Storage Team',
    'Virtualization Team', 'Compliance Team', 'Information Security'
]


# ============================================================
# Configuration
# ============================================================
MODEL_NAME = 'gpt-5.2'
BATCH_SIZE = 5          # Incidents per LLM call
RATE_LIMIT_DELAY = 0.5  # Seconds between API calls
MAX_RETRIES = 3         # Max retries per batch
CHECKPOINT_EVERY = 50   # Save progress every N batches


# ============================================================
# System prompt (used for all calls)
# ============================================================
SYSTEM_PROMPT = f"""You are an ITSM incident classifier. For each incident, assign:
1. category - from: {json.dumps(list(STANDARD_CATEGORIES.keys()))}
2. subcategory - must be from the category's list: {json.dumps(STANDARD_CATEGORIES)}
3. assignment_group - from: {json.dumps(STANDARD_GROUPS)}
4. impact - "1-High", "2-Medium", or "3-Low"
5. urgency - "1-High", "2-Medium", or "3-Low"

Return a JSON array with one object per incident, in the same order.
Each object: {{"category": "...", "subcategory": "...", "assignment_group": "...", "impact": "...", "urgency": "..."}}
Return ONLY the JSON array, nothing else."""


def extract_content(response: Any) -> Optional[str]:
    """Extract text content from AIDE LLM response."""
    if isinstance(response, str):
        try:
            response = json.loads(response)
        except json.JSONDecodeError:
            return response

    if isinstance(response, dict):
        if 'choices' in response:
            choices = response.get('choices', [])
            if isinstance(choices, list) and len(choices) > 0:
                first = choices[0]
                if isinstance(first, dict):
                    if 'message' in first:
                        msg = first['message']
                        if isinstance(msg, dict):
                            return msg.get('content')
                    elif 'text' in first:
                        return first['text']
        if 'content' in response:
            return response['content']
        if 'text' in response:
            return response['text']
    
    return None


def parse_llm_response(raw_content: str, expected_count: int) -> List[Dict]:
    """Parse LLM JSON array response."""
    if not raw_content:
        return [None] * expected_count
    
    content = raw_content.strip()
    
    # Remove markdown code blocks
    if content.startswith('```'):
        lines = content.split('\n')
        content = '\n'.join(lines[1:])
        if content.endswith('```'):
            content = content[:-3]
        content = content.strip()
    
    try:
        result = json.loads(content)
        if isinstance(result, list):
            # Pad or trim to expected count
            while len(result) < expected_count:
                result.append(None)
            return result[:expected_count]
        elif isinstance(result, dict):
            # Single object returned instead of array
            return [result] + [None] * (expected_count - 1)
    except json.JSONDecodeError:
        pass
    
    return [None] * expected_count


def standardize_batch(aide_client, batch: List[Dict]) -> List[Dict]:
    """
    Standardize a batch of incidents with one LLM call.
    Returns list of dicts with standardized fields added.
    """
    # Build compact user message with only needed fields
    incidents_for_llm = []
    for rec in batch:
        incidents_for_llm.append({
            'short_description': (rec.get('short_description') or '')[:200],
            'issue_summary': (rec.get('issue_summary') or '')[:300],
            'priority': rec.get('priority_normalized') or rec.get('priority') or '',
        })
    
    user_msg = f"Classify these {len(batch)} incidents:\n{json.dumps(incidents_for_llm, ensure_ascii=False)}"
    
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "text", "text": user_msg}]}
    ]
    
    # Call LLM with retries
    for attempt in range(MAX_RETRIES):
        try:
            if attempt > 0:
                time.sleep(RATE_LIMIT_DELAY * (2 ** attempt))
            
            response = aide_client.call_llm(
                model=MODEL_NAME,
                payload={
                    "messages": messages,
                    "temperature": 0.1,
                    "max_completion_tokens": 2000
                }
            )
            
            content = extract_content(response)
            parsed = parse_llm_response(content, len(batch))
            
            # Merge standardized fields into original records
            results = []
            for rec, std_fields in zip(batch, parsed):
                merged = dict(rec)
                if std_fields and isinstance(std_fields, dict):
                    merged['category'] = std_fields.get('category', 'Unknown')
                    merged['subcategory'] = std_fields.get('subcategory', 'Unknown')
                    merged['assignment_group'] = std_fields.get('assignment_group', 'Service Desk')
                    merged['impact'] = std_fields.get('impact', '2-Medium')
                    merged['urgency'] = std_fields.get('urgency', '2-Medium')
                    merged['standardization_status'] = 'success'
                else:
                    merged['category'] = 'Unknown'
                    merged['subcategory'] = 'Unknown'
                    merged['assignment_group'] = 'Service Desk'
                    merged['impact'] = '2-Medium'
                    merged['urgency'] = '2-Medium'
                    merged['standardization_status'] = 'fallback'
                
                merged['standardization_model'] = MODEL_NAME
                merged['standardization_date'] = datetime.now().isoformat()
                results.append(merged)
            
            time.sleep(RATE_LIMIT_DELAY)
            return results
        
        except Exception as e:
            print(f"  Attempt {attempt+1} failed: {e}")
            if attempt == MAX_RETRIES - 1:
                # All retries failed — return with fallback values
                results = []
                for rec in batch:
                    merged = dict(rec)
                    merged['category'] = 'Unknown'
                    merged['subcategory'] = 'Unknown'
                    merged['assignment_group'] = 'Service Desk'
                    merged['impact'] = '2-Medium'
                    merged['urgency'] = '2-Medium'
                    merged['standardization_status'] = 'failed'
                    merged['standardization_error'] = str(e)
                    merged['standardization_model'] = MODEL_NAME
                    results.append(merged)
                return results


def save_progress(all_records: List[Dict], batch_num: int, total_batches: int):
    """Save checkpoint for resume."""
    os.makedirs(STANDARDIZED_DIR, exist_ok=True)
    progress = {
        'last_batch': batch_num,
        'total_batches': total_batches,
        'records_done': len(all_records),
        'timestamp': datetime.now().isoformat()
    }
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(progress, f, indent=2)
    
    # Also save partial results
    partial_file = os.path.join(STANDARDIZED_DIR, '_partial_results.json')
    with open(partial_file, 'w', encoding='utf-8') as f:
        json.dump({'records': all_records}, f, ensure_ascii=False)


def load_progress():
    """Load progress for resume."""
    if not os.path.exists(PROGRESS_FILE):
        return 0, []
    
    try:
        with open(PROGRESS_FILE, 'r') as f:
            progress = json.load(f)
        
        partial_file = os.path.join(STANDARDIZED_DIR, '_partial_results.json')
        if os.path.exists(partial_file):
            with open(partial_file, 'r') as f:
                data = json.load(f)
            records = data.get('records', [])
            return progress.get('last_batch', 0), records
        
        return progress.get('last_batch', 0), []
    except:
        return 0, []


def run(test_mode=False, resume=False):
    """Main standardization run."""
    print("=" * 70)
    print("STANDARDIZATION — V2 Pipeline")
    print("=" * 70)
    
    # Load validated data
    if not os.path.exists(VALIDATED_FILE):
        print(f"ERROR: {VALIDATED_FILE} not found. Run validate_extracted.py first.")
        return
    
    print(f"Loading: {VALIDATED_FILE}")
    with open(VALIDATED_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    records = data.get('records', [])
    print(f"Total validated records: {len(records)}")
    
    if test_mode:
        records = records[:10]
        print(f"TEST MODE: using first 10 records")
    
    # Create batches
    batches = []
    for i in range(0, len(records), BATCH_SIZE):
        batches.append(records[i:i+BATCH_SIZE])
    
    total_batches = len(batches)
    print(f"Batches: {total_batches} (batch size: {BATCH_SIZE})")
    print(f"Model: {MODEL_NAME}")
    print(f"Estimated time: ~{total_batches * 3 / 60:.0f} minutes")
    
    # Resume from checkpoint?
    start_batch = 0
    all_results = []
    
    if resume:
        start_batch, all_results = load_progress()
        if start_batch > 0:
            print(f"RESUMING from batch {start_batch} ({len(all_results)} records done)")
        else:
            print("No checkpoint found, starting from beginning")
    
    print("=" * 70)
    
    os.makedirs(STANDARDIZED_DIR, exist_ok=True)
    aide_client = AIDE()
    
    stats = {'success': 0, 'fallback': 0, 'failed': 0}
    
    for batch_idx in range(start_batch, total_batches):
        batch = batches[batch_idx]
        batch_num = batch_idx + 1
        
        print(f"  [{batch_num}/{total_batches}] Batch of {len(batch)}...", end=' ')
        
        results = standardize_batch(aide_client, batch)
        all_results.extend(results)
        
        # Count stats
        for r in results:
            s = r.get('standardization_status', 'unknown')
            if s == 'success':
                stats['success'] += 1
            elif s == 'fallback':
                stats['fallback'] += 1
            else:
                stats['failed'] += 1
        
        cats = [r.get('category', '?') for r in results]
        print(f"OK — {', '.join(cats)}")
        
        # Checkpoint
        if batch_num % CHECKPOINT_EVERY == 0:
            save_progress(all_results, batch_num, total_batches)
            print(f"  --- Checkpoint: {len(all_results)} records saved ---")
    
    # Save final output
    output_data = {
        'standardization_date': datetime.now().isoformat(),
        'model': MODEL_NAME,
        'total_records': len(all_results),
        'stats': stats,
        'records': all_results
    }
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    # Print summary
    print("\n" + "=" * 70)
    print("STANDARDIZATION COMPLETE")
    print("=" * 70)
    print(f"Total records: {len(all_results)}")
    print(f"  Success:  {stats['success']}")
    print(f"  Fallback: {stats['fallback']}")
    print(f"  Failed:   {stats['failed']}")
    
    # Category distribution
    cat_dist = {}
    for r in all_results:
        c = r.get('category', 'Unknown')
        cat_dist[c] = cat_dist.get(c, 0) + 1
    
    print(f"\nCategory distribution:")
    for cat in sorted(cat_dist.keys(), key=lambda x: cat_dist[x], reverse=True):
        print(f"  {cat}: {cat_dist[cat]}")
    
    print(f"\nOutput: {OUTPUT_FILE}")
    print("=" * 70)
    
    # Clean up progress file
    if os.path.exists(PROGRESS_FILE):
        os.remove(PROGRESS_FILE)
    partial = os.path.join(STANDARDIZED_DIR, '_partial_results.json')
    if os.path.exists(partial):
        os.remove(partial)


if __name__ == '__main__':
    test = '--test' in sys.argv
    resume = '--resume' in sys.argv
    run(test_mode=test, resume=resume)
