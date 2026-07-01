"""
Rule-Based Field Extractor — V2 Pipeline
==========================================
Extracts structured incident fields from raw AIDE prompt/response data
using regex and template-aware parsing. NO LLM calls needed.

Input:  raw_data/<customer>/raw_incidents.json
Output: extracted_data/<customer>/extracted_incidents.json
        extracted_data/_master_extracted.json  (all customers combined)

Template families discovered:
  Family A (v6.x, v8.x, v9.x): "You are a customer service representative..."
  Family B (v11.x, v12.x, v10.x): "You are an IT Service Agent..."

Both families share identical field delimiters in prompts/responses.
"""

import os
import re
import json
import sys
import traceback
from datetime import datetime
from typing import Dict, List, Optional, Any


# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_DIR = os.path.join(BASE_DIR, 'raw_data')
EXTRACTED_DIR = os.path.join(BASE_DIR, 'extracted_data')
MASTER_FILE = os.path.join(EXTRACTED_DIR, '_master_extracted.json')


# ============================================================
# Prompt field extractors
# ============================================================

def extract_short_description(prompt_text: str) -> Optional[str]:
    """Extract short_description from prompt."""
    # Pattern: "quick info about the issue: <VALUE>\n"
    # Appears in both template families
    patterns = [
        r'quick info about the issue:\s*(.+?)(?:\n|\\n)',
        r'short description of incident[^:]*:\s*(.+?)(?:\n|\\n)',
        r'SHORT_DESCRIPTION[^:]*:\s*(.+?)(?:\n|\\n)',
    ]
    for pat in patterns:
        m = re.search(pat, prompt_text, re.IGNORECASE)
        if m:
            val = m.group(1).strip()
            # Clean up: remove trailing "A longer description..." if it leaked
            val = re.split(r'(?:A longer description|Description of incident)', val)[0].strip()
            if val and len(val) > 3:
                return val
    return None


def extract_description(prompt_text: str) -> Optional[str]:
    """Extract longer description from prompt."""
    # Pattern: "detail info about the issue: <VALUE>" until priority or activity section
    patterns = [
        r'detail info about the issue:\s*(.+?)(?:\\n(?:Priority|Severity)|(?:\n(?:Priority|Severity)))',
        r'detail info about the issue:\s*(.+?)(?:\\nAn array of activities)',
        r'detail info about the issue:\s*(.+?)(?:\n\n)',
    ]
    for pat in patterns:
        m = re.search(pat, prompt_text, re.IGNORECASE | re.DOTALL)
        if m:
            val = m.group(1).strip()
            # Clean up escaped newlines for readability
            val = val.replace('\\n', '\n').strip()
            if val and len(val) > 5:
                return val
    return None


def extract_priority(prompt_text: str) -> Optional[str]:
    """Extract priority from prompt."""
    # Patterns seen:
    #   "Priority: Severity of incident based on urgency and Impact: 3 - Moderate"
    #   "Severity of incident based on urgency and impact: P3 - Normal"
    #   "urgency and impact: 3 - High"
    patterns = [
        r'urgency and [Ii]mpact:\s*(.+?)(?:\\n|\n|$)',
        r'Priority:\s*(.+?)(?:\\n|\n|$)',
    ]
    for pat in patterns:
        m = re.search(pat, prompt_text)
        if m:
            val = m.group(1).strip()
            # Remove the preamble if present
            val = re.sub(r'^Severity of incident based on urgency and [Ii]mpact:\s*', '', val).strip()
            # Clean trailing junk
            val = val.split('\\n')[0].strip()
            if val and len(val) >= 1:
                return val
    return None


def extract_activities(prompt_text: str) -> List[Dict[str, str]]:
    """Extract activity entries from [ACTIVITY_START] sections."""
    activities = []
    
    # Split on [ACTIVITY_START] marker
    parts = re.split(r'\[ACTIVITY_START\]', prompt_text)
    
    for part in parts[1:]:  # Skip everything before first marker
        activity = {}
        
        # Extract creation date
        date_m = re.search(r'Creation date:\s*(.+?)(?:\s+(?:work_notes|comments|Additional comments))', part)
        if date_m:
            activity['created_date'] = date_m.group(1).strip()
        
        # Determine type (work_notes vs comments)
        if 'work_notes' in part[:100].lower():
            activity['type'] = 'work_notes'
        elif 'comments' in part[:100].lower() or 'additional comments' in part[:100].lower():
            activity['type'] = 'comments'
        else:
            activity['type'] = 'unknown'
        
        # Determine agent vs user
        agent_m = re.search(r'(?:work_notes|comments)\s+by\s+(agent|user):', part, re.IGNORECASE)
        if agent_m:
            activity['by'] = agent_m.group(1).lower()
        
        # Extract text content (everything after "by agent:" or "by user:")
        content_m = re.search(r'by (?:agent|user):\s*(.+?)(?:\[ACTIVITY_START\]|\\n\\n\\n|$)', part, re.DOTALL)
        if content_m:
            activity['content'] = content_m.group(1).strip()[:2000]  # Cap at 2000 chars
        elif part.strip():
            activity['content'] = part.strip()[:2000]
        
        if activity.get('content'):
            activities.append(activity)
    
    return activities


def extract_affected_ci(prompt_text: str) -> Optional[str]:
    """Extract affected CI from [AFFECTED CI START]...[AFFECTED CI END] section."""
    m = re.search(r'\[AFFECTED CI START\](.*?)\[AFFECTED CI END\]', prompt_text, re.DOTALL)
    if m:
        val = m.group(1).strip().replace('\\n', '\n').strip()
        if val and 'no information' not in val.lower():
            return val
    return None


def extract_impacted_services(prompt_text: str) -> Optional[str]:
    """Extract impacted services from [IMPACTED SERVICE START] section."""
    m = re.search(r'\[IMPACTED SERVICE START\](.*?)(?:\[IMPACTED SERVICE END\]|\\nTask SLA|\\nTotal number|$)', prompt_text, re.DOTALL)
    if m:
        val = m.group(1).strip().replace('\\n', '\n').strip()
        if val and 'no information' not in val.lower():
            return val
    return None


def extract_sla_info(prompt_text: str) -> Optional[Dict]:
    """Extract SLA information from [SLA START] section."""
    m = re.search(r'\[SLA(?:S)? START\](.*?)(?:Based on the given|Please consider|$)', prompt_text, re.DOTALL)
    if not m:
        return None
    
    sla_text = m.group(1).strip()
    if not sla_text or 'no information' in sla_text.lower():
        return None
    
    sla_info = {'raw': sla_text[:1000]}
    
    # Extract counts
    total_m = re.search(r'Total number of SLAs\s*[=:]\s*(\d+)', sla_text)
    if total_m:
        sla_info['total_slas'] = int(total_m.group(1))
    
    breached_m = re.search(r'Total number of Breached SLAs\s*[=:]\s*(\d+)', sla_text)
    if breached_m:
        sla_info['breached_slas'] = int(breached_m.group(1))
    
    return sla_info


def extract_urgency_impact(prompt_text: str) -> Dict[str, Optional[str]]:
    """Extract urgency and impact separately if available."""
    result = {'urgency': None, 'impact': None}
    
    # Sometimes explicit: "urgency and impact: 3 - Moderate"
    # The priority line often has this combined
    priority_text = extract_priority(prompt_text) or ''
    
    # Try to find separate urgency/impact
    urg_m = re.search(r'[Uu]rgency:\s*(.+?)(?:\\n|\n|,|$)', prompt_text)
    if urg_m:
        result['urgency'] = urg_m.group(1).strip()
    
    imp_m = re.search(r'[Ii]mpact:\s*(.+?)(?:\\n|\n|,|$)', prompt_text)
    if imp_m:
        val = imp_m.group(1).strip()
        # Don't pick up the "urgency and impact:" combined line
        if 'urgency' not in val.lower():
            result['impact'] = val
    
    return result


def extract_data_extraction_ids(prompt_text: str) -> List[str]:
    """Extract DATA_EXTRACTION_* masked identifiers."""
    return list(set(re.findall(r'DATA_EXTRACTION_[A-Za-z0-9]+', prompt_text)))


def extract_severity(prompt_text: str) -> Optional[str]:
    """Extract severity from prompt (e.g., 'Severity of incident based on urgency and impacts: 4 - Low')."""
    patterns = [
        r'Severity of incident based on urgency and [Ii]mpact[s]?:\s*(.+?)(?:\\n|\n|$)',
        r'Severity:\s*(.+?)(?:\\n|\n|,|$)',
    ]
    for pat in patterns:
        m = re.search(pat, prompt_text)
        if m:
            val = m.group(1).strip().split('\\n')[0].strip()
            if val and len(val) >= 1:
                return val
    return None


def extract_state(prompt_text: str) -> Optional[str]:
    """Extract incident state from prompt."""
    patterns = [
        r'[Ss]tate\s*[:=]\s*(.+?)(?:\\n|\n|,|$)',
        r'in state\s+(\w+)',
    ]
    for pat in patterns:
        m = re.search(pat, prompt_text)
        if m:
            val = m.group(1).strip()
            if val and len(val) >= 2:
                return val
    return None


def extract_incident_number(prompt_text: str) -> Optional[str]:
    """Extract incident number (INC...) from prompt."""
    m = re.search(r'(INC\d{5,10})', prompt_text)
    if m:
        return m.group(1)
    return None


def extract_error_messages(prompt_text: str) -> Optional[str]:
    """Extract error messages from prompt text."""
    patterns = [
        r'[Ee]rror[:\s]+(.+?)(?:\\n|\n|\[ACTIVITY_START\])',
        r'[Ee]rror\s+(?:message|code|ID)[:\s]+(.+?)(?:\\n|\n|$)',
        r'Exception[:\s]+(.+?)(?:\\n|\n|$)',
    ]
    errors = []
    for pat in patterns:
        for m in re.finditer(pat, prompt_text):
            val = m.group(1).strip()[:300]
            if val and len(val) > 3 and val.lower() not in ('none', 'n/a', 'no'):
                errors.append(val)
    return '; '.join(errors[:3]) if errors else None


def extract_kb_references(prompt_text: str, response_text: str) -> List[str]:
    """Extract KB article references from prompt and response."""
    combined = prompt_text + '\n' + response_text
    kb_refs = set()
    # KB article IDs like KB0012345
    for m in re.finditer(r'(KB\d{4,10})', combined):
        kb_refs.add(m.group(1))
    # "knowledge" or "Knowledge Article" references
    for m in re.finditer(r'[Kk]nowledge\s*(?:[Aa]rticle|[Bb]ase)?\s*[:=]?\s*([A-Z0-9\-]+)', combined):
        val = m.group(1).strip()
        if len(val) > 2:
            kb_refs.add(val)
    return list(kb_refs)


def extract_breach_info(prompt_text: str) -> Optional[Dict]:
    """Extract SLA breach details from prompt."""
    breach_info = {}
    # "Breached SLA Name" / "Latest Breached SLA"
    m = re.search(r'[Bb]reached SLA\s*(?:Name)?\s*[-:=]\s*(.+?)(?:\\n|\n|$)', prompt_text)
    if m:
        breach_info['breached_sla_name'] = m.group(1).strip()[:200]
    # "SLA Breach Time"
    m = re.search(r'SLA Breach Time\s*[:=]\s*(.+?)(?:\\n|\n|$)', prompt_text)
    if m:
        breach_info['breach_time'] = m.group(1).strip()[:100]
    # "SLA Breached : true/false"
    m = re.search(r'SLA Breached\s*[:=]\s*(true|false)', prompt_text, re.IGNORECASE)
    if m:
        breach_info['sla_breached'] = m.group(1).lower() == 'true'
    return breach_info if breach_info else None


# ============================================================
# Response field extractors
# ============================================================

def parse_response(response_text: str) -> Dict[str, Any]:
    """Parse the response JSON to extract model output fields."""
    if not response_text or response_text.strip().lower() == 'none':
        return {}
    
    try:
        resp = json.loads(response_text)
    except json.JSONDecodeError:
        # Try to fix common issues
        try:
            resp = json.loads(response_text.replace("'", '"'))
        except:
            return {'raw_response': response_text[:2000]}
    
    model_output_str = resp.get('model_output', '')
    if not model_output_str:
        return {'raw_response': str(resp)[:2000]}
    
    # model_output is a JSON string itself
    try:
        model_output = json.loads(model_output_str)
    except json.JSONDecodeError:
        # Try to extract fields with regex from the string
        return parse_model_output_regex(model_output_str)
    
    return model_output


def parse_model_output_regex(text: str) -> Dict[str, str]:
    """Fallback: extract fields from model_output string using regex."""
    result = {}
    
    # Common fields in response
    for field in ['Issue', 'Key Actions Taken', 'Resolution', 'Breached SLAs',
                  'SLA Stat', 'Affected CIs', 'Impacted Services',
                  'Affected CIs and Impacted Services', 'Impacted Services/CIs',
                  'Service Level Agreement', 'Notification', 'Time Left',
                  'Next SLA Breach', 'Latest Breached SLA']:
        # Pattern: "field": "value" or "field": [...]
        pattern = rf'"{re.escape(field)}"\s*:\s*("(?:[^"\\]|\\.)*"|\[.*?\]|\{{.*?\}})'
        m = re.search(pattern, text, re.DOTALL)
        if m:
            try:
                result[field] = json.loads(m.group(1))
            except:
                result[field] = m.group(1).strip('"')
    
    if not result:
        result['raw_model_output'] = text[:2000]
    
    return result


# ============================================================
# Main extraction logic
# ============================================================

def extract_one_record(record: Dict) -> Dict[str, Any]:
    """
    Extract structured fields from a single raw record.
    
    Returns a dict with all extracted fields.
    """
    prompt = str(record.get('prompt', '') or '')
    response = str(record.get('response', '') or '')
    version = str(record.get('skill_application_version', '') or '')
    
    # --- Extract from prompt ---
    short_desc = extract_short_description(prompt)
    description = extract_description(prompt)
    priority = extract_priority(prompt)
    activities = extract_activities(prompt)
    affected_ci = extract_affected_ci(prompt)
    impacted_services = extract_impacted_services(prompt)
    sla_info = extract_sla_info(prompt)
    urg_imp = extract_urgency_impact(prompt)
    data_extraction_ids = extract_data_extraction_ids(prompt)
    severity = extract_severity(prompt)
    state = extract_state(prompt)
    incident_number = extract_incident_number(prompt)
    error_messages = extract_error_messages(prompt)
    kb_articles = extract_kb_references(prompt, response)
    breach_info = extract_breach_info(prompt)
    
    # --- Extract from response ---
    response_fields = parse_response(response)
    
    # --- Derive additional fields from activities ---
    work_notes = [a for a in activities if a.get('type') == 'work_notes']
    comments = [a for a in activities if a.get('type') == 'comments']
    
    # Build output record — ALL target fields present (empty if not found)
    extracted = {
        # Metadata
        'sys_id': record.get('sys_id'),
        'skill_application_version': version,
        'model': record.get('model'),
        'status': record.get('status'),
        'sys_created_on': record.get('sys_created_on'),
        'source_log_created_on': record.get('source_log_created_on'),
        'source_log': record.get('source_log'),
        
        # From prompt — core fields
        'short_description': short_desc,
        'description': description,
        'priority': priority,
        'severity': severity,
        'urgency': urg_imp.get('urgency'),
        'impact': urg_imp.get('impact'),
        'state': state,
        'incident_number': incident_number,
        'affected_ci': affected_ci,
        'impacted_services': impacted_services,
        'error_messages': error_messages,
        'sla_info': sla_info,
        'breach_info': breach_info,
        'activities': activities,
        'work_notes_count': len(work_notes),
        'comments_count': len(comments),
        'total_activities': len(activities),
        'data_extraction_ids': data_extraction_ids,
        'kb_articles': kb_articles,
        
        # From response (LLM-generated summary)
        'issue_summary': response_fields.get('Issue'),
        'key_actions_taken': response_fields.get('Key Actions Taken'),
        'resolution': response_fields.get('Resolution'),
        'breached_slas': response_fields.get('Breached SLAs'),
        'sla_stat': response_fields.get('SLA Stat'),
        'affected_cis_response': response_fields.get('Affected CIs') or response_fields.get('Affected CIs and Impacted Services'),
        'impacted_services_response': response_fields.get('Impacted Services') or response_fields.get('Impacted Services/CIs'),
        'notification': response_fields.get('Notification'),
        'time_left': response_fields.get('Time Left'),
        'next_sla_breach': response_fields.get('Next SLA Breach') or response_fields.get('Latest Breached SLA'),
        'service_level_agreement': response_fields.get('Service Level Agreement'),
        
        # Fields not in raw data — empty defaults for pipeline consistency
        'category': None,
        'subcategory': None,
        'assignment_group': None,
        'assigned_to': None,
        'resolved_by': None,
        'caller_id': None,
        'opened_by': None,
        'contact_type': None,
        'location': None,
        'department': None,
        'opened_at': None,
        'resolved_at': None,
        'closed_at': None,
        'close_notes': None,
        'resolution_code': None,
        'root_cause': None,
        'workaround': None,
        'related_kb_articles': kb_articles,
        'sla_breach': breach_info.get('sla_breached') if breach_info else None,
        'sla_due': None,
        'reassignment_count': None,
        'escalated': None,
        
        # Quality indicators
        'prompt_length': len(prompt),
        'response_length': len(response),
        'has_short_description': short_desc is not None,
        'has_description': description is not None,
        'has_priority': priority is not None,
        'has_severity': severity is not None,
        'has_state': state is not None,
        'has_error_messages': error_messages is not None,
        'has_kb_articles': len(kb_articles) > 0,
        'has_breach_info': breach_info is not None,
        'has_activities': len(activities) > 0,
        'has_issue_summary': response_fields.get('Issue') is not None,
        'response_is_none': response.strip().lower() == 'none',
    }
    
    # Compute extraction quality score (0-12)
    score = 0
    if short_desc: score += 3
    if description: score += 2
    if priority: score += 2
    if activities: score += 1
    if response_fields.get('Issue'): score += 2
    if severity: score += 1
    if error_messages: score += 0.5
    if kb_articles: score += 0.5
    extracted['extraction_quality_score'] = score
    
    return extracted


def process_customer(customer_name: str) -> Dict:
    """Process all records for one customer."""
    input_file = os.path.join(RAW_DATA_DIR, customer_name, 'raw_incidents.json')
    output_dir = os.path.join(EXTRACTED_DIR, customer_name)
    output_file = os.path.join(output_dir, 'extracted_incidents.json')
    
    stats = {
        'customer': customer_name,
        'input_records': 0,
        'extracted_records': 0,
        'high_quality': 0,  # score >= 7
        'medium_quality': 0, # score 4-6
        'low_quality': 0,    # score < 4
        'error': None
    }
    
    if not os.path.exists(input_file):
        stats['error'] = 'No raw data file'
        return stats
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
    except Exception as e:
        stats['error'] = f'Failed to read: {e}'
        return stats
    
    records = raw_data.get('records', [])
    stats['input_records'] = len(records)
    
    if not records:
        stats['error'] = 'No records in file'
        return stats
    
    # Extract each record
    extracted_records = []
    for rec in records:
        try:
            extracted = extract_one_record(rec)
            extracted['customer'] = customer_name
            extracted_records.append(extracted)
            
            score = extracted['extraction_quality_score']
            if score >= 7:
                stats['high_quality'] += 1
            elif score >= 4:
                stats['medium_quality'] += 1
            else:
                stats['low_quality'] += 1
        except Exception as e:
            # Don't skip — save what we can
            extracted_records.append({
                'customer': customer_name,
                'sys_id': rec.get('sys_id'),
                'extraction_error': str(e),
                'extraction_quality_score': 0
            })
            stats['low_quality'] += 1
    
    stats['extracted_records'] = len(extracted_records)
    
    # Save
    os.makedirs(output_dir, exist_ok=True)
    output_data = {
        'customer': customer_name,
        'extraction_date': datetime.now().isoformat(),
        'extraction_method': 'rule_based_v2',
        'record_count': len(extracted_records),
        'quality_stats': {
            'high': stats['high_quality'],
            'medium': stats['medium_quality'],
            'low': stats['low_quality']
        },
        'records': extracted_records
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    return stats


def run(customers: List[str] = None):
    """
    Run extraction for all customers with raw data.
    If customers list is None, auto-discover from raw_data/ folder.
    """
    print("=" * 70)
    print("RULE-BASED FIELD EXTRACTION — V2 Pipeline")
    print("=" * 70)
    
    # Auto-discover customers from raw_data/
    if customers is None:
        if not os.path.exists(RAW_DATA_DIR):
            print(f"ERROR: {RAW_DATA_DIR} does not exist. Run save_raw_incidents_v2.py first.")
            return
        customers = sorted([
            d for d in os.listdir(RAW_DATA_DIR) 
            if os.path.isdir(os.path.join(RAW_DATA_DIR, d)) and not d.startswith('_')
        ])
    
    print(f"Customers to process: {len(customers)}")
    print(f"Input: {RAW_DATA_DIR}")
    print(f"Output: {EXTRACTED_DIR}")
    print("=" * 70)
    
    all_stats = []
    all_extracted = []
    
    for idx, customer in enumerate(customers, 1):
        print(f"[{idx}/{len(customers)}] {customer}...", end=' ')
        
        stats = process_customer(customer)
        all_stats.append(stats)
        
        if stats.get('error'):
            print(f"ERROR: {stats['error']}")
        else:
            print(f"{stats['extracted_records']} records "
                  f"(H:{stats['high_quality']} M:{stats['medium_quality']} L:{stats['low_quality']})")
            
            # Load extracted records for master file
            ext_file = os.path.join(EXTRACTED_DIR, customer, 'extracted_incidents.json')
            try:
                with open(ext_file, 'r') as f:
                    ext_data = json.load(f)
                all_extracted.extend(ext_data.get('records', []))
            except:
                pass
    
    # Save master file (all customers combined)
    os.makedirs(EXTRACTED_DIR, exist_ok=True)
    master_data = {
        'extraction_date': datetime.now().isoformat(),
        'extraction_method': 'rule_based_v2',
        'total_customers': len(customers),
        'total_records': len(all_extracted),
        'records': all_extracted
    }
    
    with open(MASTER_FILE, 'w', encoding='utf-8') as f:
        json.dump(master_data, f, indent=2, ensure_ascii=False)
    
    # Save extraction summary
    summary_file = os.path.join(EXTRACTED_DIR, '_extraction_summary.json')
    summary = {
        'extraction_date': datetime.now().isoformat(),
        'total_customers': len(customers),
        'total_records': len(all_extracted),
        'customers_with_data': sum(1 for s in all_stats if s.get('extracted_records', 0) > 0),
        'total_high_quality': sum(s.get('high_quality', 0) for s in all_stats),
        'total_medium_quality': sum(s.get('medium_quality', 0) for s in all_stats),
        'total_low_quality': sum(s.get('low_quality', 0) for s in all_stats),
        'per_customer': all_stats
    }
    
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    # Print summary
    print("\n" + "=" * 70)
    print("EXTRACTION SUMMARY")
    print("=" * 70)
    print(f"Total customers: {len(customers)}")
    print(f"Customers with data: {summary['customers_with_data']}")
    print(f"Total records extracted: {len(all_extracted)}")
    print(f"Quality distribution:")
    print(f"  High (7-10):   {summary['total_high_quality']}")
    print(f"  Medium (4-6):  {summary['total_medium_quality']}")
    print(f"  Low (0-3):     {summary['total_low_quality']}")
    print(f"\nMaster file: {MASTER_FILE}")
    print(f"Summary: {summary_file}")
    print("=" * 70)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--customer':
        # Process single customer
        customer = sys.argv[2]
        stats = process_customer(customer)
        print(json.dumps(stats, indent=2))
    else:
        run()
