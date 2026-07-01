"""
Quick script to generate P1-Critical incidents and merge into existing synthetic dataset.
Uses existing P2 seed incidents as reference patterns but generates P1-Critical versions.
"""

import os
import json
import time
from datetime import datetime
from aide import AIDE

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Find synthetic data
for base in [os.path.dirname(SCRIPT_DIR), SCRIPT_DIR]:
    candidate = os.path.join(base, "standardized_data", "synthetic_data", "synthetic_incidents.json")
    if os.path.exists(candidate):
        SYNTHETIC_FILE = candidate
        break
else:
    print("❌ Cannot find synthetic_incidents.json")
    exit(1)

SEED_DIR = os.path.join(os.path.dirname(os.path.dirname(SYNTHETIC_FILE)), "clusters", "seed_incidents")

def get_p2_cluster_files():
    """Find P2 cluster seed files to use as reference for P1 generation."""
    p2_files = []
    if os.path.exists(SEED_DIR):
        for f in os.listdir(SEED_DIR):
            if '_P2' in f and f.endswith('.json'):
                p2_files.append(os.path.join(SEED_DIR, f))
    # Also grab some P3 files for variety
    if len(p2_files) < 5:
        for f in os.listdir(SEED_DIR):
            if '_P3' in f and f.endswith('.json'):
                p2_files.append(os.path.join(SEED_DIR, f))
                if len(p2_files) >= 8:
                    break
    return p2_files


def generate_p1_incident(aide_client, category, subcategory, seed_descriptions, variation_idx):
    """Generate one P1-Critical incident."""
    
    system_message = """You are an expert ITSM synthetic data generator. Generate a P1-CRITICAL incident — the most severe type of IT incident causing enterprise-wide outage or critical business impact.

**P1-CRITICAL CHARACTERISTICS:**
- Enterprise-wide or multi-department impact
- No workaround available
- Business-critical system completely down
- Immediate executive attention required
- SLA: 1-4 hours resolution target
- Multiple teams engaged simultaneously
- Often involves war room / bridge call

**MANDATORY PII REPLACEMENT:**
- Names: "John Smith", "Jane Doe", "Robert Johnson", "Emily Davis", "Michael Wilson"
- Emails: "user1@company.com", "john.smith@company.com"
- Phones: "+1-555-0100", "555-1234"
- Locations: "Building A", "Data Center 1", "Main Campus"
- Companies: "ACME Corporation", "TechCorp Inc."
- IPs: 192.168.x.x, 10.0.x.x (private only)
- Servers: "PROD-SRV-01", "DB-SERVER-02"

Return ONLY valid JSON. No markdown, no code blocks."""

    user_message = f"""Generate 1 P1-CRITICAL synthetic incident for:
- Category: {category}
- Subcategory: {subcategory}  
- Priority: P1-Critical (1)
- This is variation {variation_idx + 1} — make it UNIQUE

Reference scenarios from this domain (but make yours MORE SEVERE — enterprise-wide outage level):
{chr(10).join(f'- {d}' for d in seed_descriptions[:3])}

Return this exact JSON structure with ALL 43 fields filled:
{{
  "metadata": {{
    "source_cluster": "{category}_{subcategory}_P1",
    "generation_date": "{datetime.now().isoformat()}",
    "is_synthetic": true,
    "generation_model": "gpt-5.2",
    "variation_index": {variation_idx}
  }},
  "incident_data": {{
    "short_description": "...",
    "detailed_description": "... (200+ words, P1 severity)",
    "category": "{category}",
    "subcategory": "{subcategory}",
    "priority": "P1-Critical (1)",
    "urgency": "1-High",
    "impact": "1-High",
    "severity": "1-Critical",
    "state": "Resolved",
    "closure_code": "Solved (Permanently)",
    "assignment_group": "...",
    "assigned_to": "John Smith",
    "resolved_by": "John Smith",
    "affected_user": "Jane Doe",
    "opened_by": "Jane Doe",
    "contact_type": "Phone",
    "location": "Building A - Floor 3",
    "department": "IT Department",
    "affected_ci": "PROD-SRV-01",
    "affected_ci_id": "AST-12345",
    "business_service": "...",
    "resolution_notes": "... (100+ words)",
    "root_cause": "...",
    "workaround": "...",
    "reasoning": "...",
    "evidence": "...",
    "error_messages": "...",
    "work_notes": [{{"date": "...", "type": "work_note", "content": "..."}}],
    "comments": [{{"date": "...", "type": "comment", "content": "..."}}],
    "activities": [{{"date": "...", "type": "created", "content": "..."}}],
    "steps_to_reproduce": ["1. ...", "2. ..."],
    "related_incidents": ["INC0012345"],
    "related_kb_articles": ["KB0005678"],
    "related_changes": [],
    "related_problems": ["PRB0000456"],
    "sla_breach": false,
    "sla_due": "2024-01-15T13:00:00Z",
    "reassignment_count": 1,
    "escalated": true,
    "escalation_count": 1,
    "opened_at": "2024-01-15T09:00:00Z",
    "resolved_at": "2024-01-15T12:30:00Z",
    "closed_at": "2024-01-15T13:00:00Z"
  }}
}}

Generate the complete JSON now:"""

    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_message}]},
        {"role": "user", "content": [{"type": "text", "text": user_message}]}
    ]

    for attempt in range(3):
        try:
            if attempt > 0:
                time.sleep(2 ** attempt)
            
            response = aide_client.call_llm(
                model="gpt-5.2",
                payload={
                    "messages": messages,
                    "temperature": 0.8,
                    "max_completion_tokens": 3000
                }
            )
            
            # Extract content
            content = None
            if isinstance(response, str):
                try:
                    response = json.loads(response)
                except:
                    content = response
            
            if isinstance(response, dict):
                if 'choices' in response:
                    choices = response.get('choices', [])
                    if choices and isinstance(choices[0], dict):
                        msg = choices[0].get('message', {})
                        if isinstance(msg, dict):
                            content = msg.get('content')
                if not content:
                    content = response.get('content') or response.get('text')
            
            if not content:
                continue
                
            content = content.strip()
            if content.startswith('```'):
                content = content.split('```')[1]
                if content.startswith('json'):
                    content = content[4:]
                content = content.strip()
            
            incident = json.loads(content)
            if 'incident_data' in incident:
                return incident
            
        except Exception as e:
            print(f"  ⚠️ Attempt {attempt+1} failed: {str(e)[:100]}")
    
    return None


def main():
    print("\n" + "="*60)
    print("GENERATING P1-CRITICAL INCIDENTS")
    print("="*60)
    
    aide = AIDE()
    
    # Load existing synthetic data
    with open(SYNTHETIC_FILE, 'r') as f:
        synthetic_data = json.load(f)
    
    existing_count = len(synthetic_data.get('records', []))
    print(f"✅ Loaded existing dataset: {existing_count} records")
    
    # Get P2 cluster files for reference
    p2_files = get_p2_cluster_files()
    print(f"📁 Found {len(p2_files)} reference cluster files")
    
    # Extract category/subcategory and descriptions from P2 seeds
    generation_targets = []
    for p2_file in p2_files:
        try:
            with open(p2_file, 'r') as f:
                cluster_data = json.load(f)
            
            seeds = cluster_data.get('seed_incidents', [])
            descriptions = []
            for s in seeds[:3]:
                if isinstance(s, dict):
                    d = s.get('incident_data', s)
                    desc = d.get('short_description', '')
                    if desc:
                        descriptions.append(desc)
            
            # Parse category/subcategory from filename
            fname = os.path.basename(p2_file).replace('.json', '')
            parts = fname.rsplit('_', 1)  # Split off priority
            if len(parts) == 2:
                cat_subcat = parts[0]
                # Try to split category from subcategory
                for known_cat in ['Software', 'Hardware', 'Network', 'Database', 'Cloud', 
                                  'Security', 'Request', 'Printing', 'Telephony', 'Mobile',
                                  'Identity', 'Backup', 'Inquiry', 'Service', 'Other']:
                    if cat_subcat.startswith(known_cat + '_'):
                        category = known_cat
                        if known_cat == 'Identity':
                            category = 'Identity/Access Management'
                        elif known_cat == 'Telephony':
                            category = 'Telephony/VoIP'
                        elif known_cat == 'Mobile':
                            category = 'Mobile Device Management'
                        elif known_cat == 'Backup':
                            category = 'Backup/Recovery'
                        elif known_cat == 'Inquiry':
                            category = 'Inquiry/Help'
                        elif known_cat == 'Service':
                            category = 'Service Disruption'
                        subcategory = cat_subcat[len(known_cat)+1:]
                        generation_targets.append({
                            'category': category,
                            'subcategory': subcategory,
                            'descriptions': descriptions
                        })
                        break
        except Exception as e:
            print(f"  ⚠️ Error reading {p2_file}: {e}")
    
    # Generate ~15 P1 incidents across different categories
    TARGET_P1 = 15
    if len(generation_targets) == 0:
        print("❌ No reference clusters found!")
        return
    
    print(f"\n🎯 Generating {TARGET_P1} P1-Critical incidents...")
    
    p1_incidents = []
    variation_idx = 0
    
    while len(p1_incidents) < TARGET_P1 and variation_idx < TARGET_P1 * 2:
        target = generation_targets[variation_idx % len(generation_targets)]
        cat = target['category']
        subcat = target['subcategory']
        
        print(f"\n  [{len(p1_incidents)+1}/{TARGET_P1}] Generating P1 for {cat}/{subcat} (variation {variation_idx+1})...")
        
        incident = generate_p1_incident(aide, cat, subcat, target['descriptions'], variation_idx)
        
        if incident:
            p1_incidents.append(incident)
            print(f"  ✅ Generated successfully")
        else:
            print(f"  ❌ Failed")
        
        variation_idx += 1
        time.sleep(1.5)
    
    print(f"\n✅ Generated {len(p1_incidents)} P1 incidents")
    
    # Merge into existing dataset
    synthetic_data['records'].extend(p1_incidents)
    synthetic_data['total_synthetic_records'] = len(synthetic_data['records'])
    synthetic_data['p1_addition_date'] = datetime.now().isoformat()
    synthetic_data['p1_records_added'] = len(p1_incidents)
    
    # Save
    with open(SYNTHETIC_FILE, 'w') as f:
        json.dump(synthetic_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Merged into dataset. New total: {len(synthetic_data['records'])} records")
    print(f"📁 Saved to: {SYNTHETIC_FILE}")
    print(f"\n🔄 Re-run validate_synthetic_dataset.py to see updated priority distribution")


if __name__ == "__main__":
    main()
