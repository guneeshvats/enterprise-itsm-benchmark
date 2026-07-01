"""
Generate Real KB Articles — KB & Relationships Pipeline (Step A2)
=================================================================
For each unique KB article ID from the rationalization step, generates
a full, realistic ServiceNow Knowledge Base article using GPT-5.2.

The LLM receives 2-3 representative incidents that reference the KB
and produces a complete article with title, symptoms, cause, resolution,
workaround, environment, and keywords.

Input:  kb_data/_kb_incident_mapping.json
        ../data_generation_v2/synthetic_data/_synthetic_dataset_kb.json
Output: kb_data/_kb_articles_real.json

Run on AIDE:
  python generate_kb_articles.py              # Full run
  python generate_kb_articles.py --test       # Test with 5 articles
  python generate_kb_articles.py --resume     # Resume from checkpoint
"""

import os
import sys
import json
import time
import random
import traceback
from datetime import datetime, timedelta
from collections import defaultdict
from typing import Dict, List, Any, Optional


# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_GEN_DIR = os.path.join(os.path.dirname(BASE_DIR), 'incident_data_generation_v2')
SYNTHETIC_DIR = os.path.join(DATA_GEN_DIR, 'synthetic_data')
KB_DATA_DIR = os.path.join(BASE_DIR, 'kb_data')
MAPPING_FILE = os.path.join(KB_DATA_DIR, '_kb_incident_mapping.json')
DATASET_FILE = os.path.join(SYNTHETIC_DIR, '_synthetic_dataset_kb.json')
OUTPUT_FILE = os.path.join(KB_DATA_DIR, '_kb_articles_real.json')
PROGRESS_FILE = os.path.join(KB_DATA_DIR, '_kb_gen_progress.json')

# ============================================================
# LLM Config
# ============================================================
MODEL_NAME = 'gpt-5.2'
RATE_LIMIT_DELAY = 1.0
MAX_RETRIES = 3


# ============================================================
# KB Article types — distributed realistically
# ============================================================
ARTICLE_TYPES = ['Known Error', 'How-To', 'Troubleshooting', 'FAQ']
ARTICLE_TYPE_WEIGHTS = [0.40, 0.25, 0.25, 0.10]

# Author pool
AUTHORS = [
    'Desktop Support Team', 'Network Operations', 'Server Administration',
    'Application Support', 'Security Operations', 'Database Administration',
    'Service Desk', 'Infrastructure Team', 'Cloud Operations',
    'Identity & Access Management', 'Email Administration',
    'Change Management', 'Platform Engineering', 'End User Computing',
]


# ============================================================
# LLM helpers
# ============================================================
def extract_content_from_response(response) -> Optional[str]:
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


def parse_json_from_response(content: str) -> Optional[Any]:
    """Parse JSON from LLM response, handling code blocks."""
    if not content:
        return None
    content = content.strip()
    if content.startswith('```'):
        lines = content.split('\n')
        lines = lines[1:]
        if lines and lines[-1].strip() == '```':
            lines = lines[:-1]
        content = '\n'.join(lines).strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        import re
        match = re.search(r'\{[\s\S]*\}', content)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return None


# ============================================================
# Generation prompt
# ============================================================
KB_SYSTEM_PROMPT = """You are a senior ITSM Knowledge Base author with 15+ years of experience writing ServiceNow KB articles.
Your articles are used by L1/L2 support agents and end users to resolve incidents WITHOUT escalation.

Quality standards — every article MUST:
- **Symptoms**: List 3-6 SPECIFIC, observable symptoms (exact error messages, dialog text, event log entries, behaviors). Not vague descriptions like "application crashes" — instead: "Outlook displays 'APPCRASH' in Event Viewer with faulting module ntdll.dll"
- **Cause**: 2-4 sentences explaining the TECHNICAL root cause. Include the mechanism (e.g., "The COM add-in compatibility shim fails to allocate contiguous memory when the attachment exceeds the 5MB buffer threshold")
- **Resolution**: 5-10 NUMBERED steps with exact paths, commands, registry keys, or UI navigation. An L1 agent should be able to follow these without guessing. Include verification steps (e.g., "7. Verify by opening a >5MB attachment — Outlook should render it within 3 seconds")
- **Workaround**: A genuinely different quick fix (not just "restart the application"). If no reasonable workaround exists, say "No workaround available — follow full resolution"
- **Environment**: Be specific about affected versions/platforms AND what is NOT affected
- **Keywords**: 8-15 search terms including common misspellings, abbreviations, and error codes

Writing rules:
- Professional but accessible — define acronyms on first use
- Generic identifiers only (no real hostnames, IPs, employee names)
- The article must GENERALIZE across all referenced incidents — do not copy any single incident's text verbatim
- Resolution steps must be ACTIONABLE and TESTABLE — every step should change observable system state"""

KB_USER_PROMPT = """Create a Knowledge Base article for the following root cause pattern.

KB Article ID: {kb_id}
Category: {category}
Subcategory: {subcategory}
Article Type: {article_type}
Root Cause Pattern: {root_cause_description}

Here are {n_incidents} representative incidents that this KB article should cover:

{incidents_text}

RESPOND WITH EXACTLY THIS JSON FORMAT:
{{
  "title": "Clear, searchable title describing the problem",
  "symptoms": [
    "Symptom 1 — what the user/agent observes",
    "Symptom 2",
    "..."
  ],
  "cause": "1-3 sentence explanation of the root cause",
  "resolution": "Step-by-step resolution instructions (use numbered steps, include specific commands/paths where applicable)",
  "workaround": "Quick temporary fix or alternative (or empty string if none)",
  "environment": {{
    "affected_software": ["Software/system affected"],
    "affected_os": ["OS versions if applicable"],
    "not_affected": ["Systems NOT affected, if relevant"]
  }},
  "keywords": ["keyword1", "keyword2", "keyword3", "..."]
}}

Return ONLY the JSON object, nothing else."""


def build_incident_context(rec: Dict) -> str:
    """Build a rich incident context for KB generation — includes full resolution details."""
    parts = []
    parts.append(f"  Incident: {rec.get('number', '?')}")
    parts.append(f"  Priority: {rec.get('priority', '?')}")
    parts.append(f"  Short desc: {rec.get('short_description', '')}")

    desc = rec.get('description', '')
    if desc:
        parts.append(f"  Description: {desc[:500]}")

    rc = rec.get('root_cause', '')
    if rc:
        parts.append(f"  Root cause: {rc[:500]}")

    cn = rec.get('close_notes', '')
    if cn:
        parts.append(f"  Resolution applied: {cn[:500]}")

    em = rec.get('error_messages', '')
    if isinstance(em, list):
        em = '; '.join(str(e) for e in em)
    if em:
        parts.append(f"  Error messages: {em[:300]}")

    aci = rec.get('affected_ci', '')
    if aci:
        parts.append(f"  Affected CI: {aci[:150]}")

    ww = rec.get('workaround', '')
    if ww:
        parts.append(f"  Workaround used: {ww[:300]}")

    # Include work notes — these contain detailed troubleshooting steps
    wn = rec.get('work_notes', '')
    if isinstance(wn, list):
        wn = '\n    '.join(str(w) for w in wn[:3])  # First 3 work notes
    if wn:
        parts.append(f"  Troubleshooting notes: {wn[:400]}")

    return '\n'.join(parts)


def generate_metadata(category: str) -> Dict:
    """Generate realistic article metadata."""
    # Random publish date in the last 2 years
    days_ago = random.randint(30, 730)
    publish_date = (datetime.now() - timedelta(days=days_ago)).strftime('%Y-%m-%d')

    # Last updated: between publish and now
    update_days_ago = random.randint(0, days_ago)
    last_updated = (datetime.now() - timedelta(days=update_days_ago)).strftime('%Y-%m-%d')

    # Views and helpful counts correlate
    views = random.randint(20, 800)
    helpful_pct = random.uniform(0.15, 0.45)
    helpful_count = int(views * helpful_pct)

    # Author from pool, biased by category
    author = random.choice(AUTHORS)

    return {
        'publish_date': publish_date,
        'last_updated': last_updated,
        'author': author,
        'views': views,
        'helpful_count': helpful_count,
    }


def generate_one_kb_article(aide_client, kb_id: str, kb_info: Dict,
                            records: List[Dict]) -> Optional[Dict]:
    """Generate a single KB article using LLM."""
    category = kb_info.get('category', 'Software')
    subcategory = kb_info.get('subcategory', 'Application')
    root_cause_desc = kb_info.get('root_cause_description', '')
    incident_numbers = kb_info.get('incident_numbers', [])

    # Build number→record lookup
    num_to_rec = {r.get('number', ''): r for r in records}

    # Select representative incidents (max 3)
    selected_numbers = incident_numbers[:3] if len(incident_numbers) <= 3 else random.sample(incident_numbers, 3)
    selected_records = [num_to_rec[n] for n in selected_numbers if n in num_to_rec]

    if not selected_records:
        return None

    # Build incidents text
    incidents_text = '\n\n'.join(build_incident_context(r) for r in selected_records)

    # Choose article type
    article_type = random.choices(ARTICLE_TYPES, weights=ARTICLE_TYPE_WEIGHTS, k=1)[0]

    user_msg = KB_USER_PROMPT.format(
        kb_id=kb_id,
        category=category,
        subcategory=subcategory,
        article_type=article_type,
        root_cause_description=root_cause_desc,
        n_incidents=len(selected_records),
        incidents_text=incidents_text,
    )

    messages = [
        {"role": "system", "content": [{"type": "text", "text": KB_SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "text", "text": user_msg}]}
    ]

    for attempt in range(MAX_RETRIES):
        try:
            if attempt > 0:
                time.sleep(RATE_LIMIT_DELAY * (2 ** attempt))

            response = aide_client.call_llm(
                model=MODEL_NAME,
                payload={
                    "messages": messages,
                    "temperature": 0.4,
                    "max_completion_tokens": 2000,
                }
            )

            content = extract_content_from_response(response)
            parsed = parse_json_from_response(content)

            if parsed and isinstance(parsed, dict) and 'title' in parsed:
                # Assemble full article
                metadata = generate_metadata(category)
                article = {
                    'kb_id': kb_id,
                    'title': parsed.get('title', ''),
                    'category': category,
                    'subcategory': subcategory,
                    'article_type': article_type,
                    'symptoms': parsed.get('symptoms', []),
                    'cause': parsed.get('cause', ''),
                    'resolution': parsed.get('resolution', ''),
                    'workaround': parsed.get('workaround', ''),
                    'environment': parsed.get('environment', {}),
                    'keywords': parsed.get('keywords', []),
                    'publish_date': metadata['publish_date'],
                    'last_updated': metadata['last_updated'],
                    'author': metadata['author'],
                    'views': metadata['views'],
                    'helpful_count': metadata['helpful_count'],
                    'is_decoy': False,
                    'decoy_for': None,
                    'referenced_by_incidents': incident_numbers,
                    'root_cause_cluster': root_cause_desc,
                }
                return article

        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                print(f"FAILED ({str(e)[:60]})")
                traceback.print_exc()

    return None


# ============================================================
# Main
# ============================================================
def run(test_mode: bool = False, resume: bool = False):
    print("=" * 70)
    print("KB ARTICLE GENERATION — Step A2")
    print("=" * 70)
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Load mapping
    if not os.path.exists(MAPPING_FILE):
        print(f"  ERROR: Mapping file not found: {MAPPING_FILE}")
        print("  Run rationalize_kb_refs.py first (Step A1)")
        sys.exit(1)

    with open(MAPPING_FILE, 'r') as f:
        mapping_data = json.load(f)

    kb_articles_info = mapping_data.get('kb_articles', {})
    print(f"  Loaded {len(kb_articles_info)} KB article definitions")

    # Load dataset
    dataset_path = DATASET_FILE
    if not os.path.exists(dataset_path):
        # Fallback
        alt = os.path.join(SYNTHETIC_DIR, '_synthetic_dataset_fixed.json')
        if os.path.exists(alt):
            dataset_path = alt
        else:
            print(f"  ERROR: Dataset not found: {dataset_path}")
            sys.exit(1)

    with open(dataset_path, 'r') as f:
        raw = json.load(f)
    records = raw.get('records', raw) if isinstance(raw, dict) else raw
    print(f"  Loaded {len(records)} incident records")

    # Resume support
    existing_articles = []
    done_ids = set()
    if resume and os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, 'r') as f:
            progress = json.load(f)
        existing_articles = progress.get('articles', [])
        done_ids = set(a['kb_id'] for a in existing_articles)
        print(f"  Resuming: {len(done_ids)} articles already generated")

    # Filter to remaining
    remaining = {k: v for k, v in kb_articles_info.items() if k not in done_ids}
    if test_mode:
        remaining = dict(list(remaining.items())[:5])
        print(f"  TEST MODE: generating only {len(remaining)} articles")

    print(f"  To generate: {len(remaining)} articles")

    # Initialize AIDE
    try:
        from aide import AIDE
        aide_client = AIDE()
        print("  AIDE client initialized\n")
    except Exception as e:
        print(f"  ERROR: Cannot initialize AIDE client: {e}")
        sys.exit(1)

    # Generate articles
    articles = list(existing_articles)
    success = 0
    fail = 0

    for i, (kb_id, kb_info) in enumerate(remaining.items()):
        cat = kb_info.get('category', '?')
        subcat = kb_info.get('subcategory', '?')
        n_inc = kb_info.get('incident_count', 0)
        cluster_name = kb_info.get('cluster_name', '?')

        print(f"  [{len(done_ids) + i + 1}/{len(kb_articles_info)}] {kb_id} "
              f"({cat}/{subcat}, {n_inc} incidents) — {cluster_name[:60]}...", end=' ')

        article = generate_one_kb_article(aide_client, kb_id, kb_info, records)

        if article:
            articles.append(article)
            success += 1
            print(f"OK — \"{article.get('title', '?')[:50]}\"")
        else:
            fail += 1
            print("FAILED")

        # Checkpoint every 25 articles
        if (i + 1) % 25 == 0:
            with open(PROGRESS_FILE, 'w') as f:
                json.dump({'articles': articles, 'timestamp': datetime.now().isoformat()}, f,
                          indent=2, ensure_ascii=False)
            print(f"  --- Checkpoint: {len(articles)} articles saved ---")

        time.sleep(RATE_LIMIT_DELAY)

    # Save final output
    os.makedirs(KB_DATA_DIR, exist_ok=True)
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(articles, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved {len(articles)} real KB articles: {OUTPUT_FILE}")

    # Clean up progress file
    if os.path.exists(PROGRESS_FILE):
        os.remove(PROGRESS_FILE)

    # Statistics
    print(f"\n  Generation Summary:")
    print(f"    Total: {len(articles)}")
    print(f"    Success: {success}")
    print(f"    Failed: {fail}")

    # Category breakdown
    cat_counts = defaultdict(int)
    type_counts = defaultdict(int)
    for a in articles:
        cat_counts[a.get('category', '?')] += 1
        type_counts[a.get('article_type', '?')] += 1

    print(f"\n  By category:")
    for cat, cnt in sorted(cat_counts.items(), key=lambda x: -x[1]):
        print(f"    {cat}: {cnt}")

    print(f"\n  By article type:")
    for at, cnt in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"    {at}: {cnt}")

    print(f"\n  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    return articles


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Generate Real KB Articles (Step A2)')
    parser.add_argument('--test', action='store_true', help='Test mode: generate 5 articles')
    parser.add_argument('--resume', action='store_true', help='Resume from checkpoint')
    args = parser.parse_args()

    run(test_mode=args.test, resume=args.resume)
