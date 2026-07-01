"""
Generate Decoy KB Articles — KB & Relationships Pipeline (Step A3)
==================================================================
For each real KB article, generates 2 hard-negative decoy articles using GPT-5.2:
  1. Category-match decoy: Same category+subcategory, different root cause entirely
  2. Symptom-overlap decoy: Overlapping symptoms but different resolution

Decoys are designed to test retrieval precision — a good agent must distinguish
between superficially similar but contextually different articles.

Input:  kb_data/_kb_articles_real.json
Output: kb_data/_kb_articles_decoy.json
        kb_data/_kb_articles_all.json  (real + decoy, shuffled)

Run on AIDE:
  python generate_kb_decoys.py              # Full run
  python generate_kb_decoys.py --test       # Test with 5 real articles
  python generate_kb_decoys.py --resume     # Resume from checkpoint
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
KB_DATA_DIR = os.path.join(BASE_DIR, 'kb_data')
REAL_ARTICLES_FILE = os.path.join(KB_DATA_DIR, '_kb_articles_real.json')
DECOY_OUTPUT_FILE = os.path.join(KB_DATA_DIR, '_kb_articles_decoy.json')
ALL_OUTPUT_FILE = os.path.join(KB_DATA_DIR, '_kb_articles_all.json')
DECOY_MAP_FILE = os.path.join(KB_DATA_DIR, '_kb_decoy_map.json')
PROGRESS_FILE = os.path.join(KB_DATA_DIR, '_decoy_gen_progress.json')

# ============================================================
# LLM Config
# ============================================================
MODEL_NAME = 'gpt-5.2'
RATE_LIMIT_DELAY = 1.0
MAX_RETRIES = 3

# KB ID counter (start after real articles)
DECOY_KB_COUNTER = {'value': 500000}


def generate_decoy_kb_id() -> str:
    DECOY_KB_COUNTER['value'] += 1
    return f"KB{DECOY_KB_COUNTER['value']:07d}"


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
# Decoy prompts
# ============================================================
DECOY_SYSTEM_PROMPT = """You are an expert ITSM Knowledge Base author creating realistic decoy KB articles for a retrieval benchmark.

A "decoy" article is one that looks similar to a real KB article but describes a DIFFERENT problem with a DIFFERENT resolution.
The decoy must be:
- Realistic and self-consistent (reads like a real KB article)
- In the same category/subcategory as the real article
- Similar enough to be confusing (overlapping keywords, similar symptoms)
- Different enough in ROOT CAUSE and RESOLUTION to be clearly wrong for the real article's incidents

Write like a real ServiceNow KB author. All identifiers must be generic/dummy values."""

CATEGORY_MATCH_PROMPT = """Create a DECOY KB article that is in the SAME category/subcategory as the real article below, but describes a COMPLETELY DIFFERENT problem.

REAL ARTICLE (for reference — your decoy must NOT solve this problem):
  Title: {title}
  Category: {category} / {subcategory}
  Symptoms: {symptoms}
  Cause: {cause}
  Resolution: {resolution}

YOUR TASK: Create a KB article in {category}/{subcategory} about a DIFFERENT problem.
- The decoy should share some keywords with the real article (same technology domain)
- But the root cause and resolution must be COMPLETELY different
- A support agent looking at the real article's incidents should NOT find your decoy helpful

RESPOND WITH EXACTLY THIS JSON FORMAT:
{{
  "title": "Decoy article title",
  "symptoms": ["Symptom 1", "Symptom 2", "..."],
  "cause": "Different root cause explanation",
  "resolution": "Different step-by-step resolution",
  "workaround": "Temporary fix or empty string",
  "environment": {{
    "affected_software": ["..."],
    "affected_os": ["..."],
    "not_affected": ["..."]
  }},
  "keywords": ["keyword1", "keyword2", "..."]
}}

Return ONLY the JSON object."""

SYMPTOM_OVERLAP_PROMPT = """Create a DECOY KB article with OVERLAPPING SYMPTOMS but a DIFFERENT root cause and resolution.

REAL ARTICLE (for reference):
  Title: {title}
  Category: {category} / {subcategory}
  Symptoms: {symptoms}
  Cause: {cause}
  Resolution: {resolution}

YOUR TASK: Create a KB article where:
- At least 2 symptoms OVERLAP with the real article (similar error messages, similar behaviors)
- But the ROOT CAUSE is completely different
- And the RESOLUTION is completely different
- This makes it a "hard negative" — it looks relevant but would NOT solve the real problem

RESPOND WITH EXACTLY THIS JSON FORMAT:
{{
  "title": "Decoy article title",
  "symptoms": ["At least 2 should overlap with the real article's symptoms", "..."],
  "cause": "DIFFERENT root cause",
  "resolution": "DIFFERENT resolution steps",
  "workaround": "Temporary fix or empty string",
  "environment": {{
    "affected_software": ["..."],
    "affected_os": ["..."],
    "not_affected": ["..."]
  }},
  "keywords": ["keyword1", "keyword2", "..."]
}}

Return ONLY the JSON object."""


def generate_metadata() -> Dict:
    """Generate realistic article metadata."""
    days_ago = random.randint(30, 730)
    publish_date = (datetime.now() - timedelta(days=days_ago)).strftime('%Y-%m-%d')
    update_days_ago = random.randint(0, days_ago)
    last_updated = (datetime.now() - timedelta(days=update_days_ago)).strftime('%Y-%m-%d')
    views = random.randint(10, 400)
    helpful_count = int(views * random.uniform(0.10, 0.35))
    author = random.choice(AUTHORS)
    return {
        'publish_date': publish_date,
        'last_updated': last_updated,
        'author': author,
        'views': views,
        'helpful_count': helpful_count,
    }


def generate_one_decoy(aide_client, real_article: Dict, decoy_type: str) -> Optional[Dict]:
    """Generate a single decoy KB article."""
    title = real_article.get('title', '')
    category = real_article.get('category', '')
    subcategory = real_article.get('subcategory', '')
    symptoms = json.dumps(real_article.get('symptoms', []), ensure_ascii=False)
    cause = real_article.get('cause', '')
    resolution = real_article.get('resolution', '')[:500]

    if decoy_type == 'category_match':
        prompt_template = CATEGORY_MATCH_PROMPT
    else:
        prompt_template = SYMPTOM_OVERLAP_PROMPT

    user_msg = prompt_template.format(
        title=title,
        category=category,
        subcategory=subcategory,
        symptoms=symptoms,
        cause=cause,
        resolution=resolution,
    )

    messages = [
        {"role": "system", "content": [{"type": "text", "text": DECOY_SYSTEM_PROMPT}]},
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
                    "temperature": 0.6,
                    "max_completion_tokens": 1500,
                }
            )

            content = extract_content_from_response(response)
            parsed = parse_json_from_response(content)

            if parsed and isinstance(parsed, dict) and 'title' in parsed:
                metadata = generate_metadata()
                decoy_id = generate_decoy_kb_id()

                # Determine article_type — decoys get same distribution
                article_types = ['Known Error', 'How-To', 'Troubleshooting', 'FAQ']
                article_type = random.choices(article_types, weights=[0.40, 0.25, 0.25, 0.10], k=1)[0]

                decoy = {
                    'kb_id': decoy_id,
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
                    'is_decoy': True,
                    'decoy_for': real_article.get('kb_id', ''),
                    'decoy_type': decoy_type,
                    'referenced_by_incidents': [],
                }
                return decoy

        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                print(f"FAILED ({str(e)[:60]})")

    return None


# ============================================================
# Main
# ============================================================
def run(test_mode: bool = False, resume: bool = False):
    print("=" * 70)
    print("DECOY KB ARTICLE GENERATION — Step A3")
    print("=" * 70)
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Load real articles
    if not os.path.exists(REAL_ARTICLES_FILE):
        print(f"  ERROR: Real articles not found: {REAL_ARTICLES_FILE}")
        print("  Run generate_kb_articles.py first (Step A2)")
        sys.exit(1)

    with open(REAL_ARTICLES_FILE, 'r') as f:
        real_articles = json.load(f)
    print(f"  Loaded {len(real_articles)} real KB articles")

    # Resume support
    existing_decoys = []
    done_real_ids = set()
    if resume and os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, 'r') as f:
            progress = json.load(f)
        existing_decoys = progress.get('decoys', [])
        done_real_ids = set(d.get('decoy_for', '') for d in existing_decoys)
        print(f"  Resuming: {len(existing_decoys)} decoys already generated "
              f"({len(done_real_ids)} real articles covered)")

    remaining = [a for a in real_articles if a.get('kb_id', '') not in done_real_ids]
    if test_mode:
        remaining = remaining[:5]
        print(f"  TEST MODE: generating decoys for only {len(remaining)} articles")

    total_to_generate = len(remaining) * 2  # 2 decoys per real article
    print(f"  To generate: {total_to_generate} decoys ({len(remaining)} real articles × 2)")

    # Initialize AIDE
    try:
        from aide import AIDE
        aide_client = AIDE()
        print("  AIDE client initialized\n")
    except Exception as e:
        print(f"  ERROR: Cannot initialize AIDE client: {e}")
        sys.exit(1)

    # Generate decoys
    decoys = list(existing_decoys)
    decoy_map = {}  # real_kb_id → [decoy_kb_id, ...]
    success = 0
    fail = 0

    for i, real_article in enumerate(remaining):
        real_id = real_article.get('kb_id', '?')
        real_title = real_article.get('title', '?')[:50]

        print(f"  [{len(done_real_ids) + i + 1}/{len(real_articles)}] {real_id} — \"{real_title}\"")

        decoy_ids_for_real = []

        # Decoy 1: Category-match
        print(f"    Decoy 1 (category-match)...", end=' ')
        d1 = generate_one_decoy(aide_client, real_article, 'category_match')
        if d1:
            decoys.append(d1)
            decoy_ids_for_real.append(d1['kb_id'])
            success += 1
            print(f"OK — \"{d1.get('title', '?')[:40]}\"")
        else:
            fail += 1
            print("FAILED")

        time.sleep(RATE_LIMIT_DELAY)

        # Decoy 2: Symptom-overlap
        print(f"    Decoy 2 (symptom-overlap)...", end=' ')
        d2 = generate_one_decoy(aide_client, real_article, 'symptom_overlap')
        if d2:
            decoys.append(d2)
            decoy_ids_for_real.append(d2['kb_id'])
            success += 1
            print(f"OK — \"{d2.get('title', '?')[:40]}\"")
        else:
            fail += 1
            print("FAILED")

        decoy_map[real_id] = decoy_ids_for_real

        # Checkpoint every 20 real articles
        if (i + 1) % 20 == 0:
            with open(PROGRESS_FILE, 'w') as f:
                json.dump({'decoys': decoys, 'timestamp': datetime.now().isoformat()}, f,
                          indent=2, ensure_ascii=False)
            print(f"  --- Checkpoint: {len(decoys)} decoys saved ---")

        time.sleep(RATE_LIMIT_DELAY)

    # Save decoy articles
    os.makedirs(KB_DATA_DIR, exist_ok=True)
    with open(DECOY_OUTPUT_FILE, 'w') as f:
        json.dump(decoys, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved {len(decoys)} decoy KB articles: {DECOY_OUTPUT_FILE}")

    # Save decoy map
    with open(DECOY_MAP_FILE, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'total_real': len(real_articles),
            'total_decoys': len(decoys),
            'mapping': decoy_map,
        }, f, indent=2, ensure_ascii=False)
    print(f"  Saved decoy map: {DECOY_MAP_FILE}")

    # Create combined corpus (real + decoy, shuffled)
    all_articles = real_articles + decoys
    random.shuffle(all_articles)
    with open(ALL_OUTPUT_FILE, 'w') as f:
        json.dump(all_articles, f, indent=2, ensure_ascii=False)
    print(f"  Saved combined corpus ({len(all_articles)} articles): {ALL_OUTPUT_FILE}")

    # Clean up progress
    if os.path.exists(PROGRESS_FILE):
        os.remove(PROGRESS_FILE)

    # Statistics
    print(f"\n  Generation Summary:")
    print(f"    Real articles: {len(real_articles)}")
    print(f"    Decoys generated: {success}")
    print(f"    Decoys failed: {fail}")
    print(f"    Total corpus: {len(all_articles)}")
    print(f"    Real:Decoy ratio: 1:{len(decoys)/len(real_articles):.1f}")

    # Type breakdown
    type_counts = defaultdict(int)
    for d in decoys:
        type_counts[d.get('decoy_type', '?')] += 1
    print(f"\n  Decoy types:")
    for dt, cnt in type_counts.items():
        print(f"    {dt}: {cnt}")

    print(f"\n  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    return decoys


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Generate Decoy KB Articles (Step A3)')
    parser.add_argument('--test', action='store_true', help='Test mode: 5 real articles')
    parser.add_argument('--resume', action='store_true', help='Resume from checkpoint')
    args = parser.parse_args()

    run(test_mode=args.test, resume=args.resume)
