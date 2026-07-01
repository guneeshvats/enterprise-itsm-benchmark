"""
Generate Incident Relationships — KB & Relationships Pipeline (Step B1)
========================================================================
Identifies related incident pairs and builds problem groups using a
two-stage approach:
  1. Embedding pre-filter: Reuse Gemma3-12B embeddings from Stage 7 to find
     candidate pairs via cosine similarity within each category×subcategory group
  2. LLM classification: GPT-5.2 classifies each candidate pair into:
     - applicable_resolution: past incident's fix applies to this one
     - same_root_cause: identical underlying problem
     - duplicate: essentially the same incident
     - similar_but_different: DECOY — similar symptoms, different root cause
     - unrelated: no meaningful relationship

Then builds:
  - Problem groups (connected components from same_root_cause pairs)
  - Per-incident related index (ordered by relevance)

Input:  ../data_generation_v2/synthetic_data/_synthetic_dataset_kb.json
        ../data_generation_v2/clustered_data/_embeddings.npy
        ../data_generation_v2/clustered_data/_clustered_master.json
Output: relationship_data/_incident_relationships.json
        relationship_data/_problem_groups.json
        relationship_data/_related_index.json

Run on AIDE:
  python generate_relationships.py              # Full run
  python generate_relationships.py --test       # Test with 1 group
  python generate_relationships.py --resume     # Resume from checkpoint
  python generate_relationships.py --sim-threshold 0.55  # Custom threshold
"""

import os
import sys
import json
import time
import random
import traceback
from datetime import datetime
from collections import defaultdict, Counter
from typing import Dict, List, Any, Optional, Tuple, Set


# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_GEN_DIR = os.path.join(os.path.dirname(BASE_DIR), 'incident_data_generation_v2')
SYNTHETIC_DIR = os.path.join(DATA_GEN_DIR, 'synthetic_data')
CLUSTERED_DIR = os.path.join(DATA_GEN_DIR, 'clustered_data')
DATASET_FILE = os.path.join(SYNTHETIC_DIR, '_synthetic_dataset_kb.json')
EMBEDDINGS_FILE = os.path.join(CLUSTERED_DIR, '_embeddings.npy')
CLUSTERED_MASTER = os.path.join(CLUSTERED_DIR, '_clustered_master.json')

REL_DATA_DIR = os.path.join(BASE_DIR, 'relationship_data')
RELATIONSHIPS_FILE = os.path.join(REL_DATA_DIR, '_incident_relationships.json')
PROBLEM_GROUPS_FILE = os.path.join(REL_DATA_DIR, '_problem_groups.json')
RELATED_INDEX_FILE = os.path.join(REL_DATA_DIR, '_related_index.json')
PROGRESS_FILE = os.path.join(REL_DATA_DIR, '_rel_gen_progress.json')

# ============================================================
# Config
# ============================================================
MODEL_NAME = 'gpt-5.2'
RATE_LIMIT_DELAY = 0.8
MAX_RETRIES = 3
DEFAULT_SIM_THRESHOLD = 0.60  # Cosine similarity threshold for candidate pairs
BATCH_SIZE = 5  # Pairs per LLM call for efficiency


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
        # Try to find JSON object or array
        match = re.search(r'\{[\s\S]*\}', content)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        match = re.search(r'\[[\s\S]*\]', content)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return None


# ============================================================
# Embedding-based pre-filter
# ============================================================
def load_embeddings_and_build_index(records: List[Dict]) -> Optional[Dict]:
    """
    Compute Gemma3-12B embeddings for synthetic records via the vLLM endpoint.
    Returns a dense numpy matrix for cosine similarity computation.

    Falls back to TF-IDF if the vLLM endpoint is unavailable.
    """
    try:
        import numpy as np
        import requests
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    except ImportError:
        print("  WARNING: numpy/requests not available, falling back to TF-IDF")
        return _build_tfidf_index(records)

    # ── vLLM Embedding Config ──
    VLLM_URL = 'https://vllm-aide-default-d4ai001.dvt100.service-now.com/v1/embeddings'
    EMBEDDING_MODEL = 'tencent_KaLM_Embedding_Gemma3_12B_2511'
    BATCH_SIZE = 32
    DELAY = 0.5

    # Build text for embedding (same format as Stage 7)
    def build_text(rec):
        sd = rec.get('short_description', '') or ''
        desc = rec.get('description', '') or ''
        rc = rec.get('root_cause', '') or ''
        cn = rec.get('close_notes', '') or ''
        em = rec.get('error_messages', '')
        if isinstance(em, list):
            em = '; '.join(str(e) for e in em)
        em = em or ''
        parts = [p for p in [sd, desc, rc, cn, em] if p.strip()]
        return ' | '.join(parts)

    texts = [build_text(r) for r in records]
    total_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE
    all_embeddings = []

    print(f"  Computing Gemma3-12B embeddings for {len(texts)} synthetic records ({total_batches} batches)...")

    for i in range(0, len(texts), BATCH_SIZE):
        batch_num = i // BATCH_SIZE + 1
        batch_texts = texts[i:i + BATCH_SIZE]
        print(f"    [{batch_num}/{total_batches}] Embedding {len(batch_texts)} texts...", end=' ', flush=True)

        for attempt in range(3):
            try:
                payload = json.dumps({"model": EMBEDDING_MODEL, "input": batch_texts})
                headers = {'Content-Type': 'application/json'}
                resp = requests.post(VLLM_URL, headers=headers, data=payload, timeout=120, verify=False)
                resp.raise_for_status()
                data = sorted(resp.json().get('data', []), key=lambda x: x.get('index', 0))
                embeddings = [item['embedding'] for item in data]
                all_embeddings.extend(embeddings)
                print(f"OK (dim={len(embeddings[0])})")
                break
            except Exception as e:
                if attempt < 2:
                    print(f"retry ({e})...", end=' ', flush=True)
                    time.sleep(3)
                else:
                    print(f"FAILED: {e}")
                    print("  Falling back to TF-IDF...")
                    return _build_tfidf_index(records)

        if batch_num < total_batches:
            time.sleep(DELAY)

    emb_matrix = np.array(all_embeddings)
    # L2 normalize for cosine similarity
    norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    emb_matrix = emb_matrix / norms

    print(f"  Embedding matrix: {emb_matrix.shape}")
    return {
        'matrix': emb_matrix,
        'type': 'embedding',
    }


def _build_tfidf_index(records: List[Dict]) -> Optional[Dict]:
    """TF-IDF fallback if vLLM endpoint is unavailable."""
    print("  Building TF-IDF similarity index (fallback)...")
    texts = []
    for rec in records:
        parts = [
            rec.get('short_description', ''),
            rec.get('root_cause', ''),
            rec.get('close_notes', ''),
            rec.get('error_messages', ''),
            rec.get('affected_ci', ''),
        ]
        texts.append(' '.join(p for p in parts if p))

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer(max_features=5000, stop_words='english',
                                     ngram_range=(1, 2), min_df=2)
        tfidf_matrix = vectorizer.fit_transform(texts)
        print(f"  Built TF-IDF matrix: {tfidf_matrix.shape}")
        return {'matrix': tfidf_matrix, 'type': 'tfidf'}
    except ImportError:
        print("  WARNING: sklearn not available")
        return None


def find_candidate_pairs(records: List[Dict], sim_index: Optional[Dict],
                         threshold: float = DEFAULT_SIM_THRESHOLD) -> List[Tuple[int, int, float]]:
    """
    Find candidate pairs of related incidents using similarity pre-filter.
    Returns list of (idx_a, idx_b, similarity_score).
    """
    # Group by category × subcategory
    groups = defaultdict(list)
    for i, rec in enumerate(records):
        cat = rec.get('category', 'Unknown')
        subcat = rec.get('subcategory', 'Unknown')
        key = f"{cat}|{subcat}"
        groups[key].append(i)

    candidates = []
    total_pairs_checked = 0

    sim_type = sim_index.get('type') if sim_index else None

    if sim_type == 'tfidf':
        try:
            from sklearn.metrics.pairwise import cosine_similarity as cos_sim
        except ImportError:
            sim_index = None
            sim_type = None

    for group_key, indices in groups.items():
        if len(indices) < 2:
            continue

        if sim_type == 'embedding':
            # Dense embedding matrix — already L2-normalized, dot product = cosine sim
            import numpy as np
            matrix = sim_index['matrix']
            group_matrix = matrix[indices]
            sims = group_matrix @ group_matrix.T

            for i_local in range(len(indices)):
                for j_local in range(i_local + 1, len(indices)):
                    sim = float(sims[i_local, j_local])
                    total_pairs_checked += 1
                    if sim >= threshold:
                        candidates.append((indices[i_local], indices[j_local], sim))

        elif sim_type == 'tfidf':
            # Sparse TF-IDF matrix
            matrix = sim_index['matrix']
            group_matrix = matrix[indices]
            sims = cos_sim(group_matrix)

            for i_local in range(len(indices)):
                for j_local in range(i_local + 1, len(indices)):
                    sim = sims[i_local, j_local]
                    total_pairs_checked += 1
                    if sim >= threshold:
                        candidates.append((indices[i_local], indices[j_local], float(sim)))
        else:
            # No similarity index — use all pairs within group (limited)
            # Cap at 50 pairs per group to avoid explosion
            group_pairs = []
            for i_local in range(len(indices)):
                for j_local in range(i_local + 1, len(indices)):
                    group_pairs.append((indices[i_local], indices[j_local], 0.5))
            random.shuffle(group_pairs)
            candidates.extend(group_pairs[:50])
            total_pairs_checked += len(group_pairs)

    # Sort by similarity (highest first)
    candidates.sort(key=lambda x: -x[2])

    print(f"  Pairs checked: {total_pairs_checked}")
    print(f"  Candidate pairs (sim >= {threshold}): {len(candidates)}")

    # Cap total candidates to avoid excessive LLM calls
    MAX_CANDIDATES = 5000
    if len(candidates) > MAX_CANDIDATES:
        print(f"  Capping to top {MAX_CANDIDATES} candidates")
        candidates = candidates[:MAX_CANDIDATES]

    return candidates


# ============================================================
# LLM relationship classification
# ============================================================
CLASSIFY_SYSTEM_PROMPT = """You are an expert ITSM analyst who identifies relationships between incidents.
You will receive pairs of incidents and must classify their relationship.

Relationship types:
- "applicable_resolution": Incident B's resolution could help resolve Incident A (or vice versa). The fix from one directly applies to the other.
- "same_root_cause": Both incidents are caused by the EXACT same underlying problem (e.g., same server failure, same bug, same misconfiguration).
- "duplicate": Essentially the same incident reported by different users — same symptoms, same system, same timeframe.
- "similar_but_different": Similar symptoms or category, but DIFFERENT root cause and resolution. These look alike but are actually unrelated problems.
- "unrelated": No meaningful relationship despite being in the same category.

Be precise: "applicable_resolution" means one fix WORKS for both. "similar_but_different" means the fixes are NOT interchangeable."""

CLASSIFY_USER_PROMPT = """Classify the relationship between each pair of incidents below.

{pairs_text}

RESPOND WITH EXACTLY THIS JSON FORMAT:
{{
  "classifications": [
    {{
      "pair_index": 0,
      "incident_a": "INC...",
      "incident_b": "INC...",
      "relationship_type": "applicable_resolution|same_root_cause|duplicate|similar_but_different|unrelated",
      "confidence": 0.0-1.0,
      "direction": "b_helps_a|a_helps_b|bidirectional|none",
      "explanation": "Brief 1-sentence explanation"
    }},
    ...
  ]
}}

Return ONLY the JSON object."""


def build_pair_text(rec_a: Dict, rec_b: Dict, pair_idx: int) -> str:
    """Build text description of a pair for LLM classification."""
    def summarize(rec):
        parts = [
            f"    Number: {rec.get('number', '?')}",
            f"    Short desc: {rec.get('short_description', '')[:120]}",
        ]
        desc = rec.get('description', '')
        if desc:
            parts.append(f"    Description: {desc[:150]}")
        rc = rec.get('root_cause', '')
        if rc:
            parts.append(f"    Root cause: {rc[:150]}")
        cn = rec.get('close_notes', '')
        if cn:
            parts.append(f"    Resolution: {cn[:150]}")
        em = rec.get('error_messages', '')
        if em:
            parts.append(f"    Error messages: {em[:100]}")
        aci = rec.get('affected_ci', '')
        if aci:
            parts.append(f"    Affected CI: {aci[:80]}")
        return '\n'.join(parts)

    return f"""--- Pair {pair_idx} ---
  Incident A:
{summarize(rec_a)}

  Incident B:
{summarize(rec_b)}
"""


def classify_pairs_batch(aide_client, records: List[Dict],
                         pairs: List[Tuple[int, int, float]]) -> List[Dict]:
    """Classify a batch of pairs (up to BATCH_SIZE) with a single LLM call."""
    pairs_text = '\n'.join(
        build_pair_text(records[a], records[b], i)
        for i, (a, b, _) in enumerate(pairs)
    )

    user_msg = CLASSIFY_USER_PROMPT.format(pairs_text=pairs_text)

    messages = [
        {"role": "system", "content": [{"type": "text", "text": CLASSIFY_SYSTEM_PROMPT}]},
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
                    "temperature": 0.1,
                    "max_completion_tokens": 2000,
                }
            )

            content = extract_content_from_response(response)
            parsed = parse_json_from_response(content)

            if parsed and isinstance(parsed, dict) and 'classifications' in parsed:
                results = []
                for cls in parsed['classifications']:
                    pair_idx = cls.get('pair_index', 0)
                    if pair_idx < len(pairs):
                        idx_a, idx_b, sim = pairs[pair_idx]
                        results.append({
                            'incident_a': records[idx_a].get('number', ''),
                            'incident_b': records[idx_b].get('number', ''),
                            'index_a': idx_a,
                            'index_b': idx_b,
                            'similarity_score': sim,
                            'relationship_type': cls.get('relationship_type', 'unrelated'),
                            'confidence': cls.get('confidence', 0.5),
                            'direction': cls.get('direction', 'none'),
                            'explanation': cls.get('explanation', ''),
                        })
                return results

        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                print(f"FAILED ({str(e)[:80]})")
                traceback.print_exc()

    return []


# ============================================================
# Problem group assembly
# ============================================================
def build_problem_groups(relationships: List[Dict], records: List[Dict]) -> List[Dict]:
    """Build problem groups from same_root_cause relationships using union-find."""
    # Filter to same_root_cause pairs
    root_cause_pairs = [r for r in relationships
                        if r.get('relationship_type') in ('same_root_cause', 'duplicate')]

    if not root_cause_pairs:
        print("  No same_root_cause pairs found — no problem groups to build")
        return []

    # Union-Find
    parent = {}

    def find(x):
        if x not in parent:
            parent[x] = x
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    # Build connected components
    for rel in root_cause_pairs:
        num_a = rel.get('incident_a', '')
        num_b = rel.get('incident_b', '')
        if num_a and num_b:
            union(num_a, num_b)

    # Group by root
    groups = defaultdict(set)
    all_nums = set()
    for rel in root_cause_pairs:
        for num in [rel.get('incident_a', ''), rel.get('incident_b', '')]:
            if num:
                all_nums.add(num)
                groups[find(num)].add(num)

    # Build number→record lookup
    num_to_rec = {r.get('number', ''): r for r in records}

    # Create problem group records
    problem_groups = []
    prb_counter = 0

    for root, members in sorted(groups.items(), key=lambda x: -len(x[1])):
        if len(members) < 2:
            continue

        prb_counter += 1
        member_records = [num_to_rec[n] for n in members if n in num_to_rec]

        if not member_records:
            continue

        # Derive group attributes from members
        categories = Counter(r.get('category', '') for r in member_records)
        subcategories = Counter(r.get('subcategory', '') for r in member_records)
        root_causes = [r.get('root_cause', '') for r in member_records if r.get('root_cause')]
        affected_cis = [r.get('affected_ci', '') for r in member_records if r.get('affected_ci')]

        # Find relevant relationship explanations
        explanations = []
        for rel in root_cause_pairs:
            if rel.get('incident_a') in members or rel.get('incident_b') in members:
                expl = rel.get('explanation', '')
                if expl:
                    explanations.append(expl)

        # Timestamps
        opened_dates = []
        for r in member_records:
            od = r.get('opened_at', '')
            if od:
                opened_dates.append(od)
        opened_dates.sort()

        problem_groups.append({
            'problem_id': f'PRB{prb_counter:04d}',
            'title': f"Recurring: {root_causes[0][:80]}" if root_causes else f"Problem Group {prb_counter}",
            'root_cause_summary': root_causes[0] if root_causes else 'Shared root cause identified via incident correlation',
            'category': categories.most_common(1)[0][0] if categories else 'Unknown',
            'subcategory': subcategories.most_common(1)[0][0] if subcategories else 'Unknown',
            'affected_ci': affected_cis[0] if affected_cis else '',
            'incident_ids': sorted(members),
            'incident_count': len(members),
            'first_reported': opened_dates[0] if opened_dates else '',
            'last_reported': opened_dates[-1] if opened_dates else '',
            'status': 'known_error',
            'permanent_fix': '',
            'relationship_explanations': explanations[:3],
        })

    problem_groups.sort(key=lambda x: -x['incident_count'])
    return problem_groups


# ============================================================
# Related index
# ============================================================
def build_related_index(relationships: List[Dict], problem_groups: List[Dict]) -> Dict:
    """Build per-incident related incident index."""
    # Build problem group lookup
    inc_to_prb = {}
    for pg in problem_groups:
        for inc_id in pg.get('incident_ids', []):
            inc_to_prb[inc_id] = pg.get('problem_id', '')

    # Build per-incident list
    index = defaultdict(list)

    for rel in relationships:
        rel_type = rel.get('relationship_type', 'unrelated')
        if rel_type == 'unrelated':
            continue

        num_a = rel.get('incident_a', '')
        num_b = rel.get('incident_b', '')
        confidence = rel.get('confidence', 0.5)
        direction = rel.get('direction', 'bidirectional')
        explanation = rel.get('explanation', '')

        # Add bidirectional entries
        index[num_a].append({
            'incident': num_b,
            'relationship_type': rel_type,
            'confidence': confidence,
            'direction': direction,
            'explanation': explanation,
        })
        index[num_b].append({
            'incident': num_a,
            'relationship_type': rel_type,
            'confidence': confidence,
            'direction': 'b_helps_a' if direction == 'a_helps_b' else ('a_helps_b' if direction == 'b_helps_a' else direction),
            'explanation': explanation,
        })

    # Sort each incident's related list by confidence (descending)
    for num in index:
        index[num].sort(key=lambda x: -x['confidence'])

    # Add problem group info
    related_index = {}
    for num, rels in index.items():
        related_index[num] = {
            'related_incidents': [r for r in rels if r['relationship_type'] != 'similar_but_different'],
            'decoy_incidents': [r for r in rels if r['relationship_type'] == 'similar_but_different'],
            'problem_group': inc_to_prb.get(num, None),
        }

    return related_index


# ============================================================
# Main
# ============================================================
def run(test_mode: bool = False, resume: bool = False, sim_threshold: float = DEFAULT_SIM_THRESHOLD):
    print("=" * 70)
    print("INCIDENT RELATIONSHIP GENERATION — Step B1")
    print("=" * 70)
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Similarity threshold: {sim_threshold}")

    # Load dataset
    dataset_path = DATASET_FILE
    if not os.path.exists(dataset_path):
        alt_paths = [
            os.path.join(SYNTHETIC_DIR, '_synthetic_dataset_fixed.json'),
            os.path.join(SYNTHETIC_DIR, '_synthetic_dataset.json'),
        ]
        for alt in alt_paths:
            if os.path.exists(alt):
                dataset_path = alt
                break
        else:
            print(f"  ERROR: Dataset not found")
            sys.exit(1)

    print(f"  Input: {dataset_path}")
    with open(dataset_path, 'r') as f:
        raw = json.load(f)
    records = raw.get('records', raw) if isinstance(raw, dict) else raw
    print(f"  Loaded {len(records)} records")

    # Phase 1: Build similarity index and find candidates
    print(f"\n{'='*60}")
    print("PHASE 1: Similarity Pre-Filter")
    print(f"{'='*60}")

    sim_index = load_embeddings_and_build_index(records)
    candidates = find_candidate_pairs(records, sim_index, threshold=sim_threshold)

    if test_mode:
        candidates = candidates[:25]
        print(f"  TEST MODE: limited to {len(candidates)} candidate pairs")

    if not candidates:
        print("  No candidate pairs found. Try lowering --sim-threshold")
        sys.exit(0)

    # Distribution of similarity scores
    sims = [c[2] for c in candidates]
    print(f"  Similarity range: {min(sims):.3f} — {max(sims):.3f}")
    print(f"  Similarity mean: {sum(sims)/len(sims):.3f}")

    # Phase 2: LLM classification
    print(f"\n{'='*60}")
    print("PHASE 2: LLM Relationship Classification")
    print(f"{'='*60}")

    # Resume support
    existing_relationships = []
    done_pairs = set()
    if resume and os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, 'r') as f:
            progress = json.load(f)
        existing_relationships = progress.get('relationships', [])
        for r in existing_relationships:
            done_pairs.add((r.get('incident_a', ''), r.get('incident_b', '')))
        print(f"  Resuming: {len(existing_relationships)} pairs already classified")

    # Filter to remaining
    remaining = []
    for idx_a, idx_b, sim in candidates:
        num_a = records[idx_a].get('number', '')
        num_b = records[idx_b].get('number', '')
        if (num_a, num_b) not in done_pairs and (num_b, num_a) not in done_pairs:
            remaining.append((idx_a, idx_b, sim))

    print(f"  Pairs to classify: {len(remaining)}")

    # Initialize AIDE
    try:
        from aide import AIDE
        aide_client = AIDE()
        print("  AIDE client initialized\n")
    except Exception as e:
        print(f"  ERROR: Cannot initialize AIDE client: {e}")
        sys.exit(1)

    os.makedirs(REL_DATA_DIR, exist_ok=True)
    relationships = list(existing_relationships)

    # Process in batches
    total_batches = (len(remaining) + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_idx in range(0, len(remaining), BATCH_SIZE):
        batch = remaining[batch_idx:batch_idx + BATCH_SIZE]
        batch_num = batch_idx // BATCH_SIZE + 1

        print(f"  Batch [{batch_num}/{total_batches}] ({len(batch)} pairs)...", end=' ')

        results = classify_pairs_batch(aide_client, records, batch)

        if results:
            relationships.extend(results)
            types = Counter(r['relationship_type'] for r in results)
            type_str = ', '.join(f"{t}={c}" for t, c in types.most_common())
            print(f"OK ({type_str})")
        else:
            print("FAILED")

        # Checkpoint every 50 batches
        if (batch_num) % 50 == 0:
            with open(PROGRESS_FILE, 'w') as f:
                json.dump({
                    'relationships': relationships,
                    'timestamp': datetime.now().isoformat(),
                }, f, indent=2, ensure_ascii=False)
            print(f"  --- Checkpoint: {len(relationships)} relationships saved ---")

        time.sleep(RATE_LIMIT_DELAY)

    # Filter out "unrelated"
    meaningful = [r for r in relationships if r.get('relationship_type') != 'unrelated']
    print(f"\n  Total classified: {len(relationships)}")
    print(f"  Meaningful relationships: {len(meaningful)}")

    # Relationship type breakdown
    type_counts = Counter(r.get('relationship_type', '?') for r in relationships)
    print(f"\n  Relationship type distribution:")
    for t, c in type_counts.most_common():
        print(f"    {t}: {c} ({c/len(relationships)*100:.1f}%)")

    # Phase 3: Build problem groups
    print(f"\n{'='*60}")
    print("PHASE 3: Problem Group Assembly")
    print(f"{'='*60}")

    problem_groups = build_problem_groups(meaningful, records)
    print(f"  Problem groups: {len(problem_groups)}")

    if problem_groups:
        sizes = [pg['incident_count'] for pg in problem_groups]
        print(f"  Group sizes: min={min(sizes)}, max={max(sizes)}, avg={sum(sizes)/len(sizes):.1f}")
        print(f"  Incidents in groups: {sum(sizes)}")

        for pg in problem_groups[:10]:
            print(f"    {pg['problem_id']}: {pg['title'][:60]}... ({pg['incident_count']} incidents)")
        if len(problem_groups) > 10:
            print(f"    ... and {len(problem_groups) - 10} more groups")

    # Phase 4: Build related index
    print(f"\n{'='*60}")
    print("PHASE 4: Related Incident Index")
    print(f"{'='*60}")

    related_index = build_related_index(meaningful, problem_groups)
    incidents_with_related = sum(1 for v in related_index.values() if v.get('related_incidents'))
    incidents_with_decoys = sum(1 for v in related_index.values() if v.get('decoy_incidents'))
    incidents_no_related = len(records) - len(related_index)

    print(f"  Incidents with related incidents: {incidents_with_related}")
    print(f"  Incidents with decoy pairs: {incidents_with_decoys}")
    print(f"  Incidents with no relationships: {incidents_no_related} ({incidents_no_related/len(records)*100:.1f}%)")

    # Save outputs
    with open(RELATIONSHIPS_FILE, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'total_candidates': len(candidates),
            'total_classified': len(relationships),
            'total_meaningful': len(meaningful),
            'sim_threshold': sim_threshold,
            'type_distribution': dict(type_counts),
            'relationships': meaningful,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved relationships: {RELATIONSHIPS_FILE}")

    with open(PROBLEM_GROUPS_FILE, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'total_groups': len(problem_groups),
            'total_incidents_in_groups': sum(pg['incident_count'] for pg in problem_groups),
            'problem_groups': problem_groups,
        }, f, indent=2, ensure_ascii=False)
    print(f"  Saved problem groups: {PROBLEM_GROUPS_FILE}")

    with open(RELATED_INDEX_FILE, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'total_incidents': len(records),
            'incidents_with_related': incidents_with_related,
            'incidents_with_decoys': incidents_with_decoys,
            'incidents_no_related': incidents_no_related,
            'index': related_index,
        }, f, indent=2, ensure_ascii=False)
    print(f"  Saved related index: {RELATED_INDEX_FILE}")

    # Clean up progress
    if os.path.exists(PROGRESS_FILE):
        os.remove(PROGRESS_FILE)

    print(f"\n  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    return relationships, problem_groups, related_index


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Generate Incident Relationships (Step B1)')
    parser.add_argument('--test', action='store_true', help='Test mode: 1 group, 25 pairs')
    parser.add_argument('--resume', action='store_true', help='Resume from checkpoint')
    parser.add_argument('--sim-threshold', type=float, default=DEFAULT_SIM_THRESHOLD,
                        help=f'Cosine similarity threshold (default: {DEFAULT_SIM_THRESHOLD})')
    args = parser.parse_args()

    run(test_mode=args.test, resume=args.resume, sim_threshold=args.sim_threshold)
