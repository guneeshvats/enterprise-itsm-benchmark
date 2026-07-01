"""
Embedding-Based Clustering — V2 Pipeline
==========================================
Uses tencent_KaLM_Embedding_Gemma3_12B via vLLM to embed all standardized
incident records, then clusters them using KMeans.

Input:  standardized_data/_standardized_master.json
Output: clustered_data/_clustered_master.json
        clustered_data/_cluster_summary.json
        clustered_data/visualizations/  (cluster plots)

Run on AIDE:
  python embedding_cluster.py           # Full run
  python embedding_cluster.py --test    # Test with 50 records
"""

import os
import sys
import json
import time
import traceback
import requests
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
import numpy as np
from datetime import datetime
from collections import Counter, defaultdict
from typing import Dict, List, Any, Optional


# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STANDARDIZED_DIR = os.path.join(BASE_DIR, 'standardized_data')
INPUT_FILE = os.path.join(STANDARDIZED_DIR, '_standardized_master.json')
CLUSTERED_DIR = os.path.join(BASE_DIR, 'clustered_data')
OUTPUT_FILE = os.path.join(CLUSTERED_DIR, '_clustered_master.json')
SUMMARY_FILE = os.path.join(CLUSTERED_DIR, '_cluster_summary.json')
EMBEDDINGS_FILE = os.path.join(CLUSTERED_DIR, '_embeddings.npy')
VIZ_DIR = os.path.join(CLUSTERED_DIR, 'visualizations')


# ============================================================
# vLLM Embedding endpoint
# ============================================================
VLLM_URL = 'https://vllm-aide-default-d4ai001.dvt100.service-now.com/v1/embeddings'
EMBEDDING_MODEL = 'tencent_KaLM_Embedding_Gemma3_12B_2511'
EMBEDDING_DIM = 3840  # Gemma3 12B embedding dimension
BATCH_SIZE = 32       # Texts per API call
DELAY_BETWEEN_CALLS = 0.5  # Seconds between embedding calls


# ============================================================
# Clustering config
# ============================================================
N_CLUSTERS = 50       # Target / max for KMeans fallback
RANDOM_STATE = 42
HDBSCAN_MAX_NOISE_PCT = 50  # If HDBSCAN noise > this %, fall back to KMeans
KMEANS_K_RANGE = (10, 60)   # Range to search for optimal K via silhouette

# Artifacts to remove from text before embedding
TEXT_ARTIFACTS = [
    '** data extraction', '**data extraction**', '** Data Extraction',
    '**Data Extraction**', '**data extraction', 'data extraction**',
    '** data_extraction', '**data_extraction**',
]


def clean_text_artifacts(text: str) -> str:
    """Remove known artifacts like '** data extraction' from text."""
    if not text:
        return text
    cleaned = text
    for artifact in TEXT_ARTIFACTS:
        cleaned = cleaned.replace(artifact, '')
    # Also remove stray ** markdown bold markers
    import re
    cleaned = re.sub(r'\*\*\s*\*\*', '', cleaned)
    cleaned = re.sub(r'\s{2,}', ' ', cleaned).strip()
    return cleaned


def build_text_for_embedding(record: Dict) -> str:
    """Build text for embedding using both descriptions joined with |."""
    sd = clean_text_artifacts(record.get('short_description') or '')
    desc = clean_text_artifacts(record.get('description') or '')
    summary = clean_text_artifacts(record.get('issue_summary') or '')
    
    # Combine both description types with pipe separator
    # short_description | detailed description (description or issue_summary)
    detailed = desc if desc else summary
    if detailed:
        detailed = detailed[:500]  # Truncate for token budget
    
    if sd and detailed:
        text = f"{sd} | {detailed}"
    elif sd:
        text = sd
    elif detailed:
        text = detailed
    else:
        text = 'Unknown incident'
    
    return text


def get_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """Get embeddings for a batch of texts from vLLM endpoint."""
    payload = json.dumps({
        "model": EMBEDDING_MODEL,
        "input": texts
    })
    headers = {
        'Content-Type': 'application/json'
    }
    
    response = requests.request("POST", VLLM_URL, headers=headers, data=payload, timeout=120, verify=False)
    response.raise_for_status()
    
    result = response.json()
    
    # Extract embeddings in order
    data = result.get('data', [])
    # Sort by index to ensure correct ordering
    data_sorted = sorted(data, key=lambda x: x.get('index', 0))
    
    embeddings = [item['embedding'] for item in data_sorted]
    return embeddings


def embed_all_records(records: List[Dict]) -> np.ndarray:
    """Embed all records in batches."""
    texts = [build_text_for_embedding(r) for r in records]
    
    all_embeddings = []
    total_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE
    
    print(f"Embedding {len(texts)} records in {total_batches} batches (batch size: {BATCH_SIZE})")
    
    for i in range(0, len(texts), BATCH_SIZE):
        batch_num = i // BATCH_SIZE + 1
        batch_texts = texts[i:i+BATCH_SIZE]
        
        print(f"  [{batch_num}/{total_batches}] Embedding {len(batch_texts)} texts...", end=' ')
        
        try:
            embeddings = get_embeddings_batch(batch_texts)
            all_embeddings.extend(embeddings)
            print(f"OK (dim={len(embeddings[0])})")
        except Exception as e:
            print(f"ERROR: {e}")
            # Retry once
            try:
                time.sleep(3)
                embeddings = get_embeddings_batch(batch_texts)
                all_embeddings.extend(embeddings)
                print(f"  Retry OK")
            except Exception as e2:
                print(f"  Retry FAILED: {e2}")
                # Fill with zeros
                for _ in batch_texts:
                    all_embeddings.append([0.0] * EMBEDDING_DIM)
        
        if batch_num < total_batches:
            time.sleep(DELAY_BETWEEN_CALLS)
    
    return np.array(all_embeddings)


def _run_kmeans_with_silhouette(embeddings_norm: np.ndarray) -> tuple:
    """Find optimal K for KMeans using silhouette score."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    
    k_min, k_max = KMEANS_K_RANGE
    # Test a range of K values (step of 5 for efficiency)
    k_values = list(range(k_min, min(k_max + 1, len(embeddings_norm) // 5), 5))
    if not k_values:
        k_values = [min(20, len(embeddings_norm) // 5)]
    
    best_k = k_values[0]
    best_score = -1
    scores = {}
    
    print(f"  Searching for optimal K in range {k_values[0]}-{k_values[-1]} (step=5)...")
    
    # Subsample for faster silhouette computation if large dataset
    n = len(embeddings_norm)
    if n > 5000:
        idx = np.random.RandomState(RANDOM_STATE).choice(n, 5000, replace=False)
        emb_sample = embeddings_norm[idx]
    else:
        emb_sample = embeddings_norm
    
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10, max_iter=300, verbose=0)
        sample_labels = km.fit_predict(emb_sample)
        score = silhouette_score(emb_sample, sample_labels, sample_size=min(3000, len(emb_sample)))
        scores[k] = score
        print(f"    K={k}: silhouette={score:.4f}")
        if score > best_score:
            best_score = score
            best_k = k
    
    print(f"  Best K={best_k} (silhouette={best_score:.4f})")
    
    # Run KMeans with best K on full data
    km_final = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10, max_iter=300, verbose=0)
    labels = km_final.fit_predict(embeddings_norm)
    
    return labels, best_k, best_score, scores


def cluster_embeddings(embeddings: np.ndarray, n_clusters: int) -> tuple:
    """
    Cluster embeddings using HDBSCAN first.
    If HDBSCAN produces too much noise (>50%), fall back to KMeans
    with silhouette score to find optimal K.
    """
    from sklearn.preprocessing import normalize
    
    # L2 normalize for cosine-like clustering
    embeddings_norm = normalize(embeddings, norm='l2')
    
    use_kmeans_fallback = False
    algo_used = None
    
    # Try HDBSCAN first
    try:
        from sklearn.cluster import HDBSCAN as SklearnHDBSCAN
        print(f"\nClustering {len(embeddings)} embeddings with HDBSCAN (sklearn)...")
        
        clusterer = SklearnHDBSCAN(
            min_cluster_size=max(5, len(embeddings) // 200),
            min_samples=3,
            metric='euclidean',
            cluster_selection_method='eom',
        )
        labels = clusterer.fit_predict(embeddings_norm)
        algo_used = 'HDBSCAN (sklearn)'
        
        # Check noise ratio
        n_noise = list(labels).count(-1)
        noise_pct = 100 * n_noise / len(labels)
        n_clusters_found = len(set(labels) - {-1})
        
        print(f"  Algorithm: {algo_used}")
        print(f"  Clusters found: {n_clusters_found}")
        print(f"  Noise points: {n_noise} ({noise_pct:.1f}%)")
        
        if noise_pct > HDBSCAN_MAX_NOISE_PCT:
            print(f"  ⚠ Noise exceeds {HDBSCAN_MAX_NOISE_PCT}% threshold — switching to KMeans with silhouette")
            use_kmeans_fallback = True
        elif n_clusters_found < 3:
            print(f"  ⚠ Too few clusters ({n_clusters_found}) — switching to KMeans with silhouette")
            use_kmeans_fallback = True
            
    except (ImportError, Exception) as e:
        print(f"  HDBSCAN not available ({e}) — using KMeans with silhouette")
        use_kmeans_fallback = True
    
    if use_kmeans_fallback:
        print(f"\n  Falling back to KMeans with silhouette score...")
        labels, best_k, best_score, all_scores = _run_kmeans_with_silhouette(embeddings_norm)
        algo_used = f'KMeans (K={best_k}, silhouette={best_score:.4f})'
        print(f"  Algorithm: {algo_used}")
    
    # Stats
    unique_labels = set(labels)
    n_clusters_found = len(unique_labels - {-1})
    n_noise = list(labels).count(-1)
    sizes = Counter(l for l in labels if l != -1)
    
    if sizes:
        print(f"  Final clusters: {n_clusters_found}")
        print(f"  Cluster sizes: min={min(sizes.values())}, max={max(sizes.values())}, "
              f"mean={np.mean(list(sizes.values())):.0f}, median={np.median(list(sizes.values())):.0f}")
    
    # Reassign noise points to nearest cluster if any remain
    if n_noise > 0 and n_clusters_found >= 2:
        from sklearn.neighbors import NearestCentroid
        mask = labels != -1
        nc = NearestCentroid()
        nc.fit(embeddings_norm[mask], labels[mask])
        noise_mask = labels == -1
        if noise_mask.sum() > 0:
            noise_labels = nc.predict(embeddings_norm[noise_mask])
            labels[noise_mask] = noise_labels
            print(f"  Reassigned {n_noise} noise points to nearest clusters")
    
    return labels, algo_used


def build_cluster_summary(records: List[Dict], labels: np.ndarray) -> Dict:
    """Build per-cluster summary statistics."""
    cluster_data = defaultdict(list)
    for rec, label in zip(records, labels):
        cluster_data[int(label)].append(rec)
    
    summaries = {}
    for cluster_id in sorted(cluster_data.keys()):
        members = cluster_data[cluster_id]
        
        cat_dist = Counter(r.get('category', 'Unknown') for r in members)
        sub_dist = Counter(r.get('subcategory', 'Unknown') for r in members)
        pri_dist = Counter(r.get('priority_normalized', 'Unknown') for r in members)
        
        # Representative short descriptions (first 5)
        sample_descs = [(r.get('short_description') or '')[:100] for r in members[:5]]
        
        summaries[cluster_id] = {
            'cluster_id': cluster_id,
            'size': len(members),
            'top_category': cat_dist.most_common(1)[0] if cat_dist else ('Unknown', 0),
            'top_subcategory': sub_dist.most_common(1)[0] if sub_dist else ('Unknown', 0),
            'category_distribution': dict(cat_dist.most_common(5)),
            'priority_distribution': dict(pri_dist),
            'sample_descriptions': sample_descs,
        }
    
    return summaries


def generate_cluster_visualizations(records, labels, embeddings):
    """Generate cluster visualizations."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    os.makedirs(VIZ_DIR, exist_ok=True)
    
    COLORS = ['#2196F3', '#4CAF50', '#FF9800', '#F44336', '#9C27B0',
              '#00BCD4', '#FF5722', '#607D8B', '#795548', '#E91E63',
              '#3F51B5', '#009688', '#CDDC39', '#FFC107']
    
    # --- Plot 1: Cluster size distribution ---
    sizes = Counter(labels)
    cluster_ids = sorted(sizes.keys())
    counts = [sizes[c] for c in cluster_ids]
    
    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(range(len(cluster_ids)), counts, color=COLORS[0], edgecolor='white', width=0.8)
    
    ax.set_xlabel('Cluster ID', fontsize=12)
    ax.set_ylabel('Number of Incidents', fontsize=12)
    ax.set_title('Cluster Size Distribution', fontsize=14, fontweight='bold', pad=15)
    ax.axhline(y=np.mean(counts), color='#F44336', linestyle='--', linewidth=2,
               label=f'Mean: {np.mean(counts):.0f}')
    ax.legend(fontsize=11)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.text(0.99, 0.01, f'{len(cluster_ids)} clusters | {sum(counts):,} incidents | V2 Pipeline',
             ha='right', fontsize=8, color='gray')
    fig.savefig(os.path.join(VIZ_DIR, '01_cluster_sizes.png'), bbox_inches='tight', dpi=150)
    plt.close(fig)
    print("  Saved: 01_cluster_sizes.png")
    
    # --- Plot 2: Top category per cluster ---
    cluster_data = defaultdict(list)
    for rec, label in zip(records, labels):
        cluster_data[int(label)].append(rec)
    
    fig, ax = plt.subplots(figsize=(14, 6))
    cat_per_cluster = []
    for cid in cluster_ids:
        members = cluster_data[cid]
        top_cat = Counter(r.get('category', '?') for r in members).most_common(1)[0][0]
        cat_per_cluster.append(top_cat)
    
    unique_cats = list(set(cat_per_cluster))
    cat_color_map = {cat: COLORS[i % len(COLORS)] for i, cat in enumerate(unique_cats)}
    bar_colors = [cat_color_map[c] for c in cat_per_cluster]
    
    ax.bar(range(len(cluster_ids)), counts, color=bar_colors, edgecolor='white', width=0.8)
    ax.set_xlabel('Cluster ID', fontsize=12)
    ax.set_ylabel('Number of Incidents', fontsize=12)
    ax.set_title('Clusters Colored by Dominant Category', fontsize=14, fontweight='bold', pad=15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Legend
    from matplotlib.patches import Patch
    legend_handles = [Patch(facecolor=cat_color_map[c], label=c) for c in unique_cats]
    ax.legend(handles=legend_handles, fontsize=8, loc='upper right', ncol=2)
    
    fig.text(0.99, 0.01, 'V2 Pipeline', ha='right', fontsize=8, color='gray')
    fig.savefig(os.path.join(VIZ_DIR, '02_clusters_by_category.png'), bbox_inches='tight', dpi=150)
    plt.close(fig)
    print("  Saved: 02_clusters_by_category.png")
    
    # --- Plot 3: 2D t-SNE projection ---
    try:
        from sklearn.manifold import TSNE
        from sklearn.preprocessing import normalize
        
        print("  Computing t-SNE (this may take a minute)...")
        
        # Subsample if too many points
        max_points = 3000
        if len(embeddings) > max_points:
            idx = np.random.RandomState(42).choice(len(embeddings), max_points, replace=False)
            emb_sub = embeddings[idx]
            labels_sub = labels[idx]
        else:
            emb_sub = embeddings
            labels_sub = labels
        
        emb_norm = normalize(emb_sub, norm='l2')
        tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
        coords = tsne.fit_transform(emb_norm)
        
        fig, ax = plt.subplots(figsize=(12, 10))
        scatter = ax.scatter(coords[:, 0], coords[:, 1],
                            c=labels_sub, cmap='tab20', alpha=0.5, s=8)
        ax.set_title('t-SNE Projection of Incident Embeddings (Colored by Cluster)',
                     fontsize=14, fontweight='bold', pad=15)
        ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
        ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        fig.text(0.99, 0.01, f'{len(emb_sub)} points | {N_CLUSTERS} clusters | V2 Pipeline',
                 ha='right', fontsize=8, color='gray')
        fig.savefig(os.path.join(VIZ_DIR, '03_tsne_clusters.png'), bbox_inches='tight', dpi=150)
        plt.close(fig)
        print("  Saved: 03_tsne_clusters.png")
    except Exception as e:
        print(f"  SKIP t-SNE: {e}")
    
    # --- Plot 4: Priority distribution across clusters (heatmap) ---
    try:
        pri_order = ['P1-Critical', 'P2-High', 'P3-Moderate', 'P4-Low', 'P5-Planning']
        matrix = np.zeros((len(cluster_ids), len(pri_order)))
        
        for i, cid in enumerate(cluster_ids):
            members = cluster_data[cid]
            pri_counts = Counter(r.get('priority_normalized', '') for r in members)
            for j, p in enumerate(pri_order):
                matrix[i][j] = pri_counts.get(p, 0)
        
        # Normalize rows to percentages
        row_sums = matrix.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        matrix_pct = matrix / row_sums * 100
        
        fig, ax = plt.subplots(figsize=(10, max(8, len(cluster_ids) * 0.25)))
        im = ax.imshow(matrix_pct, cmap='YlOrRd', aspect='auto')
        
        ax.set_xticks(range(len(pri_order)))
        ax.set_xticklabels(pri_order, fontsize=10, rotation=30, ha='right')
        ax.set_yticks(range(0, len(cluster_ids), 5))
        ax.set_yticklabels([str(cluster_ids[i]) for i in range(0, len(cluster_ids), 5)], fontsize=9)
        ax.set_xlabel('Priority', fontsize=12, fontweight='bold')
        ax.set_ylabel('Cluster ID', fontsize=12, fontweight='bold')
        ax.set_title('Priority Distribution per Cluster (%)', fontsize=14, fontweight='bold', pad=15)
        
        cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
        cbar.set_label('Percentage (%)', fontsize=11)
        
        fig.text(0.99, 0.01, 'V2 Pipeline', ha='right', fontsize=8, color='gray')
        fig.savefig(os.path.join(VIZ_DIR, '04_cluster_priority_heatmap.png'), bbox_inches='tight', dpi=150)
        plt.close(fig)
        print("  Saved: 04_cluster_priority_heatmap.png")
    except Exception as e:
        print(f"  SKIP heatmap: {e}")


def deduplicate_records(records: list, threshold: float = 0.95) -> list:
    """
    Remove near-duplicate records (>threshold similarity on text content).
    Uses a hash-based approach for efficiency, then SequenceMatcher for close pairs.
    """
    from difflib import SequenceMatcher
    
    print(f"\nDeduplicating {len(records)} records (threshold={threshold})...")
    
    # Build text key for each record
    def text_key(r):
        sd = (r.get('short_description') or '').strip().lower()
        desc = (r.get('description') or '').strip().lower()
        summary = (r.get('issue_summary') or '').strip().lower()
        return f"{sd} | {desc} | {summary}"
    
    # Phase 1: Exact dedup on text key
    seen_exact = set()
    unique_records = []
    exact_dups = 0
    
    for rec in records:
        key = text_key(rec)
        if key in seen_exact:
            exact_dups += 1
            continue
        seen_exact.add(key)
        unique_records.append(rec)
    
    if exact_dups > 0:
        print(f"  Exact duplicates removed: {exact_dups}")
    
    # Phase 2: Near-dedup using SequenceMatcher on short_description
    # Group by first 20 chars to limit O(n^2) comparisons
    groups = defaultdict(list)
    for i, rec in enumerate(unique_records):
        prefix = (rec.get('short_description') or '')[:20].strip().lower()
        groups[prefix].append(i)
    
    to_remove = set()
    for prefix, indices in groups.items():
        if len(indices) < 2:
            continue
        for a in range(len(indices)):
            if indices[a] in to_remove:
                continue
            for b in range(a + 1, len(indices)):
                if indices[b] in to_remove:
                    continue
                text_a = text_key(unique_records[indices[a]])
                text_b = text_key(unique_records[indices[b]])
                ratio = SequenceMatcher(None, text_a, text_b).ratio()
                if ratio > threshold:
                    to_remove.add(indices[b])
    
    if to_remove:
        print(f"  Near-duplicates removed (>{threshold*100:.0f}% similar): {len(to_remove)}")
        unique_records = [r for i, r in enumerate(unique_records) if i not in to_remove]
    
    print(f"  Records after dedup: {len(unique_records)}")
    return unique_records


def run(test_mode=False, force_reembed=False):
    """Main clustering run."""
    print("=" * 70)
    print("EMBEDDING-BASED CLUSTERING — V2 Pipeline")
    print("=" * 70)
    
    # Load data
    if not os.path.exists(INPUT_FILE):
        print(f"ERROR: {INPUT_FILE} not found. Run standardize_v2.py first.")
        return
    
    print(f"Loading: {INPUT_FILE}")
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    records = data.get('records', [])
    print(f"Total records: {len(records)}")
    
    if test_mode:
        records = records[:50]
        print(f"TEST MODE: using first 50 records")
    
    os.makedirs(CLUSTERED_DIR, exist_ok=True)
    
    # Step 0: Deduplicate
    print("\n--- STEP 0: Deduplication ---")
    records = deduplicate_records(records, threshold=0.95)
    
    # Step 1: Embed
    print("\n--- STEP 1: Embedding ---")
    
    # Force re-embed if text building changed or flag set
    reembed = force_reembed or ('--reembed' in sys.argv)
    
    if os.path.exists(EMBEDDINGS_FILE) and not test_mode and not reembed:
        print(f"Loading cached embeddings from {EMBEDDINGS_FILE}")
        embeddings = np.load(EMBEDDINGS_FILE)
        if len(embeddings) != len(records):
            print(f"  Cache mismatch ({len(embeddings)} vs {len(records)}), re-embedding...")
            embeddings = embed_all_records(records)
            np.save(EMBEDDINGS_FILE, embeddings)
    else:
        if reembed:
            print("  Force re-embed enabled (text building changed)")
        embeddings = embed_all_records(records)
        if not test_mode:
            np.save(EMBEDDINGS_FILE, embeddings)
            print(f"  Saved embeddings: {EMBEDDINGS_FILE}")
    
    print(f"  Embedding shape: {embeddings.shape}")
    
    # Step 2: Cluster
    print("\n--- STEP 2: Clustering ---")
    n_clusters_hint = min(N_CLUSTERS, len(records) // 5)
    labels, algo_used = cluster_embeddings(embeddings, n_clusters_hint)
    
    # Actual cluster count
    actual_clusters = len(set(labels) - {-1})
    
    # Step 3: Assign cluster labels to records
    print("\n--- STEP 3: Assigning clusters ---")
    for rec, label in zip(records, labels):
        rec['cluster_id'] = int(label)
    
    # Step 4: Build summary
    print("\n--- STEP 4: Building cluster summary ---")
    cluster_summaries = build_cluster_summary(records, labels)
    
    # Step 5: Save outputs
    print("\n--- STEP 5: Saving ---")
    
    output_data = {
        'clustering_date': datetime.now().isoformat(),
        'embedding_model': EMBEDDING_MODEL,
        'clustering_algorithm': algo_used,
        'n_clusters': actual_clusters,
        'total_records': len(records),
        'records': records
    }
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    print(f"  Clustered data: {OUTPUT_FILE}")
    
    summary_data = {
        'clustering_date': datetime.now().isoformat(),
        'embedding_model': EMBEDDING_MODEL,
        'clustering_algorithm': algo_used,
        'n_clusters': actual_clusters,
        'total_records': len(records),
        'cluster_summaries': {str(k): v for k, v in cluster_summaries.items()}
    }
    
    with open(SUMMARY_FILE, 'w', encoding='utf-8') as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)
    print(f"  Cluster summary: {SUMMARY_FILE}")
    
    # Step 6: Visualizations
    print("\n--- STEP 6: Visualizations ---")
    generate_cluster_visualizations(records, labels, embeddings)
    
    # Print summary
    print("\n" + "=" * 70)
    print("CLUSTERING COMPLETE")
    print("=" * 70)
    print(f"Total records: {len(records)}")
    print(f"Clusters: {actual_clusters}")
    print(f"Algorithm: {algo_used}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Embedding dim: {embeddings.shape[1]}")
    
    print(f"\nTop 10 clusters by size:")
    sizes = Counter(labels)
    for cid, count in sizes.most_common(10):
        summ = cluster_summaries[cid]
        top_cat = summ['top_category'][0] if isinstance(summ['top_category'], (list, tuple)) else summ['top_category']
        print(f"  Cluster {cid}: {count} incidents — {top_cat}")
    
    # Customer distribution summary
    customer_counts = Counter(r.get('customer', 'unknown') for r in records)
    print(f"\nCustomers represented: {len(customer_counts)}")
    
    print(f"\nOutput: {CLUSTERED_DIR}")
    print("=" * 70)


if __name__ == '__main__':
    test = '--test' in sys.argv
    run(test_mode=test)
