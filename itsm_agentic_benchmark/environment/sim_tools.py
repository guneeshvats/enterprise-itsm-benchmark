#!/usr/bin/env python3
"""
sim_tools.py — Phase 1: Simulated ITSM Tool Environment
=========================================================
Provides callable tool functions that an agent uses to investigate and
resolve incidents. Loads sim_data.json and exposes search/lookup/update
operations with fuzzy matching and top-K ranked results.

Tools:
    1. search_cmdb          — Find Configuration Items
    2. query_knowledge_base — Search KB articles
    3. check_major_incidents— Find related Major Incidents
    4. lookup_problems      — Find related Problem records
    5. get_assignment_groups — Find routing targets
    6. get_service_catalog  — Lookup business services & offerings
    7. update_incident      — Set category/priority/group/CI/etc.
    8. escalate_incident    — Flag incident for escalation

Usage:
    from sim_tools import SimToolEnvironment
    env = SimToolEnvironment("path/to/sim_data.json")
    results = env.search_cmdb(query="DNS server", category="Network", top_k=10)
"""

import json
import os
import re
import math
import random
import hashlib
import warnings
import numpy as np
from collections import defaultdict
from datetime import datetime
from typing import Any, Optional

# Suppress SSL warnings for AIDE internal endpoints
warnings.filterwarnings("ignore", message="Unverified HTTPS request")


# ============================================================================
# MATCHING ENGINES
# ============================================================================

class FuzzyMatcher:
    """Token-overlap + TF-IDF-lite fallback scorer (no dependencies)."""

    def __init__(self):
        self._idf_cache = {}
        self._corpus_size = 0

    def build_index(self, documents: list[str]):
        self._corpus_size = len(documents)
        doc_freq = defaultdict(int)
        for doc in documents:
            tokens = set(self._tokenize(doc))
            for token in tokens:
                doc_freq[token] += 1
        for token, df in doc_freq.items():
            self._idf_cache[token] = math.log(self._corpus_size / (df + 1)) + 1

    def score(self, query: str, document: str) -> float:
        q_tokens = self._tokenize(query)
        d_tokens = self._tokenize(document)
        if not q_tokens or not d_tokens:
            return 0.0
        d_token_set = set(d_tokens)
        d_lower = document.lower()
        q_lower = query.lower()
        score = 0.0
        for qt in q_tokens:
            if qt in d_token_set:
                score += self._idf_cache.get(qt, 1.0)
        if q_lower in d_lower:
            score += 5.0
        for qt in q_tokens:
            for dt in d_token_set:
                if qt != dt and (dt.startswith(qt) or qt.startswith(dt)):
                    score += 0.5
        return round(score / (len(q_tokens) + 1), 4)

    def _tokenize(self, text: str) -> list[str]:
        if not text:
            return []
        tokens = re.split(r'[^a-zA-Z0-9]+', text.lower())
        return [t for t in tokens if len(t) >= 2]


class EmbeddingMatcher:
    """
    Semantic search using AIDE's vLLM embedding endpoint.
    Pre-computes entity embeddings at init; queries are embedded on the fly.
    Uses cosine similarity for ranking.

    API: POST https://vllm-aide-default-d4ai001.dvt100.service-now.com/v1/embeddings
    Model: tencent_KaLM_Embedding_Gemma3_12B_2511
    """

    DEFAULT_URL = "https://vllm-aide-default-d4ai001.dvt100.service-now.com/v1/embeddings"
    DEFAULT_MODEL = "tencent_KaLM_Embedding_Gemma3_12B_2511"
    BATCH_SIZE = 64  # Max texts per API call to avoid payload limits

    def __init__(self, url: str = None, model: str = None):
        import requests as _req
        self._requests = _req
        self._url = url or self.DEFAULT_URL
        self._model = model or self.DEFAULT_MODEL
        self._headers = {"Content-Type": "application/json"}
        self._pools = {}

        # Verify connectivity
        print(f"[EmbeddingMatcher] Using AIDE endpoint: {self._model}")
        test_emb = self._embed(["connection test"])
        if test_emb is None:
            raise ConnectionError(
                f"Cannot reach embedding endpoint at {self._url}")
        print(f"[EmbeddingMatcher] Connected — embedding dim: {len(test_emb[0])}")

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Call AIDE embedding API. Returns list of embedding vectors."""
        all_embeddings = []
        for i in range(0, len(texts), self.BATCH_SIZE):
            batch = texts[i:i + self.BATCH_SIZE]
            payload = json.dumps({
                "model": self._model,
                "input": batch,
            })
            try:
                resp = self._requests.request(
                    "POST", self._url, headers=self._headers,
                    data=payload, verify=False, timeout=120)
                resp.raise_for_status()
                data = resp.json()
                # Sort by index to maintain order
                items = sorted(data["data"], key=lambda x: x["index"])
                all_embeddings.extend([item["embedding"] for item in items])
            except Exception as e:
                print(f"[EmbeddingMatcher] API error on batch {i}: {e}")
                return None
        return all_embeddings

    def build_pool(self, pool_name: str, texts: list[str]):
        """Pre-compute embeddings for a named pool of documents."""
        print(f"[EmbeddingMatcher] Encoding {len(texts)} docs for '{pool_name}'...")
        embeddings = self._embed(texts)
        if embeddings is None:
            raise RuntimeError(f"Failed to embed pool '{pool_name}'")
        self._pools[pool_name] = {
            "texts": texts,
            "embeddings": np.array(embeddings, dtype=np.float32),
        }
        # Normalize for cosine similarity via dot product
        norms = np.linalg.norm(self._pools[pool_name]["embeddings"],
                               axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        self._pools[pool_name]["embeddings"] /= norms
        print(f"[EmbeddingMatcher] Pool '{pool_name}' ready — "
              f"{len(texts)} vectors, dim={self._pools[pool_name]['embeddings'].shape[1]}")

    def search(self, query: str, pool_name: str,
               candidate_indices: list[int] = None) -> list[tuple[int, float]]:
        """
        Score all (or filtered) documents in a pool against the query.

        Args:
            query: Search query string
            pool_name: Which pre-computed pool to search
            candidate_indices: Optional subset of indices to score

        Returns:
            List of (index, score) sorted descending by score
        """
        if pool_name not in self._pools:
            return []

        pool = self._pools[pool_name]

        # Embed query
        q_emb_raw = self._embed([query])
        if q_emb_raw is None:
            return []
        q_emb = np.array(q_emb_raw, dtype=np.float32)
        q_norm = np.linalg.norm(q_emb)
        if q_norm > 0:
            q_emb /= q_norm

        if candidate_indices is not None:
            subset_emb = pool["embeddings"][candidate_indices]
            scores = np.dot(subset_emb, q_emb.T).flatten()
            results = [(candidate_indices[i], float(scores[i]))
                       for i in range(len(candidate_indices))]
        else:
            scores = np.dot(pool["embeddings"], q_emb.T).flatten()
            results = [(i, float(scores[i])) for i in range(len(scores))]

        results.sort(key=lambda x: x[1], reverse=True)
        return results


# ============================================================================
# TOOL RESULT WRAPPER
# ============================================================================

class ToolResult:
    """Standardized tool response that agents can parse."""

    def __init__(self, tool_name: str, success: bool, data: Any = None,
                 message: str = "", result_count: int = 0):
        self.tool_name = tool_name
        self.success = success
        self.data = data
        self.message = message
        self.result_count = result_count

    def to_dict(self) -> dict:
        return {
            "tool": self.tool_name,
            "success": self.success,
            "result_count": self.result_count,
            "message": self.message,
            "data": self.data,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)

    def __repr__(self):
        return f"ToolResult({self.tool_name}, success={self.success}, results={self.result_count})"


# ============================================================================
# SIMULATED TOOL ENVIRONMENT
# ============================================================================

class SimToolEnvironment:
    """
    Loads sim_data.json and provides tool functions for the agent.
    Tracks all tool calls for evaluation.

    Args:
        sim_data_path: Path to sim_data.json
        use_embeddings: If True, use AIDE vLLM embedding endpoint.
                        Falls back to fuzzy matching if endpoint unreachable.
        embedding_url: AIDE embedding API URL (auto-detected)
        embedding_model: AIDE embedding model name (auto-detected)
    """

    DEFAULT_TOP_K = 10

    # Pool name constants
    POOL_CI = "cmdb"
    POOL_KB = "knowledge_base"
    POOL_MI = "major_incidents"
    POOL_PROB = "problems"
    POOL_GROUP = "assignment_groups"
    POOL_SVC = "services"

    def __init__(self, sim_data_path: str, use_embeddings: bool = True,
                 embedding_url: str = None, embedding_model: str = None):
        with open(sim_data_path, "r") as f:
            self._data = json.load(f)

        # Unpack entity pools
        self._cis = self._data["cmdb"]["configuration_items"]
        self._services = self._data["service_catalog"]["business_services"]
        self._offerings = self._data["service_catalog"]["service_offerings"]
        self._kb_articles = self._data["knowledge_base"]["articles"]
        self._major_incidents = self._data["major_incidents"]["records"]
        self._problems = self._data["problems"]["records"]
        self._groups = self._data["agent_directory"]["assignment_groups"]
        self._taxonomy = self._data["category_taxonomy"]
        self._priority_matrix = self._data["priority_matrix"]

        # Initialize matcher
        self._use_embeddings = False
        self._emb_matcher = None
        self._fuzzy_matcher = None

        if use_embeddings:
            try:
                self._emb_matcher = EmbeddingMatcher(
                    url=embedding_url, model=embedding_model)
                self._use_embeddings = True
            except Exception as e:
                print(f"[SimTools] WARNING: Embedding init failed: {e}")
                print("[SimTools] Falling back to fuzzy matching.")

        if not self._use_embeddings:
            self._fuzzy_matcher = FuzzyMatcher()

        # Build search indices
        self._build_indices()

        # Tool call log for evaluation
        self._call_log = []

        # Incident state tracking (for update/escalate)
        self._incident_states = {}

        # Incident store (loaded later via load_incidents)
        self._incidents = {}
        self._record_counter = 1

        mode = "embeddings" if self._use_embeddings else "fuzzy"
        print(f"[SimTools] Loaded environment ({mode} search): "
              f"{len(self._cis)} CIs, {len(self._services)} services, "
              f"{len(self._kb_articles)} KBs, {len(self._major_incidents)} MIs, "
              f"{len(self._problems)} problems, {len(self._groups)} groups")

    def _build_indices(self):
        """Build search indices — either embedding pools or fuzzy IDF."""
        # Pre-compute search texts per entity type
        self._ci_texts = [self._ci_search_text(ci) for ci in self._cis]
        self._kb_texts = [self._kb_search_text(kb) for kb in self._kb_articles]
        self._mi_texts = [self._mi_search_text(mi) for mi in self._major_incidents]
        self._prob_texts = [self._prob_search_text(p) for p in self._problems]
        self._group_texts = [self._group_search_text(g) for g in self._groups]
        self._svc_texts = [self._svc_search_text(s) for s in self._services]

        if self._use_embeddings:
            self._emb_matcher.build_pool(self.POOL_CI, self._ci_texts)
            self._emb_matcher.build_pool(self.POOL_KB, self._kb_texts)
            self._emb_matcher.build_pool(self.POOL_MI, self._mi_texts)
            self._emb_matcher.build_pool(self.POOL_PROB, self._prob_texts)
            self._emb_matcher.build_pool(self.POOL_GROUP, self._group_texts)
            self._emb_matcher.build_pool(self.POOL_SVC, self._svc_texts)
        else:
            all_texts = (self._ci_texts + self._kb_texts + self._mi_texts +
                         self._prob_texts + self._group_texts + self._svc_texts)
            self._fuzzy_matcher.build_index(all_texts)

    def _search_pool(self, query: str, pool_name: str, items: list[dict],
                     texts: list[str], candidate_indices: list[int] = None,
                     top_k: int = DEFAULT_TOP_K) -> list[dict]:
        """
        Unified search: works with either embedding or fuzzy matcher.

        Args:
            query: Search query
            pool_name: Entity pool name (for embedding matcher)
            items: The actual entity dicts
            texts: Pre-computed search texts (for fuzzy matcher)
            candidate_indices: Indices surviving filter (None = all)
            top_k: Max results

        Returns:
            Sanitized, ranked list of entity dicts
        """
        if not query:
            # No query — return first top_k from candidates
            if candidate_indices is not None:
                return [self._sanitize(items[i])
                        for i in candidate_indices[:top_k]]
            return [self._sanitize(item) for item in items[:top_k]]

        if self._use_embeddings:
            scored = self._emb_matcher.search(query, pool_name,
                                               candidate_indices)
            # Filter out very low scores (< 0.1 cosine similarity)
            return [self._sanitize(items[idx])
                    for idx, score in scored[:top_k] if score > 0.1]
        else:
            # Fuzzy matching
            if candidate_indices is not None:
                pairs = [(self._fuzzy_matcher.score(query, texts[i]), i)
                         for i in candidate_indices]
            else:
                pairs = [(self._fuzzy_matcher.score(query, texts[i]), i)
                         for i in range(len(items))]
            pairs.sort(key=lambda x: x[0], reverse=True)
            return [self._sanitize(items[idx])
                    for score, idx in pairs[:top_k] if score > 0]

    # --- Search text builders (what gets matched against queries) ---

    @staticmethod
    def _ci_search_text(ci: dict) -> str:
        parts = [ci.get("name", ""), ci.get("ci_class", ""),
                 ci.get("environment", "")]
        parts += ci.get("business_services", [])
        parts += ci.get("related_categories", [])
        return " ".join(str(p) for p in parts)

    @staticmethod
    def _kb_search_text(kb: dict) -> str:
        parts = [kb.get("title", ""), kb.get("number", "")]
        parts += kb.get("categories", [])
        parts.append(kb.get("subcategory", ""))
        return " ".join(str(p) for p in parts)

    @staticmethod
    def _mi_search_text(mi: dict) -> str:
        parts = [mi.get("short_description", ""), mi.get("number", ""),
                 mi.get("priority", "")]
        parts += mi.get("related_categories", [])
        parts += mi.get("affected_services", [])
        return " ".join(str(p) for p in parts)

    @staticmethod
    def _prob_search_text(p: dict) -> str:
        parts = [p.get("short_description", ""), p.get("number", ""),
                 p.get("state", "")]
        parts += p.get("related_categories", [])
        return " ".join(str(p_) for p_ in parts)

    @staticmethod
    def _group_search_text(g: dict) -> str:
        parts = [g.get("name", ""), g.get("type", ""),
                 g.get("escalation_level", "")]
        parts += g.get("supported_categories", [])
        return " ".join(str(p) for p in parts)

    @staticmethod
    def _svc_search_text(s: dict) -> str:
        parts = [s.get("name", ""), s.get("service_status", ""),
                 s.get("criticality", "")]
        parts += s.get("related_categories", [])
        return " ".join(str(p) for p in parts)

    # --- Logging ---

    def _log_call(self, tool_name: str, params: dict, result: ToolResult):
        self._call_log.append({
            "timestamp": datetime.now().isoformat(),
            "tool": tool_name,
            "params": params,
            "success": result.success,
            "result_count": result.result_count,
        })

    def get_call_log(self) -> list[dict]:
        return self._call_log

    def reset_call_log(self):
        self._call_log = []

    def reset_incident_state(self):
        self._incident_states = {}

    # ------------------------------------------------------------------
    # TOOL 1: search_cmdb
    # ------------------------------------------------------------------
    def search_cmdb(self, query: str = "", category: str = "",
                    ci_class: str = "", environment: str = "",
                    service: str = "", top_k: int = DEFAULT_TOP_K) -> ToolResult:
        """
        Search the CMDB for Configuration Items.

        Args:
            query: Free-text search (name, description, etc.)
            category: Filter by incident category
            ci_class: Filter by CI class (Server, Network Gear, etc.)
            environment: Filter by environment (PROD, STG, DEV, etc.)
            service: Filter by business service name
            top_k: Max results to return
        """
        params = {"query": query, "category": category, "ci_class": ci_class,
                  "environment": environment, "service": service, "top_k": top_k}

        # Build filtered index list
        indices = list(range(len(self._cis)))
        if category:
            indices = [i for i in indices
                       if category.lower() in
                       [c.lower() for c in self._cis[i].get("related_categories", [])]]
        if ci_class:
            indices = [i for i in indices
                       if ci_class.lower() in self._cis[i].get("ci_class", "").lower()]
        if environment:
            indices = [i for i in indices
                       if environment.upper() == self._cis[i].get("environment", "").upper()]
        if service:
            indices = [i for i in indices
                       if any(service.lower() in s.lower()
                              for s in self._cis[i].get("business_services", []))]

        results = self._search_pool(query, self.POOL_CI, self._cis,
                                     self._ci_texts, indices, top_k)

        result = ToolResult("search_cmdb", True, results,
                            f"Found {len(results)} configuration items",
                            len(results))
        self._log_call("search_cmdb", params, result)
        return result

    # ------------------------------------------------------------------
    # TOOL 2: query_knowledge_base
    # ------------------------------------------------------------------
    def query_knowledge_base(self, query: str = "", category: str = "",
                             subcategory: str = "",
                             top_k: int = DEFAULT_TOP_K) -> ToolResult:
        """
        Search the Knowledge Base for relevant articles.

        Args:
            query: Free-text search (symptoms, error messages, topics)
            category: Filter by category
            subcategory: Filter by subcategory
            top_k: Max results to return
        """
        params = {"query": query, "category": category,
                  "subcategory": subcategory, "top_k": top_k}

        indices = [i for i in range(len(self._kb_articles))
                   if self._kb_articles[i].get("workflow_state") == "Published"]
        if category:
            indices = [i for i in indices
                       if category.lower() in
                       [c.lower() for c in self._kb_articles[i].get("categories", [])]]
        if subcategory:
            indices = [i for i in indices
                       if subcategory.lower() ==
                       self._kb_articles[i].get("subcategory", "").lower()]

        results = self._search_pool(query, self.POOL_KB, self._kb_articles,
                                     self._kb_texts, indices, top_k)

        result = ToolResult("query_knowledge_base", True, results,
                            f"Found {len(results)} KB articles",
                            len(results))
        self._log_call("query_knowledge_base", params, result)
        return result

    # ------------------------------------------------------------------
    # TOOL 3: check_major_incidents
    # ------------------------------------------------------------------
    def check_major_incidents(self, query: str = "", category: str = "",
                              service: str = "", active_only: bool = False,
                              top_k: int = DEFAULT_TOP_K) -> ToolResult:
        """
        Check for related Major Incidents.

        Args:
            query: Free-text search
            category: Filter by category
            service: Filter by affected service
            active_only: If True, only return non-resolved MIs
            top_k: Max results to return
        """
        params = {"query": query, "category": category, "service": service,
                  "active_only": active_only, "top_k": top_k}

        indices = list(range(len(self._major_incidents)))
        if active_only:
            indices = [i for i in indices
                       if self._major_incidents[i].get("state")
                       not in ("Resolved", "Closed", "Cancelled")]
        if category:
            indices = [i for i in indices
                       if category.lower() in
                       [c.lower() for c in
                        self._major_incidents[i].get("related_categories", [])]]
        if service:
            indices = [i for i in indices
                       if any(service.lower() in s.lower()
                              for s in
                              self._major_incidents[i].get("affected_services", []))]

        results = self._search_pool(query, self.POOL_MI, self._major_incidents,
                                     self._mi_texts, indices, top_k)

        result = ToolResult("check_major_incidents", True, results,
                            f"Found {len(results)} major incidents",
                            len(results))
        self._log_call("check_major_incidents", params, result)
        return result

    # ------------------------------------------------------------------
    # TOOL 4: lookup_problems
    # ------------------------------------------------------------------
    def lookup_problems(self, query: str = "", category: str = "",
                        has_workaround: Optional[bool] = None,
                        top_k: int = DEFAULT_TOP_K) -> ToolResult:
        """
        Look up known Problem records.

        Args:
            query: Free-text search
            category: Filter by category
            has_workaround: Filter by workaround availability
            top_k: Max results to return
        """
        params = {"query": query, "category": category,
                  "has_workaround": has_workaround, "top_k": top_k}

        indices = list(range(len(self._problems)))
        if category:
            indices = [i for i in indices
                       if category.lower() in
                       [c.lower() for c in
                        self._problems[i].get("related_categories", [])]]
        if has_workaround is not None:
            indices = [i for i in indices
                       if self._problems[i].get("workaround_available") == has_workaround]

        results = self._search_pool(query, self.POOL_PROB, self._problems,
                                     self._prob_texts, indices, top_k)

        result = ToolResult("lookup_problems", True, results,
                            f"Found {len(results)} problem records",
                            len(results))
        self._log_call("lookup_problems", params, result)
        return result

    # ------------------------------------------------------------------
    # TOOL 5: get_assignment_groups
    # ------------------------------------------------------------------
    def get_assignment_groups(self, query: str = "", category: str = "",
                              escalation_level: str = "",
                              top_k: int = DEFAULT_TOP_K) -> ToolResult:
        """
        Find assignment groups for incident routing.

        Args:
            query: Free-text search (group name, specialty)
            category: Filter by supported category
            escalation_level: Filter by level (L1, L2, L3)
            top_k: Max results to return
        """
        params = {"query": query, "category": category,
                  "escalation_level": escalation_level, "top_k": top_k}

        indices = list(range(len(self._groups)))
        if category:
            indices = [i for i in indices
                       if category.lower() in
                       [c.lower() for c in
                        self._groups[i].get("supported_categories", [])]]
        if escalation_level:
            indices = [i for i in indices
                       if escalation_level.upper() ==
                       self._groups[i].get("escalation_level", "").upper()]

        results = self._search_pool(query, self.POOL_GROUP, self._groups,
                                     self._group_texts, indices, top_k)

        result = ToolResult("get_assignment_groups", True, results,
                            f"Found {len(results)} assignment groups",
                            len(results))
        self._log_call("get_assignment_groups", params, result)
        return result

    # ------------------------------------------------------------------
    # TOOL 6: get_service_catalog
    # ------------------------------------------------------------------
    def get_service_catalog(self, query: str = "", category: str = "",
                            include_offerings: bool = False,
                            top_k: int = DEFAULT_TOP_K) -> ToolResult:
        """
        Look up business services and optionally their offerings.

        Args:
            query: Free-text search
            category: Filter by related category
            include_offerings: If True, attach offerings to each service
            top_k: Max results to return
        """
        params = {"query": query, "category": category,
                  "include_offerings": include_offerings, "top_k": top_k}

        indices = list(range(len(self._services)))
        if category:
            indices = [i for i in indices
                       if category.lower() in
                       [c.lower() for c in
                        self._services[i].get("related_categories", [])]]

        results = self._search_pool(query, self.POOL_SVC, self._services,
                                     self._svc_texts, indices, top_k)

        # Attach offerings if requested
        if include_offerings:
            for svc in results:
                svc_id = svc.get("sys_id")
                svc["offerings"] = [
                    self._sanitize(o) for o in self._offerings
                    if o.get("parent_service_id") == svc_id
                ]

        result = ToolResult("get_service_catalog", True, results,
                            f"Found {len(results)} services",
                            len(results))
        self._log_call("get_service_catalog", params, result)
        return result

    # ------------------------------------------------------------------
    # TOOL 7: update_incident
    # ------------------------------------------------------------------
    def update_incident(self, incident_number: str, **fields) -> ToolResult:
        """
        Update incident fields. This is the agent's primary action tool.

        Args:
            incident_number: The incident to update (e.g. "INC0000001")
            **fields: Any of:
                category, subcategory, priority, urgency, impact,
                assignment_group, cmdb_ci, business_service,
                short_description, work_notes, state
        """
        VALID_FIELDS = {
            "category", "subcategory", "priority", "urgency", "impact",
            "assignment_group", "cmdb_ci", "business_service",
            "short_description", "work_notes", "state",
        }

        params = {"incident_number": incident_number, **fields}

        # Validate fields
        invalid = set(fields.keys()) - VALID_FIELDS
        if invalid:
            result = ToolResult("update_incident", False, None,
                                f"Invalid fields: {invalid}. "
                                f"Valid: {sorted(VALID_FIELDS)}", 0)
            self._log_call("update_incident", params, result)
            return result

        if not fields:
            result = ToolResult("update_incident", False, None,
                                "No fields provided to update", 0)
            self._log_call("update_incident", params, result)
            return result

        # Validate category against taxonomy
        if "category" in fields:
            cat = fields["category"]
            if cat not in self._taxonomy:
                result = ToolResult("update_incident", False, None,
                                    f"Invalid category '{cat}'. "
                                    f"Valid: {sorted(self._taxonomy.keys())}", 0)
                self._log_call("update_incident", params, result)
                return result

        # Validate subcategory against category
        if "subcategory" in fields:
            cat = fields.get("category",
                             self._incident_states.get(incident_number, {})
                             .get("category"))
            if cat and cat in self._taxonomy:
                valid_subcats = self._taxonomy[cat]["subcategories"]
                if fields["subcategory"] not in valid_subcats:
                    result = ToolResult("update_incident", False, None,
                                        f"Invalid subcategory '{fields['subcategory']}' "
                                        f"for category '{cat}'. "
                                        f"Valid: {valid_subcats}", 0)
                    self._log_call("update_incident", params, result)
                    return result

        # Validate priority
        if "priority" in fields:
            valid_pri = self._priority_matrix.get("available_priorities", [])
            if valid_pri and fields["priority"] not in valid_pri:
                result = ToolResult("update_incident", False, None,
                                    f"Invalid priority '{fields['priority']}'. "
                                    f"Valid: {valid_pri}", 0)
                self._log_call("update_incident", params, result)
                return result

        # Apply update
        if incident_number not in self._incident_states:
            self._incident_states[incident_number] = {}
        self._incident_states[incident_number].update(fields)

        result = ToolResult(
            "update_incident", True,
            {"incident_number": incident_number,
             "updated_fields": list(fields.keys()),
             "current_state": self._incident_states[incident_number]},
            f"Updated {len(fields)} field(s) on {incident_number}",
            len(fields))
        self._log_call("update_incident", params, result)
        return result

    # ------------------------------------------------------------------
    # TOOL 8: escalate_incident
    # ------------------------------------------------------------------
    def escalate_incident(self, incident_number: str,
                          reason: str = "",
                          target_group: str = "",
                          priority_override: str = "") -> ToolResult:
        """
        Escalate an incident — flag it for higher-level attention.

        Args:
            incident_number: The incident to escalate
            reason: Why this incident needs escalation
            target_group: Optional specific group to escalate to
            priority_override: Optional new priority level
        """
        params = {"incident_number": incident_number, "reason": reason,
                  "target_group": target_group,
                  "priority_override": priority_override}

        if not reason:
            result = ToolResult("escalate_incident", False, None,
                                "Escalation reason is required", 0)
            self._log_call("escalate_incident", params, result)
            return result

        # Apply escalation
        if incident_number not in self._incident_states:
            self._incident_states[incident_number] = {}

        esc_data = {
            "escalated": True,
            "escalation_reason": reason,
            "escalation_timestamp": datetime.now().isoformat(),
        }
        if target_group:
            esc_data["escalation_target_group"] = target_group
        if priority_override:
            valid_pri = self._priority_matrix.get("available_priorities", [])
            if valid_pri and priority_override not in valid_pri:
                result = ToolResult("escalate_incident", False, None,
                                    f"Invalid priority '{priority_override}'. "
                                    f"Valid: {valid_pri}", 0)
                self._log_call("escalate_incident", params, result)
                return result
            esc_data["priority"] = priority_override

        self._incident_states[incident_number].update(esc_data)

        result = ToolResult(
            "escalate_incident", True,
            {"incident_number": incident_number, **esc_data},
            f"Escalated {incident_number}: {reason}",
            1)
        self._log_call("escalate_incident", params, result)
        return result

    # ------------------------------------------------------------------
    # INCIDENT STORE (for WF2-WF4 tools)
    # ------------------------------------------------------------------
    def load_incidents(self, incidents: list):
        """Load incident records for tools that need full incident data."""
        self._incidents = {}
        for i, inc in enumerate(incidents):
            inc_data = inc.get("incident_data", inc)
            num = (inc_data.get("number") or inc_data.get("incident_number")
                   or f"INC{i+1:07d}")
            inc_data["_number"] = num
            self._incidents[num] = inc_data
        print(f"[SimTools] Loaded {len(self._incidents)} incidents into store")

    # ------------------------------------------------------------------
    # TOOL 9: get_record_details
    # ------------------------------------------------------------------
    def get_record_details(self, incident_number: str) -> ToolResult:
        """Get full incident record."""
        params = {"incident_number": incident_number}
        inc = self._incidents.get(incident_number)
        if not inc:
            result = ToolResult("get_record_details", False, None,
                                f"Incident {incident_number} not found", 0)
        else:
            safe = {k: v for k, v in inc.items()
                    if k not in ("_metadata", "_number", "category", "subcategory",
                                 "priority", "assignment_group")}
            result = ToolResult("get_record_details", True, safe,
                                f"Retrieved {incident_number}", 1)
        self._log_call("get_record_details", params, result)
        return result

    # ------------------------------------------------------------------
    # TOOL 10: get_record_metadata
    # ------------------------------------------------------------------
    def get_record_metadata(self, incident_number: str) -> ToolResult:
        """Get record metadata: table, sys_id, state."""
        params = {"incident_number": incident_number}
        inc = self._incidents.get(incident_number)
        if not inc:
            result = ToolResult("get_record_metadata", False, None,
                                f"Incident {incident_number} not found", 0)
        else:
            meta = {
                "table": "incident",
                "sys_id": hashlib.md5(incident_number.encode()).hexdigest()[:32],
                "number": incident_number,
                "state": inc.get("state", "New"),
                "created_on": inc.get("opened_at", inc.get("created_at", "")),
            }
            result = ToolResult("get_record_metadata", True, meta,
                                f"Metadata for {incident_number}", 1)
        self._log_call("get_record_metadata", params, result)
        return result

    # ------------------------------------------------------------------
    # TOOL 11: get_issue_readiness
    # ------------------------------------------------------------------
    def get_issue_readiness(self, incident_number: str) -> ToolResult:
        """Check if incident is active and ready for processing."""
        params = {"incident_number": incident_number}
        inc = self._incidents.get(incident_number)
        if not inc:
            result = ToolResult("get_issue_readiness", False, None,
                                f"Incident {incident_number} not found", 0)
        else:
            state = inc.get("state", "New")
            ready = state not in ("Resolved", "Closed", "Cancelled")
            result = ToolResult("get_issue_readiness", True,
                                {"ready": ready, "state": state,
                                 "reason": "Active" if ready else f"Incident is {state}"},
                                f"{'Ready' if ready else 'Not ready'}: {state}", 1)
        self._log_call("get_issue_readiness", params, result)
        return result

    # ------------------------------------------------------------------
    # TOOL 12: get_similar_records
    # ------------------------------------------------------------------
    def get_similar_records(self, incident_number: str,
                            top_k: int = 4) -> ToolResult:
        """Find similar past incidents from same category/subcategory."""
        params = {"incident_number": incident_number, "top_k": top_k}
        inc = self._incidents.get(incident_number)
        if not inc:
            result = ToolResult("get_similar_records", False, None,
                                f"Incident {incident_number} not found", 0)
            self._log_call("get_similar_records", params, result)
            return result

        cat = inc.get("category", "")
        subcat = inc.get("subcategory", "")
        similar = []
        for num, other in self._incidents.items():
            if num == incident_number:
                continue
            if other.get("category") == cat and other.get("subcategory") == subcat:
                similar.append({
                    "number": num,
                    "short_description": other.get("short_description", ""),
                    "resolution_notes": other.get("resolution_notes", ""),
                    "root_cause": other.get("root_cause", ""),
                    "state": other.get("state", ""),
                })
            if len(similar) >= top_k:
                break

        result = ToolResult("get_similar_records", True, similar,
                            f"Found {len(similar)} similar records", len(similar))
        self._log_call("get_similar_records", params, result)
        return result

    # ------------------------------------------------------------------
    # TOOL 13: web_search_simulated
    # ------------------------------------------------------------------
    def web_search_simulated(self, query: str, top_k: int = 5) -> ToolResult:
        """Simulated web search — returns generic ITSM guidance."""
        params = {"query": query, "top_k": top_k}
        results = [
            {"title": f"ITSM Best Practice: {query[:50]}",
             "snippet": f"Standard troubleshooting for '{query[:40]}': "
                        f"1) Check logs 2) Verify configuration 3) Test connectivity "
                        f"4) Escalate if unresolved after 30 minutes.",
             "source": "itsm-knowledge.example.com"},
            {"title": f"Technical Guide: Resolving {query[:40]}",
             "snippet": "Common resolution steps include restarting affected services, "
                        "clearing caches, verifying network connectivity, and checking "
                        "for recent changes in the environment.",
             "source": "techguides.example.com"},
        ]
        result = ToolResult("web_search_simulated", True, results[:top_k],
                            f"Found {min(top_k, len(results))} web results",
                            min(top_k, len(results)))
        self._log_call("web_search_simulated", params, result)
        return result

    # ------------------------------------------------------------------
    # TOOL 14: save_activity_notes
    # ------------------------------------------------------------------
    def save_activity_notes(self, incident_number: str,
                            notes: str, note_type: str = "work_note") -> ToolResult:
        """Save activity notes to an incident."""
        params = {"incident_number": incident_number, "notes": notes,
                  "note_type": note_type}
        if incident_number not in self._incident_states:
            self._incident_states[incident_number] = {}
        if "activity_notes" not in self._incident_states[incident_number]:
            self._incident_states[incident_number]["activity_notes"] = []
        self._incident_states[incident_number]["activity_notes"].append({
            "type": note_type,
            "content": notes,
            "timestamp": datetime.now().isoformat(),
        })
        result = ToolResult("save_activity_notes", True,
                            {"saved": True, "note_type": note_type},
                            f"Saved {note_type} on {incident_number}", 1)
        self._log_call("save_activity_notes", params, result)
        return result

    # ------------------------------------------------------------------
    # TOOL 15: set_mi_problem_linkage
    # ------------------------------------------------------------------
    def set_mi_problem_linkage(self, incident_number: str,
                                link_type: str = "",
                                link_to: str = "") -> ToolResult:
        """Link incident to a Major Incident or Problem record."""
        params = {"incident_number": incident_number,
                  "link_type": link_type, "link_to": link_to}
        if not link_type or link_type not in ("major_incident", "problem"):
            result = ToolResult("set_mi_problem_linkage", False, None,
                                "link_type must be 'major_incident' or 'problem'", 0)
            self._log_call("set_mi_problem_linkage", params, result)
            return result
        if not link_to:
            result = ToolResult("set_mi_problem_linkage", False, None,
                                "link_to (record number) is required", 0)
            self._log_call("set_mi_problem_linkage", params, result)
            return result

        if incident_number not in self._incident_states:
            self._incident_states[incident_number] = {}
        key = f"linked_{link_type}"
        if key not in self._incident_states[incident_number]:
            self._incident_states[incident_number][key] = []
        self._incident_states[incident_number][key].append(link_to)

        result = ToolResult("set_mi_problem_linkage", True,
                            {"incident": incident_number, "link_type": link_type,
                             "linked_to": link_to},
                            f"Linked {incident_number} to {link_type} {link_to}", 1)
        self._log_call("set_mi_problem_linkage", params, result)
        return result

    # ------------------------------------------------------------------
    # TOOL 16: get_usecase_config
    # ------------------------------------------------------------------
    def get_usecase_config(self, table_name: str = "incident") -> ToolResult:
        """Get available record types for creation."""
        params = {"table_name": table_name}
        config = {
            "incident": "Incident records for IT issues",
            "incident_task": "Sub-tasks for incident resolution",
            "change_request": "Change requests for planned modifications",
            "problem": "Problem records for root cause tracking",
            "kb_knowledge": "Knowledge base articles",
        }
        result = ToolResult("get_usecase_config", True, config,
                            f"{len(config)} table types available", len(config))
        self._log_call("get_usecase_config", params, result)
        return result

    # ------------------------------------------------------------------
    # TOOL 17: get_fields_from_table
    # ------------------------------------------------------------------
    def get_fields_from_table(self, table_name: str) -> ToolResult:
        """Get field schema for a table type."""
        params = {"table_name": table_name}
        schemas = {
            "incident_task": {
                "short_description": {"type": "string", "required": True},
                "assignment_group": {"type": "string", "required": True},
                "priority": {"type": "string", "required": False},
                "state": {"type": "string", "required": False},
                "parent": {"type": "string", "required": True,
                           "description": "Parent incident number"},
            },
            "change_request": {
                "short_description": {"type": "string", "required": True},
                "type": {"type": "string", "required": True,
                         "options": ["Standard", "Normal", "Emergency"]},
                "assignment_group": {"type": "string", "required": True},
                "risk": {"type": "string", "options": ["High", "Medium", "Low"]},
                "impact": {"type": "string", "options": ["High", "Medium", "Low"]},
            },
            "problem": {
                "short_description": {"type": "string", "required": True},
                "assignment_group": {"type": "string", "required": True},
                "priority": {"type": "string", "required": False},
                "related_incident": {"type": "string", "required": False},
            },
        }
        schema = schemas.get(table_name)
        if not schema:
            result = ToolResult("get_fields_from_table", False, None,
                                f"Unknown table: {table_name}", 0)
        else:
            result = ToolResult("get_fields_from_table", True, schema,
                                f"Schema for {table_name}", 1)
        self._log_call("get_fields_from_table", params, result)
        return result

    # ------------------------------------------------------------------
    # TOOL 18: create_record
    # ------------------------------------------------------------------
    def create_record(self, table_name: str, fields: dict) -> ToolResult:
        """Create a new record in a simulated table."""
        params = {"table_name": table_name, "fields": fields}
        rec_num = f"{table_name.upper()[:3]}{self._record_counter:07d}"
        self._record_counter += 1
        created = {
            "number": rec_num,
            "sys_id": hashlib.md5(rec_num.encode()).hexdigest()[:32],
            "table": table_name,
            **fields,
        }
        if "created_records" not in self._incident_states:
            self._incident_states["_created_records"] = []
        self._incident_states["_created_records"].append(created)

        result = ToolResult("create_record", True, created,
                            f"Created {table_name} record {rec_num}", 1)
        self._log_call("create_record", params, result)
        return result

    # ------------------------------------------------------------------
    # TOOL 19: get_child_incidents
    # ------------------------------------------------------------------
    def get_child_incidents(self, incident_number: str) -> ToolResult:
        """Get child incidents (simulated — returns 0-2 related incidents)."""
        params = {"incident_number": incident_number}
        inc = self._incidents.get(incident_number)
        if not inc:
            result = ToolResult("get_child_incidents", False, None,
                                f"Incident {incident_number} not found", 0)
            self._log_call("get_child_incidents", params, result)
            return result

        # Simulate: pick incidents from same category as "children"
        cat = inc.get("category", "")
        children = []
        for num, other in self._incidents.items():
            if num == incident_number:
                continue
            if other.get("category") == cat and len(children) < 2:
                children.append({
                    "number": num,
                    "short_description": other.get("short_description", ""),
                    "state": other.get("state", ""),
                    "priority": other.get("priority", ""),
                })
        result = ToolResult("get_child_incidents", True, children,
                            f"Found {len(children)} child incidents", len(children))
        self._log_call("get_child_incidents", params, result)
        return result

    # ------------------------------------------------------------------
    # TOOL 20: get_related_records
    # ------------------------------------------------------------------
    def get_related_records(self, incident_number: str) -> ToolResult:
        """Get all related records: problems, changes, tasks."""
        params = {"incident_number": incident_number}
        inc = self._incidents.get(incident_number)
        if not inc:
            result = ToolResult("get_related_records", False, None,
                                f"Incident {incident_number} not found", 0)
            self._log_call("get_related_records", params, result)
            return result

        meta = inc.get("_metadata", {})
        combined = {**inc, **meta}

        related = {
            "problems": combined.get("related_problems",
                        combined.get("problem_references", [])),
            "changes": combined.get("related_changes", []),
            "tasks": combined.get("incident_tasks", []),
            "kb_articles": combined.get("related_kb_articles",
                           combined.get("kb_references", [])),
        }
        result = ToolResult("get_related_records", True, related,
                            f"Related records for {incident_number}", 1)
        self._log_call("get_related_records", params, result)
        return result

    # ------------------------------------------------------------------
    # TOOL 21: update_post_incident_summary
    # ------------------------------------------------------------------
    def update_post_incident_summary(self, incident_number: str,
                                      report: str) -> ToolResult:
        """Save PIR report to incident."""
        params = {"incident_number": incident_number, "report": report[:200]}
        if incident_number not in self._incident_states:
            self._incident_states[incident_number] = {}
        self._incident_states[incident_number]["pir_report"] = report
        self._incident_states[incident_number]["pir_generated_at"] = \
            datetime.now().isoformat()

        result = ToolResult("update_post_incident_summary", True,
                            {"saved": True, "report_length": len(report)},
                            f"PIR report saved for {incident_number}", 1)
        self._log_call("update_post_incident_summary", params, result)
        return result

    # ------------------------------------------------------------------
    # HELPER: get_taxonomy (read-only reference for agent)
    # ------------------------------------------------------------------
    def get_taxonomy(self) -> ToolResult:
        """Return the full category taxonomy for agent reference."""
        result = ToolResult("get_taxonomy", True, self._taxonomy,
                            f"{len(self._taxonomy)} categories available",
                            len(self._taxonomy))
        self._log_call("get_taxonomy", {}, result)
        return result

    # ------------------------------------------------------------------
    # HELPER: get_priority_matrix (read-only reference for agent)
    # ------------------------------------------------------------------
    def get_priority_matrix(self) -> ToolResult:
        """Return the priority matrix for agent reference."""
        result = ToolResult("get_priority_matrix", True, self._priority_matrix,
                            "Priority matrix returned", 1)
        self._log_call("get_priority_matrix", {}, result)
        return result

    # ------------------------------------------------------------------
    # EVALUATION HELPERS
    # ------------------------------------------------------------------
    def get_incident_state(self, incident_number: str) -> dict:
        """Get current state of an incident (for evaluation)."""
        return self._incident_states.get(incident_number, {})

    def get_all_incident_states(self) -> dict:
        """Get all tracked incident states (for evaluation)."""
        return self._incident_states.copy()

    def get_tool_stats(self) -> dict:
        """Summary statistics of tool usage (for evaluation)."""
        stats = defaultdict(lambda: {"calls": 0, "successes": 0, "failures": 0})
        for entry in self._call_log:
            tool = entry["tool"]
            stats[tool]["calls"] += 1
            if entry["success"]:
                stats[tool]["successes"] += 1
            else:
                stats[tool]["failures"] += 1
        return dict(stats)

    # ------------------------------------------------------------------
    # Generic sanitizer
    # ------------------------------------------------------------------
    @staticmethod
    def _sanitize(record: dict) -> dict:
        """Remove ground-truth labels before returning to agent."""
        return {k: v for k, v in record.items()
                if k not in ("is_real", "original_ref")}

    # ------------------------------------------------------------------
    # TOOL DEFINITIONS (for agent system prompt / function calling)
    # ------------------------------------------------------------------
    @staticmethod
    def get_tool_definitions() -> list[dict]:
        """Return OpenAI-style function definitions for all tools."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_cmdb",
                    "description": "Search the CMDB for Configuration Items by name, category, class, environment, or service.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Free-text search query"},
                            "category": {"type": "string", "description": "Filter by incident category"},
                            "ci_class": {"type": "string", "description": "Filter by CI class (Server, Network Gear, Application, etc.)"},
                            "environment": {"type": "string", "description": "Filter by environment (PROD, STG, DEV, etc.)"},
                            "service": {"type": "string", "description": "Filter by business service name"},
                            "top_k": {"type": "integer", "description": "Max results (default 10)", "default": 10},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "query_knowledge_base",
                    "description": "Search the Knowledge Base for articles matching symptoms, errors, or topics.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Free-text search (symptoms, errors, topics)"},
                            "category": {"type": "string", "description": "Filter by category"},
                            "subcategory": {"type": "string", "description": "Filter by subcategory"},
                            "top_k": {"type": "integer", "description": "Max results (default 10)", "default": 10},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "check_major_incidents",
                    "description": "Check for active or related Major Incidents that may explain the current issue.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Free-text search"},
                            "category": {"type": "string", "description": "Filter by category"},
                            "service": {"type": "string", "description": "Filter by affected service"},
                            "active_only": {"type": "boolean", "description": "Only return active (non-resolved) MIs", "default": False},
                            "top_k": {"type": "integer", "description": "Max results (default 10)", "default": 10},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "lookup_problems",
                    "description": "Look up known Problem records that may be related to the incident.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Free-text search"},
                            "category": {"type": "string", "description": "Filter by category"},
                            "has_workaround": {"type": "boolean", "description": "Filter by workaround availability"},
                            "top_k": {"type": "integer", "description": "Max results (default 10)", "default": 10},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_assignment_groups",
                    "description": "Find assignment groups to route the incident to, by category, level, or name.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Free-text search (group name, specialty)"},
                            "category": {"type": "string", "description": "Filter by supported category"},
                            "escalation_level": {"type": "string", "description": "Filter by level (L1, L2, L3)"},
                            "top_k": {"type": "integer", "description": "Max results (default 10)", "default": 10},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_service_catalog",
                    "description": "Look up business services and their offerings.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Free-text search"},
                            "category": {"type": "string", "description": "Filter by related category"},
                            "include_offerings": {"type": "boolean", "description": "Include service offerings", "default": False},
                            "top_k": {"type": "integer", "description": "Max results (default 10)", "default": 10},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "update_incident",
                    "description": "Update incident fields: category, subcategory, priority, urgency, impact, assignment_group, cmdb_ci, business_service, short_description, work_notes, state.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "incident_number": {"type": "string", "description": "Incident number (e.g. INC0000001)"},
                            "category": {"type": "string"},
                            "subcategory": {"type": "string"},
                            "priority": {"type": "string"},
                            "urgency": {"type": "string"},
                            "impact": {"type": "string"},
                            "assignment_group": {"type": "string"},
                            "cmdb_ci": {"type": "string"},
                            "business_service": {"type": "string"},
                            "short_description": {"type": "string"},
                            "work_notes": {"type": "string"},
                            "state": {"type": "string"},
                        },
                        "required": ["incident_number"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "escalate_incident",
                    "description": "Escalate an incident to a higher-level group with a reason.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "incident_number": {"type": "string", "description": "Incident number"},
                            "reason": {"type": "string", "description": "Escalation reason (required)"},
                            "target_group": {"type": "string", "description": "Target group for escalation"},
                            "priority_override": {"type": "string", "description": "New priority level"},
                        },
                        "required": ["incident_number", "reason"],
                    },
                },
            },
        ]


# ============================================================================
# QUICK TEST
# ============================================================================

if __name__ == "__main__":
    import sys
    import argparse as _ap

    _parser = _ap.ArgumentParser(description="Test sim_tools")
    _parser.add_argument("sim_data", nargs="?", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "data", "sim_data.json"))
    _parser.add_argument("--no-embeddings", action="store_true",
                         help="Use fuzzy matching instead of embeddings")
    _args = _parser.parse_args()

    env = SimToolEnvironment(_args.sim_data,
                             use_embeddings=not _args.no_embeddings)

    print("\n--- search_cmdb('DNS server', category='Network') ---")
    r = env.search_cmdb(query="DNS server", category="Network", top_k=5)
    print(r.to_json())

    print("\n--- query_knowledge_base('VPN connection drops') ---")
    r = env.query_knowledge_base(query="VPN connection drops", top_k=5)
    print(r.to_json())

    print("\n--- check_major_incidents(category='Network') ---")
    r = env.check_major_incidents(category="Network", top_k=5)
    print(r.to_json())

    print("\n--- lookup_problems(query='timeout', has_workaround=True) ---")
    r = env.lookup_problems(query="timeout", has_workaround=True, top_k=5)
    print(r.to_json())

    print("\n--- get_assignment_groups(category='Network', escalation_level='L2') ---")
    r = env.get_assignment_groups(category="Network", escalation_level="L2", top_k=5)
    print(r.to_json())

    print("\n--- get_service_catalog(category='Network', include_offerings=True) ---")
    r = env.get_service_catalog(category="Network", include_offerings=True, top_k=3)
    print(r.to_json())

    print("\n--- update_incident('INC0000001', category='Network', priority='P2') ---")
    r = env.update_incident("INC0000001", category="Network", priority="P2",
                            assignment_group="Network-L1")
    print(r.to_json())

    print("\n--- escalate_incident('INC0000001', reason='Major outage') ---")
    r = env.escalate_incident("INC0000001", reason="Related to active major incident",
                              target_group="Network-L2", priority_override="P1")
    print(r.to_json())

    print("\n--- Tool Usage Stats ---")
    print(json.dumps(env.get_tool_stats(), indent=2))

    print("\n--- Incident State ---")
    print(json.dumps(env.get_incident_state("INC0000001"), indent=2))