"""
Module: hybrid_retriever.py
Purpose:
    Implements Hybrid Retrieval combining Dense Semantic Similarity, Sparse Keyword Scoring (BM25-style),
    and Exact Domain Code Boosting (CPT codes, PO/Invoice numbers, ICD-10 codes) merged via
    Reciprocal Rank Fusion (RRF), strictly filtered by `master_id` and `user_role` ACLs.
"""

import re
import math
from collections import Counter

class HybridRRFEngine:
    """In-memory Hybrid Search + Reciprocal Rank Fusion (RRF) engine mirroring our Postgres ParadeDB SQL function."""

    def __init__(self, cfg: dict):
        self.r_cfg = cfg["retrieval"]

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"[a-z0-9.]+", text.lower())

    def _cosine_dense_score(self, q_tokens: list[str], doc_tokens: list[str]) -> float:
        """Computes normalized TF-cosine semantic similarity between query and child/parent text."""
        qc, dc = Counter(q_tokens), Counter(doc_tokens)
        shared = set(qc) & set(dc)
        dot = sum(qc[w] * dc[w] for w in shared)
        norm = math.sqrt(sum(v * v for v in qc.values())) * math.sqrt(sum(v * v for v in dc.values()))
        return dot / norm if norm else 0.0

    def _bm25_and_code_score(self, query: str, q_tokens: list[str], doc_text: str, doc_tokens: list[str]) -> float:
        """Computes exact keyword overlap plus high-precision boosts for CPT, ICD-10, PO, and Invoice codes."""
        dc = Counter(doc_tokens)
        keyword_hits = sum(min(dc[w], 3) for w in set(q_tokens))
        codes = re.findall(r"\b\d{4,5}\b|[a-z]\d{2}\.\d+|po-\d+|inv-\d+", query.lower())
        code_boost = sum(self.r_cfg["exact_code_boost"] * 10 for c in codes if c in doc_text.lower())
        return float(keyword_hits) + code_boost

    def search(self, chunks: list[dict], master_id: str, user_role: str, query: str, top_k: int = None) -> list[dict]:
        """
        Executes RBAC-filtered Hybrid Search with Parent-Child expansion and Reciprocal Rank Fusion (RRF).
        """
        k = top_k or self.r_cfg["top_k"]
        rrf_k = self.r_cfg["rrf_k"]

        # 1. Enforce strict Entity + Document-Level ACL security boundary BEFORE scoring
        eligible = [
            c for c in chunks
            if c["master_id"] == master_id and user_role in c.get("allowed_roles", [])
        ]
        if not eligible:
            return []

        q_tokens = self._tokenize(query)
        scored = []
        for c in eligible:
            # Score against fine-grained child snippets (Small-to-Big) and take best match per parent
            best_dense = max(
                (self._cosine_dense_score(q_tokens, self._tokenize(ch)) for ch in c["child_snippets"]),
                default=0.0
            )
            p_tokens = self._tokenize(c["parent_text"])
            sparse = self._bm25_and_code_score(query, q_tokens, c["parent_text"], p_tokens)
            scored.append({"chunk": c, "dense": best_dense, "sparse": sparse})

        # 2. Rank independently by Dense Vector and Sparse BM25, then fuse via Reciprocal Rank Fusion (RRF)
        dense_ranked = sorted(scored, key=lambda x: x["dense"], reverse=True)
        sparse_ranked = sorted(scored, key=lambda x: x["sparse"], reverse=True)

        dense_ranks = {item["chunk"]["chunk_uid"]: rank for rank, item in enumerate(dense_ranked, 1)}
        sparse_ranks = {item["chunk"]["chunk_uid"]: rank for rank, item in enumerate(sparse_ranked, 1)}

        for item in scored:
            uid = item["chunk"]["chunk_uid"]
            item["rrf_score"] = (1.0 / (rrf_k + dense_ranks[uid])) + (1.0 / (rrf_k + sparse_ranks[uid]))

        fused = sorted(scored, key=lambda x: x["rrf_score"], reverse=True)[:k]
        return [{"rrf_score": round(f["rrf_score"], 5), **f["chunk"]} for f in fused]
