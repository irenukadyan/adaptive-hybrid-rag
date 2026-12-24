"""
Module: hybrid_retriever.py
Purpose:
    Two-Stage Hybrid Retrieval & Reranking Engine:
      - Stage 1 (Broad Recall): Fuses Dense Semantic Cosine + Sparse BM25 + Exact Domain Code Boost
        via Reciprocal Rank Fusion (RRF) to pull the top 10 candidate chunks.
      - Stage 2 (High-Precision Reranking): Scores exact query-phrase & numeric/code proximity on
        the top 10 candidates to promote the exact matching row into the final top-K.
"""

import re
import math
from collections import Counter

class HybridRRFEngine:
    """Two-stage Hybrid RRF + Reranker engine with dynamic ABAC/RBAC document-type filtering."""

    def __init__(self, cfg: dict):
        self.r_cfg = cfg["retrieval"]

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"[a-z0-9.]+", text.lower())

    def _cosine_dense_score(self, q_tokens: list[str], doc_tokens: list[str]) -> float:
        qc, dc = Counter(q_tokens), Counter(doc_tokens)
        shared = set(qc) & set(dc)
        dot = sum(qc[w] * dc[w] for w in shared)
        norm = math.sqrt(sum(v * v for v in qc.values())) * math.sqrt(sum(v * v for v in dc.values()))
        return dot / norm if norm else 0.0

    def _bm25_and_code_score(self, query: str, q_tokens: list[str], doc_text: str, doc_tokens: list[str]) -> float:
        dc = Counter(doc_tokens)
        keyword_hits = sum(min(dc[w], 3) for w in set(q_tokens))
        codes = re.findall(r"\b\d{4,5}\b|[a-z]\d{2}\.\d+|po-\d+|inv-\d+", query.lower())
        code_boost = sum(self.r_cfg["exact_code_boost"] * 10 for c in codes if c in doc_text.lower())
        return float(keyword_hits) + code_boost

    def _rerank_score(self, query: str, q_tokens: list[str], chunk_text: str) -> float:
        """Stage-2 Cross-Encoder style precision scorer: rewards dense term proximity and tabular dollar/code lines."""
        lower_chunk = chunk_text.lower()
        meaningful_q = [t for t in set(q_tokens) if len(t) > 2]
        coverage = sum(1 for t in meaningful_q if t in lower_chunk) / max(len(meaningful_q), 1)
        has_currency_or_code = 0.25 if re.search(r"\$\d+|\b\d{5}\b", lower_chunk) else 0.0
        return coverage + has_currency_or_code

    def search(self, chunks: list[dict], master_id: str, allowed_doc_types: list[str], query: str, top_k: int = None) -> list[dict]:
        """Executes RBAC-filtered Hybrid RRF (Top-10) followed by Stage-2 Reranking (Top-K)."""
        k = top_k or self.r_cfg["top_k"]
        rrf_k = self.r_cfg["rrf_k"]

        eligible = [
            c for c in chunks
            if c["master_id"] == master_id and c.get("doc_type") in allowed_doc_types
        ]
        if not eligible:
            return []

        q_tokens = self._tokenize(query)
        scored = []
        for c in eligible:
            best_dense = max(
                (self._cosine_dense_score(q_tokens, self._tokenize(ch)) for ch in c["child_snippets"]),
                default=0.0
            )
            p_tokens = self._tokenize(c["parent_text"])
            sparse = self._bm25_and_code_score(query, q_tokens, c["parent_text"], p_tokens)
            scored.append({"chunk": c, "dense": best_dense, "sparse": sparse})

        dense_ranked = sorted(scored, key=lambda x: x["dense"], reverse=True)
        sparse_ranked = sorted(scored, key=lambda x: x["sparse"], reverse=True)

        dense_ranks = {item["chunk"]["chunk_uid"]: rank for rank, item in enumerate(dense_ranked, 1)}
        sparse_ranks = {item["chunk"]["chunk_uid"]: rank for rank, item in enumerate(sparse_ranked, 1)}

        for item in scored:
            uid = item["chunk"]["chunk_uid"]
            item["rrf_score"] = (1.0 / (rrf_k + dense_ranks[uid])) + (1.0 / (rrf_k + sparse_ranks[uid]))

        # Stage 1: Pull top 10 RRF candidates -> Stage 2: Rerank to final top_k
        top_10_candidates = sorted(scored, key=lambda x: x["rrf_score"], reverse=True)[:10]
        for item in top_10_candidates:
            item["final_score"] = item["rrf_score"] + (0.05 * self._rerank_score(query, q_tokens, item["chunk"]["parent_text"]))

        reranked = sorted(top_10_candidates, key=lambda x: x["final_score"], reverse=True)[:k]
        return [{"rrf_score": round(f["final_score"], 5), **f["chunk"]} for f in reranked]
