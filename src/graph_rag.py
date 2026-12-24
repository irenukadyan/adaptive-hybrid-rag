"""
Module: graph_rag.py
Purpose:
    Implements lightweight GraphRAG triple extraction and multi-hop entity traversal.
    Extracts structured `(Entity 1) --[RELATION]--> (Entity 2)` edges during indexing and
    retrieves matching relationship subgraphs during queries to answer cross-document links.
"""

import json
import re
from pathlib import Path
from src.llm_client import ResilientLLMClient

class GraphRAGEngine:
    """Extracts and queries entity-relationship triples alongside Hybrid Vector + BM25 search."""

    def __init__(self, graph_path: Path, llm: ResilientLLMClient, fast_model: str):
        self.graph_path = graph_path
        self.llm = llm
        self.fast_model = fast_model
        self.edges: list[dict] = json.loads(self.graph_path.read_text(encoding="utf-8")) if self.graph_path.exists() else []

    def index_document_triples(self, master_id: str, filename: str, md_text: str, allowed_roles: list[str]):
        """Extracts key entity-relationship triples as strict JSON to prevent truncation."""
        prompt = (
            "Extract up to 8 key factual relationships from this document as strict JSON: "
            '{"triples": [{"source": "Entity1", "relation": "RELATION_TYPE", "target": "Entity2"}]}.\n\n'
            f"Document ({filename}):\n{md_text[:3000]}"
        )
        raw = self.llm.chat([{"role": "user", "content": prompt}], model=self.fast_model, json_mode=True, max_tokens=500)
        parsed = json.loads(raw).get("triples", [])
        for t in parsed:
            self.edges.append({
                "master_id": master_id,
                "filename": filename,
                "allowed_roles": allowed_roles,
                "source": str(t.get("source", "")),
                "relation": str(t.get("relation", "")),
                "target": str(t.get("target", ""))
            })
        self.graph_path.write_text(json.dumps(self.edges, indent=2), encoding="utf-8")

    def query_subgraph(self, master_id: str, user_role: str, query: str, max_edges: int = 8) -> str:
        """Retrieves RBAC-filtered graph triples matching query terms for multi-hop reasoning."""
        q_words = set(re.findall(r"[a-z0-9]+", query.lower()))
        eligible = [e for e in self.edges if e["master_id"] == master_id and user_role in e.get("allowed_roles", [])]

        scored = []
        for e in eligible:
            edge_str = f"({e['source']}) --[{e['relation']}]--> ({e['target']}) [Source: {e['filename']}]"
            overlap = len(q_words & set(re.findall(r"[a-z0-9]+", edge_str.lower())))
            scored.append((overlap, edge_str))

        top_edges = [s[1] for s in sorted(scored, key=lambda x: x[0], reverse=True)[:max_edges]]
        return "\n".join(top_edges)
