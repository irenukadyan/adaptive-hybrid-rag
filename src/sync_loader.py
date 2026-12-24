"""
Module: sync_loader.py
Purpose:
    Handles data ingestion and index synchronization for `adaptive-hybrid-rag`.
    Supports two seamless input sources:
      1. Upstream Repo 1 (`multimodal-doc-ingest`) SQLite catalog (`ingest_catalog.db`)
      2. Standalone `samples/` directory (`<master_id>__<doc_type>__<filename>.md`)
"""

import json
import sqlite3
from pathlib import Path
from src.catalog_store import MultiTenantCatalogStore
from src.chunker import DocumentAwareChunker
from src.graph_rag import GraphRAGEngine

class CatalogSyncLoader:
    """Syncs canonical Markdown artifacts into the multi-tenant catalog, chunk index, and GraphRAG store."""

    def __init__(self, cfg: dict, index_path: Path, catalog: MultiTenantCatalogStore,
                 chunker: DocumentAwareChunker, graph_rag: GraphRAGEngine):
        self.cfg = cfg
        self.index_path = index_path
        self.catalog = catalog
        self.chunker = chunker
        self.graph_rag = graph_rag

    def _index_doc(self, chunks: list[dict], tenant_id: str, domain_id: str, master_id: str,
                   canonical_name: str, exact_key: str, filename: str, doc_type: str,
                   md_text: str, roles: list[str], tokens: int = None, meta_json: str = "{}") -> int:
        """Registers one document in SQLite, builds contextual chunks, and extracts GraphRAG triples."""
        self.catalog.upsert_entity_and_doc(
            tenant_id=tenant_id, domain_id=domain_id, master_id=master_id,
            canonical_name=canonical_name, exact_key=exact_key, filename=filename,
            doc_type=doc_type, allowed_roles=roles,
            token_estimate=tokens or (len(md_text) // 4), metadata_json=meta_json
        )

        new_chunks = self.chunker.chunk_document(master_id, filename, doc_type, md_text, allowed_roles=roles)
        for ch in new_chunks:
            ch["tenant_id"] = tenant_id
            ch["domain_id"] = domain_id
        chunks.extend(new_chunks)

        if self.cfg.get("enable_graph_rag", False):
            self.graph_rag.index_document_triples(master_id, filename, md_text, allowed_roles=roles)

        return len(new_chunks)

    def sync_from_repo1(self, chunks: list[dict], ingest_db_path: Path, tenant_id: str,
                        domain_id: str, roles: list[str]) -> int:
        """Imports verified Markdown & Master Entities from Repo 1's SQLite catalog."""
        conn = sqlite3.connect(ingest_db_path)
        cur = conn.cursor()
        cur.execute("""
            SELECT d.master_id, m.canonical_name, m.exact_key, d.filename, d.doc_type, d.token_estimate, d.md_path, d.metadata_json
            FROM ingested_docs d
            LEFT JOIN master_entities m ON d.master_id = m.master_id
        """)
        rows = cur.fetchall()
        conn.close()

        indexed = {(c.get("tenant_id"), c.get("domain_id"), c["filename"]) for c in chunks}
        repo1_root = ingest_db_path.resolve().parent.parent
        added = 0

        for mid, cname, ekey, fname, dtype, tokens, md_path, meta_json in rows:
            resolved_md = Path(md_path) if Path(md_path).is_absolute() else (repo1_root / md_path)
            if (tenant_id, domain_id, fname) in indexed or not resolved_md.exists():
                continue
            added += self._index_doc(
                chunks, tenant_id, domain_id, mid, cname or "UNKNOWN", ekey or "",
                fname, dtype or "general", resolved_md.read_text(encoding="utf-8"), roles, tokens, meta_json or "{}"
            )

        self.index_path.write_text(json.dumps(chunks, indent=2), encoding="utf-8")
        return added

    def sync_from_samples(self, chunks: list[dict], samples_dir: Path, tenant_id: str,
                          domain_id: str, roles: list[str]) -> int:
        """Standalone fallback loader parsing `<master_id>__<doc_type>__<filename>.md` files."""
        indexed = {(c.get("tenant_id"), c.get("domain_id"), c["filename"]) for c in chunks}
        added = 0

        for md_file in sorted(samples_dir.glob("*.md")):
            parts = md_file.stem.split("__")
            if len(parts) != 3:
                continue
            mid, dtype, orig_name = parts[0], parts[1], f"{parts[2]}.md"
            if (tenant_id, domain_id, orig_name) in indexed:
                continue
            added += self._index_doc(
                chunks, tenant_id, domain_id, mid, "SAMPLE_ENTITY", "",
                orig_name, dtype, md_file.read_text(encoding="utf-8"), roles
            )

        self.index_path.write_text(json.dumps(chunks, indent=2), encoding="utf-8")
        return added
