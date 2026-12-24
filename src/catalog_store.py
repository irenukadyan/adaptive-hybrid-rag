"""
Module: catalog_store.py
Purpose:
    Multi-Tenant Master Entity Index (MPI/MDM) and Role-Scoped Query Cache.
    Documents store only their immutable `doc_type`; manifest token counts are computed dynamically
    against `allowed_doc_types` resolved from the Admin RBAC policy map.
"""

import hashlib
import sqlite3
from datetime import datetime
from pathlib import Path

class MultiTenantCatalogStore:
    """Unified multi-tenant relational catalog and role-scoped query cache."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS master_entities (
                tenant_id TEXT NOT NULL,
                domain_id TEXT NOT NULL,
                master_id TEXT NOT NULL,
                canonical_name TEXT NOT NULL,
                exact_key TEXT,
                PRIMARY KEY (tenant_id, domain_id, master_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT NOT NULL,
                domain_id TEXT NOT NULL,
                master_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                token_estimate INTEGER NOT NULL,
                metadata_json TEXT DEFAULT '{}',
                UNIQUE(tenant_id, domain_id, master_id, filename)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS role_scoped_cache (
                cache_key TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                domain_id TEXT NOT NULL,
                master_id TEXT NOT NULL,
                user_role TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()
        conn.close()

    def upsert_entity_and_doc(self, tenant_id: str, domain_id: str, master_id: str, canonical_name: str,
                              exact_key: str, filename: str, doc_type: str, token_estimate: int, metadata_json: str = "{}"):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("INSERT OR IGNORE INTO master_entities VALUES (?, ?, ?, ?, ?)", (tenant_id, domain_id, master_id, canonical_name, exact_key))
        cur.execute(
            "INSERT OR REPLACE INTO documents (tenant_id, domain_id, master_id, filename, doc_type, token_estimate, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (tenant_id, domain_id, master_id, filename, doc_type, token_estimate, metadata_json)
        )
        cur.execute("DELETE FROM role_scoped_cache WHERE tenant_id = ? AND domain_id = ? AND master_id = ?", (tenant_id, domain_id, master_id))
        conn.commit()
        conn.close()

    def get_entity_manifest(self, tenant_id: str, domain_id: str, master_id: str, allowed_doc_types: list[str]) -> dict:
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT canonical_name FROM master_entities WHERE tenant_id = ? AND domain_id = ? AND master_id = ?", (tenant_id, domain_id, master_id))
        ent = cur.fetchone()
        cur.execute("SELECT doc_type, token_estimate FROM documents WHERE tenant_id = ? AND domain_id = ? AND master_id = ?", (tenant_id, domain_id, master_id))
        rows = cur.fetchall()
        conn.close()

        counts_by_type: dict[str, int] = {}
        total_tokens = 0
        for dtype, tokens in rows:
            if dtype in allowed_doc_types:
                counts_by_type[dtype] = counts_by_type.get(dtype, 0) + 1
                total_tokens += tokens

        return {
            "tenant_id": tenant_id,
            "domain_id": domain_id,
            "master_id": master_id,
            "canonical_name": ent[0] if ent else "UNKNOWN",
            "doc_counts_by_type": counts_by_type,
            "total_authorized_tokens": total_tokens
        }

    def _make_cache_key(self, tenant_id: str, domain_id: str, master_id: str, user_role: str, query: str) -> str:
        raw = f"{tenant_id}|{domain_id}|{master_id}|{user_role}|{query.strip().lower()}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get_cached_answer(self, tenant_id: str, domain_id: str, master_id: str, user_role: str, query: str) -> str | None:
        key = self._make_cache_key(tenant_id, domain_id, master_id, user_role, query)
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT answer FROM role_scoped_cache WHERE cache_key = ?", (key,))
        row = cur.fetchone()
        conn.close()
        return row[0] if row else None

    def set_cached_answer(self, tenant_id: str, domain_id: str, master_id: str, user_role: str, query: str, answer: str):
        key = self._make_cache_key(tenant_id, domain_id, master_id, user_role, query)
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO role_scoped_cache VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (key, tenant_id, domain_id, master_id, user_role, query, answer, datetime.now().isoformat())
        )
        conn.commit()
        conn.close()
