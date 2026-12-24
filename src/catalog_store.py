"""
Module: catalog_store.py
Purpose:
    Implements the Multi-Tenant Master Entity Index (MPI/MDM) and Role-Scoped Query Cache:
      1. Scopes every record by `(tenant_id, domain_id, master_id)` so Healthcare, Finance,
         and multiple departments stay 100% isolated inside one unified schema.
      2. Provides instant `doc_type` manifests (`get_entity_manifest`) showing how many documents
         and tokens exist per type without scanning raw text.
      3. Caches verified answers keyed by `SHA256(tenant_id + domain_id + master_id + user_role + query)`
         and automatically invalidates stale cache entries whenever new documents sync in.
"""

import json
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
        # Composite primary key (tenant_id, domain_id, master_id) isolates industries & departments
        cur.execute("""
            CREATE TABLE IF NOT EXISTS master_entities (
                tenant_id TEXT NOT NULL,
                domain_id TEXT NOT NULL,
                master_id TEXT NOT NULL,
                canonical_name TEXT NOT NULL,
                exact_key TEXT,
                extra_attrs TEXT DEFAULT '{}',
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
                allowed_roles TEXT NOT NULL,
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
                              exact_key: str, filename: str, doc_type: str, allowed_roles: list[str],
                              token_estimate: int, metadata_json: str = "{}"):
        """Registers master entity + document metadata and invalidates stale cache for that entity."""
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute(
            "INSERT OR IGNORE INTO master_entities (tenant_id, domain_id, master_id, canonical_name, exact_key) VALUES (?, ?, ?, ?, ?)",
            (tenant_id, domain_id, master_id, canonical_name, exact_key)
        )
        cur.execute(
            """INSERT OR REPLACE INTO documents
               (tenant_id, domain_id, master_id, filename, doc_type, allowed_roles, token_estimate, metadata_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (tenant_id, domain_id, master_id, filename, doc_type, json.dumps(allowed_roles), token_estimate, metadata_json)
        )
        # Cache invalidation: clear cached answers for this entity when new data arrives
        cur.execute("DELETE FROM role_scoped_cache WHERE tenant_id = ? AND domain_id = ? AND master_id = ?", (tenant_id, domain_id, master_id))
        conn.commit()
        conn.close()

    def get_entity_manifest(self, tenant_id: str, domain_id: str, master_id: str, user_role: str) -> dict:
        """Returns instant document counts by `doc_type` and total tokens visible to `user_role`."""
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT canonical_name, exact_key FROM master_entities WHERE tenant_id = ? AND domain_id = ? AND master_id = ?", (tenant_id, domain_id, master_id))
        ent = cur.fetchone()

        cur.execute("SELECT doc_type, allowed_roles, token_estimate FROM documents WHERE tenant_id = ? AND domain_id = ? AND master_id = ?", (tenant_id, domain_id, master_id))
        rows = cur.fetchall()
        conn.close()

        counts_by_type: dict[str, int] = {}
        total_tokens = 0
        for dtype, roles_json, tokens in rows:
            if user_role in json.loads(roles_json):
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
