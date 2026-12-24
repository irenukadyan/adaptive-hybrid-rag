"""
Module: memory_manager.py
Purpose:
    Implements the 4-Layer Conversational Memory Architecture:
      1. Short-Term Working Memory: Sliding buffer keeping the last 4 raw messages verbatim.
      2. Pinned Entity State: Structured JSON scratchpad locking `active_master_id` (~50 tokens).
      3. Query Rewriting (Coreference Resolution): Uses `openai/gpt-oss-20b` to replace pronouns
         ('that test', 'her') with explicit entity/medical terms before retrieval.
      4. Dual-Write Audit Log + Session-End Flush: Persists every raw turn immediately to SQLite
         and flushes remaining buffer turns into `session_summaries` on session close/timeout.
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from src.llm_client import ResilientLLMClient

class ConversationalMemoryManager:
    """Manages short-term turns, pinned entity state, query rewriting, and durable episodic persistence."""

    def __init__(self, session_id: str, user_role: str, db_path: Path, llm: ResilientLLMClient, fast_model: str):
        self.session_id = session_id
        self.user_role = user_role
        self.db_path = db_path
        self.llm = llm
        self.fast_model = fast_model

        self.entity_state = {"active_master_id": None, "active_entity_label": None}
        self.recent_messages: list[dict] = []
        self.rolling_summary: str = "No prior conversation summary."
        self._init_tables()

    def _init_tables(self):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("CREATE TABLE IF NOT EXISTS chat_audit_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, user_role TEXT, role TEXT, content TEXT, created_at TEXT)")
        cur.execute("CREATE TABLE IF NOT EXISTS session_summaries (session_id TEXT PRIMARY KEY, master_id TEXT, summary TEXT, updated_at TEXT)")
        conn.commit()
        conn.close()

    def pin_entity(self, master_id: str, label: str = None):
        """Pins the active master_id in state memory so it survives long multi-turn sessions."""
        self.entity_state["active_master_id"] = master_id
        if label:
            self.entity_state["active_entity_label"] = label

    def rewrite_query(self, user_query: str) -> str:
        """Resolves follow-up pronouns into a standalone search query using recent conversation history."""
        if not self.recent_messages:
            return user_query

        prompt = (
            f"Pinned Entity: {json.dumps(self.entity_state)}\n"
            f"Recent History: {json.dumps(self.recent_messages[-2:])}\n"
            f"Follow-Up Question: {user_query}\n\n"
            "Rewrite the follow-up question as a standalone search query replacing pronouns ('she', 'her', 'that test', 'it') "
            "with explicit entity and domain terms. Return ONLY the rewritten query."
        )
        return self.llm.chat([{"role": "user", "content": prompt}], model=self.fast_model, max_tokens=120)

    def record_turn(self, user_msg: str, assistant_msg: str):
        """Appends raw turns to durable audit log immediately and compresses overflow turns into rolling summary."""
        now = datetime.now().isoformat()
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("INSERT INTO chat_audit_logs (session_id, user_role, role, content, created_at) VALUES (?, ?, ?, ?, ?)", (self.session_id, self.user_role, "user", user_msg, now))
        cur.execute("INSERT INTO chat_audit_logs (session_id, user_role, role, content, created_at) VALUES (?, ?, ?, ?, ?)", (self.session_id, self.user_role, "assistant", assistant_msg, now))
        conn.commit()
        conn.close()

        self.recent_messages.append({"role": "user", "content": user_msg})
        self.recent_messages.append({"role": "assistant", "content": assistant_msg})

        # Compress oldest 2 messages once short-term buffer exceeds 4 messages
        if len(self.recent_messages) > 4:
            oldest_two = self.recent_messages[:2]
            self.recent_messages = self.recent_messages[2:]
            prompt = f"Existing Summary:\n{self.rolling_summary}\n\nNew Turns to Merge:\n{json.dumps(oldest_two)}\n\nUpdate the concise bullet summary (max 3 bullets)."
            self.rolling_summary = self.llm.chat([{"role": "user", "content": prompt}], model=self.fast_model, max_tokens=250)

    def flush_session(self):
        """Session-End Flush: merges remaining buffer turns into rolling_summary before persisting episodic memory."""
        if self.recent_messages:
            prompt = f"Existing Summary:\n{self.rolling_summary}\n\nFinal Turns:\n{json.dumps(self.recent_messages)}\n\nCreate the final complete session summary (max 4 bullets)."
            self.rolling_summary = self.llm.chat([{"role": "user", "content": prompt}], model=self.fast_model, max_tokens=300)

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO session_summaries (session_id, master_id, summary, updated_at) VALUES (?, ?, ?, ?)",
            (self.session_id, self.entity_state["active_master_id"], self.rolling_summary, datetime.now().isoformat())
        )
        conn.commit()
        conn.close()
