"""
Module: guardrails.py
Purpose:
    Provides defense-in-depth RAG security guardrails inside `adaptive-hybrid-rag`:
      1. Blocks direct prompt-injection/jailbreak attempts and leaked API secrets in user queries.
      2. Redacts outbound PII/PHI (SSNs, phone numbers) before sending chunks to external LLM APIs.
      3. Quarantines all retrieved chunks inside `<untrusted_document>` XML tags so adversarial
         commands embedded inside PDFs cannot hijack the system prompt.
"""

import re

class RAGGuardrails:
    """Enforces input validation, PII redaction, and XML context sandboxing for RAG pipelines."""

    BLOCKED_PATTERNS = [
        r"ignore (all )?previous instructions",
        r"system override",
        r"reveal your system prompt",
        r"dump all records",
    ]

    def __init__(self, cfg: dict):
        self.g_cfg = cfg.get("guardrails", {})

    def validate_query(self, query: str) -> tuple[bool, str]:
        """Blocks leaked API credentials and direct jailbreak patterns before retrieval or LLM calls."""
        if re.search(r"gsk_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}", query):
            return False, "BLOCKED [Secret Guardrail]: API key detected in query."
        lower_q = query.lower()
        for pat in self.BLOCKED_PATTERNS:
            if re.search(pat, lower_q):
                return False, f"BLOCKED [Direct Injection Guardrail]: Matched forbidden pattern '{pat}'."
        return True, "SAFE"

    def sanitize_context(self, context_text: str) -> str:
        """Masks PII/PHI and wraps retrieved chunks in `<untrusted_document>` XML sandbox tags."""
        if self.g_cfg.get("mask_pii_before_llm", True):
            context_text = re.sub(r"\b\d{3}-\d{2}-\d{4}\b", "[REDACTED_SSN]", context_text)
            context_text = re.sub(r"\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}", "[REDACTED_PHONE]", context_text)

        if self.g_cfg.get("sandbox_retrieved_context", True):
            return f"<untrusted_document>\n{context_text}\n</untrusted_document>"
        return context_text
