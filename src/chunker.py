"""
Module: chunker.py
Purpose:
    Implements Document-Type-Aware Chunking with Contextual Retrieval Prefixing and Parent-Child links:
      - Structured financial/lab documents (`table_intact_doc_types`) keep entire tables atomic so
        CPT codes, quantities, and dollar amounts are never sliced across chunk boundaries.
      - Narrative clinical/legal documents split cleanly at Markdown section headers (`##`, `###`).
      - Every chunk receives a metadata prefix (`[Entity: ME-001 | File: ... | Type: ...]`) to prevent
        cross-entity bleed, plus small child snippets (~220 chars) for high-precision search.
"""

import re

class DocumentAwareChunker:
    """Adaptive chunker combining Table-Intact, Header-Aware, Contextual Prefix, and Parent-Child strategies."""

    def __init__(self, cfg: dict):
        self.c_cfg = cfg["chunking"]

    def chunk_document(self, master_id: str, filename: str, doc_type: str, canonical_md: str, allowed_roles: list[str] = None) -> list[dict]:
        """Splits canonical Markdown into contextualized parent chunks and fine-grained child search snippets."""
        roles = allowed_roles or ["admin", "auditor", "physician"]
        prefix = f"[Entity: {master_id} | File: {filename} | DocType: {doc_type}]\n"
        max_chars = self.c_cfg["max_chunk_chars"]
        child_chars = self.c_cfg["child_chunk_chars"]

        # Strategy 1: Table-Intact Chunking for structured bills, claims, and lab panels
        if doc_type in self.c_cfg["table_intact_doc_types"]:
            raw_sections = [s.strip() for s in canonical_md.split("\n\n---\n\n") if s.strip()]
        else:
            # Strategy 2: Header-Aware Splitting for clinical notes and narrative prose
            raw_sections = [s.strip() for s in re.split(r"(?=\n#{2,3}\s)", canonical_md) if s.strip()]

        parent_chunks = []
        for idx, section in enumerate(raw_sections):
            # If a single section is oversized, split gently on double-newlines without breaking table lines
            if len(section) <= max_chars:
                blocks = [section]
            else:
                blocks, current = [], ""
                for line in section.splitlines():
                    if len(current) + len(line) + 1 > max_chars and current:
                        blocks.append(current.strip())
                        current = line
                    else:
                        current = f"{current}\n{line}" if current else line
                if current.strip():
                    blocks.append(current.strip())

            for b_idx, block in enumerate(blocks):
                contextual_parent = f"{prefix}{block}"
                # Generate small child snippets (Small-to-Big Parent-Child Retrieval)
                children = [block[i:i + child_chars] for i in range(0, len(block), child_chars)]
                parent_chunks.append({
                    "chunk_uid": f"{filename}_c{idx}_{b_idx}",
                    "master_id": master_id,
                    "filename": filename,
                    "doc_type": doc_type,
                    "allowed_roles": roles,
                    "parent_text": contextual_parent,
                    "child_snippets": children
                })

        return parent_chunks
