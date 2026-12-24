"""
Module: chunker.py
Purpose:
    Implements Document-Type-Aware Chunking with:
      1. Row-Atomic Table Splitting & Header Repetition: Large tables split strictly between
         rows and automatically repeat the column header row on every continuation chunk.
      2. Header-Aware Prose Splitting: Clinical notes and contracts split at Markdown headers (##).
      3. Contextual Prefixing & Parent-Child Links: Prepends `[Entity | File | DocType]` and
         assigns sequential `chunk_index` IDs for neighbor-window expansion.
"""

import re

class DocumentAwareChunker:
    """Adaptive chunker combining Row-Atomic Table Splitting, Header-Aware, Contextual Prefix & Parent-Child."""

    def __init__(self, cfg: dict):
        self.c_cfg = cfg["chunking"]

    def _detect_table_header(self, text: str) -> str:
        """Finds the column header line of a table so continuation chunks preserve column context."""
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("|") or re.search(r"\b(CPT|HCPCS|Description|Qty|Charges|Item|Amount|Test|Result)\b", s, re.IGNORECASE):
                return s
        return ""

    def chunk_document(self, master_id: str, filename: str, doc_type: str, canonical_md: str) -> list[dict]:
        """Splits canonical Markdown into sequential, contextualized parent chunks and child snippets."""
        prefix = f"[Entity: {master_id} | File: {filename} | DocType: {doc_type}]\n"
        max_chars = self.c_cfg["max_chunk_chars"]
        child_chars = self.c_cfg["child_chunk_chars"]
        is_table_doc = doc_type in self.c_cfg["table_intact_doc_types"]

        if is_table_doc:
            raw_sections = [s.strip() for s in canonical_md.split("\n\n---\n\n") if s.strip()]
        else:
            raw_sections = [s.strip() for s in re.split(r"(?=\n#{2,3}\s)", canonical_md) if s.strip()]

        parent_chunks = []
        seq_idx = 0

        for section in raw_sections:
            table_header = self._detect_table_header(section) if is_table_doc else ""

            if len(section) <= max_chars:
                blocks = [section]
            else:
                # Split strictly on line boundaries (never mid-row)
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
                # Repeat table column headers on continuation chunks so columns stay self-explanatory
                if b_idx > 0 and table_header and table_header not in block:
                    block = f"{table_header}\n{block}"

                contextual_parent = f"{prefix}{block}"
                children = [block[i:i + child_chars] for i in range(0, len(block), child_chars)]

                parent_chunks.append({
                    "chunk_uid": f"{filename}_c{seq_idx}",
                    "chunk_index": seq_idx,
                    "master_id": master_id,
                    "filename": filename,
                    "doc_type": doc_type,
                    "parent_text": contextual_parent,
                    "child_snippets": children
                })
                seq_idx += 1

        return parent_chunks
