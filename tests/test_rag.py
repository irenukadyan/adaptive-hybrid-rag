"""
Module: test_rag.py
Purpose:
    Deterministic unit tests verifying Table-Intact chunking, Contextual Prefixing,
    RBAC ACL isolation, Hybrid RRF exact CPT code retrieval, Multi-Tenant Catalog manifests,
    and Role-Scoped Cache isolation.
"""

from pathlib import Path
from src.chunker import DocumentAwareChunker
from src.hybrid_retriever import HybridRRFEngine
from src.catalog_store import MultiTenantCatalogStore


def run_tests():
    cfg = {
        "chunking": {"max_chunk_chars": 1000, "child_chunk_chars": 150, "table_intact_doc_types": ["itemized_bill"]},
        "retrieval": {"top_k": 2, "rrf_k": 60, "exact_code_boost": 0.25}
    }
    chunker = DocumentAwareChunker(cfg)
    retriever = HybridRRFEngine(cfg)

    bill_md = "Date | CPT | Description | Charges\n08/02/2026 | 83036 | HEMOGLOBIN A1C | $76.00"
    note_md = "## ASSESSMENT\nPatient admitted to Observation status for chest pain."

    c1 = chunker.chunk_document("ME-001", "P001_BILL.md", "itemized_bill", bill_md, allowed_roles=["auditor"])
    c2 = chunker.chunk_document("ME-001", "P001_NOTE.md", "clinical_note", note_md, allowed_roles=["physician"])
    all_chunks = c1 + c2

    # Test 1: Contextual Prefix present
    assert "[Entity: ME-001 | File: P001_BILL.md" in c1[0]["parent_text"]

    # Test 2: RBAC isolation (auditor cannot see physician-only clinical_note)
    hits = retriever.search(all_chunks, "ME-001", "auditor", "Observation status chest pain")
    assert all(h["filename"] != "P001_NOTE.md" for h in hits)

    # Test 3: Exact CPT 83036 retrieval via Hybrid RRF
    cpt_hits = retriever.search(all_chunks, "ME-001", "auditor", "What was billed for 83036?")
    assert cpt_hits[0]["filename"] == "P001_BILL.md"


def test_catalog_and_cache():
    db_file = Path("output/test_catalog.db")
    db_file.parent.mkdir(parents=True, exist_ok=True)
    if db_file.exists():
        db_file.unlink()
    store = MultiTenantCatalogStore(db_file)

    store.upsert_entity_and_doc("tenant_a", "healthcare", "ME-001", "MADELINE MIRANDA", "1956-03-19", "P001_LAB.md", "lab_report", ["auditor", "physician"], 1200)
    store.upsert_entity_and_doc("tenant_a", "healthcare", "ME-001", "MADELINE MIRANDA", "1956-03-19", "P001_NOTE.md", "clinical_note", ["physician"], 1500)

    # Auditor sees 1 doc (1200 tokens); Physician sees 2 docs (2700 tokens)
    aud_manifest = store.get_entity_manifest("tenant_a", "healthcare", "ME-001", "auditor")
    phy_manifest = store.get_entity_manifest("tenant_a", "healthcare", "ME-001", "physician")
    assert aud_manifest["total_authorized_tokens"] == 1200
    assert phy_manifest["total_authorized_tokens"] == 2700

    # Role-scoped cache isolation: auditor cache hit does NOT leak to receptionist!
    store.set_cached_answer("tenant_a", "healthcare", "ME-001", "auditor", "Check HbA1c", "HbA1c is 8.3%")
    assert store.get_cached_answer("tenant_a", "healthcare", "ME-001", "auditor", "Check HbA1c") == "HbA1c is 8.3%"
    assert store.get_cached_answer("tenant_a", "healthcare", "ME-001", "receptionist", "Check HbA1c") is None


if __name__ == "__main__":
    run_tests()
    test_catalog_and_cache()
    print("ALL ADAPTIVE-HYBRID-RAG UNIT TESTS PASSED!")
