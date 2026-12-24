from pathlib import Path
from src.chunker import DocumentAwareChunker
from src.hybrid_retriever import HybridRRFEngine
from src.catalog_store import MultiTenantCatalogStore

from src.rag_engine import AdaptiveHybridRAGEngine

def test_pep_patient_abac_and_break_glass():
    eng = AdaptiveHybridRAGEngine(config_path="configs/rag_config.json", output_dir="output_test")
    sess = eng.create_session("S_ABAC", user_role="physician")

    # 1. Unassigned physician DR_JONES is blocked from ME-001 before any retrieval occurs
    blocked = eng.ask(sess, master_id="ME-001", question="Show HbA1c", user_id="DR_JONES")
    assert "BLOCKED_BY_PEP" in blocked["route"]

    # 2. DR_JONES invokes EMERGENCY_BREAK_GLASS with a mandatory reason -> passes PEP
    allowed = eng.ask(
        sess, master_id="ME-001", question="Show HbA1c",
        user_id="DR_JONES", purpose_of_use="EMERGENCY_BREAK_GLASS",
        break_glass_reason="ED trauma consult"
    )
    assert "BLOCKED_BY_PEP" not in allowed["route"]
    print("REPO 2 PEP (PATIENT ABAC & BREAK-GLASS) TEST PASSED!")


def run_tests():
    cfg = {
        "chunking": {"max_chunk_chars": 1000, "child_chunk_chars": 150, "table_intact_doc_types": ["itemized_bill"]},
        "retrieval": {"top_k": 2, "rrf_k": 60, "exact_code_boost": 0.25}
    }
    chunker = DocumentAwareChunker(cfg)
    retriever = HybridRRFEngine(cfg)

    bill_md = "Date | CPT | Description | Charges\n08/02/2026 | 83036 | HEMOGLOBIN A1C | $76.00"
    note_md = "## ASSESSMENT\nPatient admitted to Observation status for chest pain."

    c1 = chunker.chunk_document("ME-001", "P001_BILL.md", "itemized_bill", bill_md)
    c2 = chunker.chunk_document("ME-001", "P001_NOTE.md", "clinical_note", note_md)
    all_chunks = c1 + c2

    # Dynamic ABAC/RBAC isolation: auditor allowed_doc_types = ["itemized_bill"] -> cannot see clinical_note!
    hits = retriever.search(all_chunks, "ME-001", ["itemized_bill"], "Observation status chest pain")
    assert all(h["filename"] != "P001_NOTE.md" for h in hits)

    cpt_hits = retriever.search(all_chunks, "ME-001", ["itemized_bill"], "What was billed for 83036?")
    assert cpt_hits[0]["filename"] == "P001_BILL.md"

def test_catalog_and_cache():
    db_file = Path("output/test_catalog.db")
    db_file.parent.mkdir(parents=True, exist_ok=True)
    if db_file.exists():
        db_file.unlink()
    store = MultiTenantCatalogStore(db_file)

    store.upsert_entity_and_doc("tenant_a", "healthcare", "ME-001", "MADELINE MIRANDA", "1956-03-19", "P001_LAB.md", "lab_report", 1200)
    store.upsert_entity_and_doc("tenant_a", "healthcare", "ME-001", "MADELINE MIRANDA", "1956-03-19", "P001_NOTE.md", "clinical_note", 1500)

    aud_manifest = store.get_entity_manifest("tenant_a", "healthcare", "ME-001", ["lab_report"])
    phy_manifest = store.get_entity_manifest("tenant_a", "healthcare", "ME-001", ["lab_report", "clinical_note"])
    assert aud_manifest["total_authorized_tokens"] == 1200
    assert phy_manifest["total_authorized_tokens"] == 2700

    store.set_cached_answer("tenant_a", "healthcare", "ME-001", "auditor", "Check HbA1c", "HbA1c is 8.3%")
    assert store.get_cached_answer("tenant_a", "healthcare", "ME-001", "auditor", "Check HbA1c") == "HbA1c is 8.3%"
    assert store.get_cached_answer("tenant_a", "healthcare", "ME-001", "receptionist", "Check HbA1c") is None

if __name__ == "__main__":
    run_tests()
    test_catalog_and_cache()
    print("ALL DYNAMIC RBAC + ADAPTIVE-HYBRID-RAG UNIT TESTS PASSED!")
