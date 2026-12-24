"""
Script: quickstart.py
Purpose:
    Demonstrates end-to-end stateful RAG execution with Dynamic Role-to-Group RBAC.
    Automatically syncs from Repo 1 (`multimodal-doc-ingest`) if configured and present locally,
    or falls back seamlessly to the bundled standalone `samples/` Markdown files.
"""

from pathlib import Path
from src import AdaptiveHybridRAGEngine

def main():
    engine = AdaptiveHybridRAGEngine(config_path="configs/rag_config.json", output_dir="output")
    ingest_cfg = engine.cfg.get("ingest_source", {})

    external_db = Path(ingest_cfg.get("external_catalog_db", "../multimodal-doc-ingest/output/ingest_catalog.db"))
    samples_dir = Path(ingest_cfg.get("fallback_samples_dir", "samples"))

    if external_db.exists():
        engine.sync_from_ingest_catalog(external_db)
    elif samples_dir.exists():
        engine.sync_from_samples_dir(samples_dir)
    else:
        print("Neither external_catalog_db nor samples/ directory found!")
        return

    session = engine.create_session(session_id="DEMO_SESSION_01", user_role="auditor")

    turns = [
        "Check ME-001's HbA1c value and verify if it was billed on her itemized statement.",
        "What was the exact CPT code and dollar charge for that test?",
        "Summarize what we found across her lab report and bill."
    ]

    for idx, q in enumerate(turns, 1):
        print(f"\n--- Turn {idx} ---")
        print(f"User: {q}")
        res = engine.ask(session, master_id="ME-001", question=q)
        print(f"Route: {res['route']}")
        print(f"Agent: {res['answer']}")

    session.flush_session()
    print("\n[Session Flushed to Episodic SQLite Memory]")

if __name__ == "__main__":
    main()
