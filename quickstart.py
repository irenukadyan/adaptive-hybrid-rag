"""
Script: quickstart.py
Purpose:
    Demonstrates end-to-end integration from Repo 1 (`multimodal-doc-ingest`) into Repo 2
    (`adaptive-hybrid-rag`), testing Direct Context on Turn 1 followed by Query Rewriting +
    Per-Turn Context Pruning on Turn 2 and Turn 3.
"""

from pathlib import Path
from src import AdaptiveHybridRAGEngine

def main():
    engine = AdaptiveHybridRAGEngine(config_path="configs/rag_config.json", output_dir="output")

    # 1. Sync Markdown & MPI records directly from Repo 1's SQLite catalog
    repo1_db = Path("../multimodal-doc-ingest/output/ingest_catalog.db")
    if repo1_db.exists():
        engine.sync_from_ingest_catalog(repo1_db, default_roles=["admin", "auditor", "physician"])
    else:
        print("Repo 1 DB not found—run quickstart.py in multimodal-doc-ingest first!")
        return

    # 2. Run a 3-turn stateful conversation on ME-001 (Madeline Miranda)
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
