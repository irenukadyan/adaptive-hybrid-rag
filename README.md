# adaptive-hybrid-rag

A modular, multi-tenant **Retrieval & Conversational Memory Engine** for enterprise AI. It takes clean Markdown documents (either from [`multimodal-doc-ingest`](https://github.com) or your own local `.md` files) and answers complex, multi-turn user questions accurately without leaking data across users or running into LLM token limits.

---

## 1. What Problem Does This Solve? (Plain-English Overview)

Standard RAG tutorials fail in real enterprise environments for four common reasons:
1. **Broken Tables & Lost Context:** Cutting documents into fixed 500-word chunks slices medical/financial tables in half, separating CPT/product codes from their dollar prices.
2. **Wasted Compute on Small Files vs. Context Overflow on Huge Files:** Some patients or vendors only have 3 short documents (~4,000 tokens), while others have 50-page histories (~40,000+ tokens). Treating both the exact same way wastes money or crashes context limits.
3. **Broken Follow-Up Questions:** When a user asks *"Was that test billed on her statement?"*, standard vector search fails because it searches for the words *"that test"* and *"her"* instead of the actual patient and lab test name.
4. **Data Leaks Across Roles & Tenants:** A receptionist or junior clerk shouldn't see restricted physician notes or hit a cached answer generated for an executive.

**`adaptive-hybrid-rag` solves all four automatically.**

---

## 2. How It Works End-to-End

```text
[Input Source: Repo 1 Catalog DB (Priority) OR Standalone samples/*.md (Fallback)]
       │
       ▼
[1. Multi-Tenant Catalog & Role-Scoped Cache] (src/sync_loader.py + src/catalog_store.py)
   ├── Keeps different companies (tenant_id) and departments (domain_id) completely separate.
   ├── Tracks how many documents exist per type (lab_report, itemized_bill, etc.) and total tokens.
   └── Remembers previous answers per user role so repeat questions return in <5 ms at \$0 cost.
       │
       ▼
[2. Smart Document Chunker] (src/chunker.py)
   ├── Table-Intact: Keeps financial & lab tables whole so codes and prices never separate.
   ├── Header-Aware: Splits clinical notes and contracts cleanly at section headings (##).
   ├── Contextual Prefixing: Stamps [Entity: ME-001 | File: ... | DocType: ...] onto every chunk.
   └── Small-to-Big (Parent-Child): Searches tiny 220-char snippets for accuracy, then feeds the
       full surrounding paragraph (1,200 chars) to the LLM so it never misses context.
       │
       ▼
[3. 4-Layer Conversational Memory & Safety Guardrails] (src/memory_manager.py + src/guardrails.py)
   ├── Safety Sandbox: Blocks jailbreaks/API keys and wraps document text in <untrusted_document>
       XML tags so malicious instructions hidden inside a PDF cannot hijack the AI.
   ├── Pinned Entity Memory: Locks the active patient/vendor ID at the top of the prompt.
   ├── Query Rewriting: Uses a fast LLM to rewrite pronouns ("that test", "her") into explicit names.
   └── Rolling Summary: Compresses older chat turns into bullet points while saving raw logs to SQL.
       │
       ▼
[4. Smart Token-Budget Router & Hybrid Search] (src/rag_engine.py + src/hybrid_retriever.py + src/graph_rag.py)
   ├── Under 20,000 Tokens (Turn 1): Sends all documents directly to the LLM (zero chunking loss).
   ├── 20,000+ Tokens OR Follow-Ups: Searches only chunks the user's role is allowed to view,
       combining keyword matching (exact CPT/PO codes) + meaning similarity via Reciprocal Rank
       Fusion (RRF), plus optional Knowledge Graph relationships (GraphRAG).
```

---

## 3. Repository Structure (What Each File Does)

* `configs/rag_config.json` — **Central Control Panel:** Set your LLM API URL, model names, 20,000-token threshold, GraphRAG toggle, and input data paths in one place.
* `src/rag_engine.py` — **Main Coordinator:** Connects caching, safety guardrails, token routing, retrieval, and memory into a simple `.ask()` method.
* `src/sync_loader.py` — **Data Importer:** Loads documents from Repo 1's SQLite catalog (`ingest_catalog.db`) or falls back to standalone `samples/` Markdown files.
* `src/catalog_store.py` — **Multi-Tenant Directory & Cache:** Stores entity manifests, document counts by type, and role-isolated cached answers.
* `src/chunker.py` — **Document-Aware Splitter:** Preserves tables, splits prose by headers, adds entity prefixes, and builds parent-child links.
* `src/hybrid_retriever.py` — **Search & Ranking Engine:** Combines exact code/keyword matching with semantic similarity (`Reciprocal Rank Fusion`) after checking user role permissions.
* `src/graph_rag.py` — **Relationship Extractor:** Extracts `(Entity) --[RELATION]--> (Entity)` links during indexing so the AI can connect facts across separate documents.
* `src/memory_manager.py` — **Conversation Tracker:** Rewrites follow-up pronouns, pins active entity IDs, summarizes long chats, and saves session summaries on exit.
* `src/guardrails.py` — **Security Shield:** Blocks prompt injections, masks sensitive PII (SSNs/phones), and isolates document text inside XML tags.
* `src/llm_client.py` — **Resilient API Client:** Reuses HTTP connections and automatically retries rate-limited (`429`) requests with randomized backoff.
* `infra/` — **Production Database Setup:** Ready-to-run `docker-compose.yml` and `schema.sql` for PostgreSQL + `pgvector` + Rust ParadeDB BM25 search with Row-Level Security.

---

## 4. How to Feed Your Own Data (Upstream Contract)

Configure your data source in `configs/rag_config.json` under `"ingest_source"`:
1. **Connected Mode (Recommended):** Run [`multimodal-doc-ingest`](https://github.com) first to convert raw PDFs/scans into `output/ingest_catalog.db` + `output/markdown/*.md`. Whenever `"external_catalog_db"` exists, Repo 2 uses your real data automatically.
2. **Standalone Mode (Out-of-the-Box Demo):** If no external database is found, Repo 2 automatically loads bundled sample files from `samples/` named `<master_id>__<doc_type>__<filename>.md` (e.g., `ME-001__lab_report__P001_LAB.md`).

---

## 5. Quickstart & Testing

```bash
# 1. Copy environment template and add your API key (or point configs/rag_config.json to local vLLM/Ollama)
cp .env.example .env

# 2. Run automated unit tests (verifies RBAC isolation, smart chunking, caching & RRF search)
python -m tests.test_rag

# 3. Run the 3-turn conversational RAG demo
python quickstart.py
```

---

## 6. Upgrading from Local Demo to Enterprise Production

| Layer | Local Mode (Zero External Setup) | Enterprise Production Upgrade | How to Switch |
| :--- | :--- | :--- | :--- |
| **LLM Provider** | Groq OpenAI-compatible API | Private VPC (**vLLM** / **Ollama**) or **Azure OpenAI** | Edit `llm_provider.base_url` and model names in `configs/rag_config.json`. |
| **Database & Search** | Local SQLite + JSON index | **PostgreSQL 17 + `pgvector` + ParadeDB (`pg_search` Rust BM25)** | Run `docker compose -f infra/docker-compose.yml up -d` and set `DATABASE_URL` in `.env`. |
| **Embeddings** | Built-in TF-cosine similarity | Neural embeddings (`text-embedding-3-small` or `bge-large-en-v1.5`) | Replace `_cosine_dense_score` in `src/hybrid_retriever.py` with your embedding API call. |

## 7. Enterprise Production Hardening Checklist
* **Unified Postgres + ParadeDB Vector/BM25 Backend:** Run `docker compose -f infra/docker-compose.yml up -d` and point `DATABASE_URL` to **PostgreSQL 17 + `pgvector` (HNSW) + ParadeDB Rust BM25** (`infra/schema.sql`) with database-enforced Row-Level Security (RLS).
* **Dense Neural Embeddings & Cross-Encoder:** Replace zero-DLL TF-cosine similarity in `src/hybrid_retriever.py` with dense embeddings (`text-embedding-3-small` or self-hosted `bge-large-en-v1.5`) and a neural cross-encoder reranker (`bge-reranker-v2-m3`).
* **Shared Distributed Cache:** Move `role_scoped_cache` from local SQLite to **Redis** with automatic TTL and event-driven invalidation across horizontally scaled API pods.
