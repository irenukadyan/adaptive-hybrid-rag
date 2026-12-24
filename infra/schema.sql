-- Unified PostgreSQL + pgvector + ParadeDB (Rust Tantivy BM25) Schema with Row-Level Security
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_search;

CREATE TABLE master_entities (
    tenant_id       TEXT NOT NULL,
    domain_id       TEXT NOT NULL,
    master_id       TEXT NOT NULL,
    canonical_name  TEXT NOT NULL,
    exact_key       TEXT,
    extra_attrs     JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (tenant_id, domain_id, master_id)
);

CREATE TABLE documents (
    doc_id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       TEXT NOT NULL,
    domain_id       TEXT NOT NULL,
    master_id       TEXT NOT NULL,
    filename        TEXT NOT NULL,
    doc_type        TEXT NOT NULL,
    allowed_roles   TEXT[] NOT NULL DEFAULT ARRAY['admin', 'auditor'],
    token_estimate  INTEGER NOT NULL DEFAULT 0,
    metadata_json   JSONB NOT NULL DEFAULT '{}'::jsonb,
    canonical_md    TEXT NOT NULL,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    FOREIGN KEY (tenant_id, domain_id, master_id)
        REFERENCES master_entities (tenant_id, domain_id, master_id)
);

CREATE TABLE document_chunks (
    chunk_id        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id          UUID NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    tenant_id       TEXT NOT NULL,
    domain_id       TEXT NOT NULL,
    master_id       TEXT NOT NULL,
    allowed_roles   TEXT[] NOT NULL,
    chunk_index     INTEGER NOT NULL,
    contextual_text TEXT NOT NULL,
    embedding       vector(1536),
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE knowledge_graph_edges (
    edge_id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       TEXT NOT NULL,
    domain_id       TEXT NOT NULL,
    master_id       TEXT NOT NULL,
    source_entity   TEXT NOT NULL,
    relation_type   TEXT NOT NULL,
    target_entity   TEXT NOT NULL,
    source_doc_id   UUID REFERENCES documents(doc_id) ON DELETE CASCADE
);

CREATE INDEX idx_chunks_hnsw ON document_chunks USING hnsw (embedding vector_cosine_ops);

CALL paradedb.create_bm25(
    index_name => 'idx_chunks_bm25',
    table_name => 'document_chunks',
    key_field => 'chunk_id',
    text_fields => paradedb.field('contextual_text')
);

ALTER TABLE master_entities ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE document_chunks ENABLE ROW LEVEL SECURITY;

CREATE POLICY tenant_isolation_entities ON master_entities USING (tenant_id = current_setting('app.current_tenant', true));
CREATE POLICY tenant_isolation_docs ON documents USING (tenant_id = current_setting('app.current_tenant', true));
CREATE POLICY tenant_isolation_chunks ON document_chunks USING (tenant_id = current_setting('app.current_tenant', true));

-- Reciprocal Rank Fusion (RRF) Hybrid Search Function (Dense Vector + Rust BM25 + RBAC)
CREATE OR REPLACE FUNCTION hybrid_search_chunks(
    p_tenant_id TEXT, p_domain_id TEXT, p_master_id TEXT, p_user_role TEXT,
    p_query_text TEXT, p_query_embedding vector(1536), p_top_k INTEGER DEFAULT 5
)
RETURNS TABLE (chunk_id UUID, contextual_text TEXT, rrf_score DOUBLE PRECISION) AS $$
BEGIN
    RETURN QUERY
    WITH vector_matches AS (
        SELECT c.chunk_id, ROW_NUMBER() OVER (ORDER BY c.embedding <=> p_query_embedding) AS rank_v
        FROM document_chunks c
        WHERE c.tenant_id = p_tenant_id AND c.domain_id = p_domain_id AND c.master_id = p_master_id AND p_user_role = ANY(c.allowed_roles)
        LIMIT 20
    ),
    bm25_matches AS (
        SELECT c.chunk_id, ROW_NUMBER() OVER (ORDER BY paradedb.score(c.chunk_id) DESC) AS rank_b
        FROM document_chunks c
        WHERE c.tenant_id = p_tenant_id AND c.domain_id = p_domain_id AND c.master_id = p_master_id AND p_user_role = ANY(c.allowed_roles)
          AND c.contextual_text @@@ p_query_text
        LIMIT 20
    )
    SELECT c.chunk_id, c.contextual_text,
           (COALESCE(1.0 / (60 + v.rank_v), 0.0) + COALESCE(1.0 / (60 + b.rank_b), 0.0)) AS rrf_score
    FROM document_chunks c
    LEFT JOIN vector_matches v ON c.chunk_id = v.chunk_id
    LEFT JOIN bm25_matches b ON c.chunk_id = b.chunk_id
    WHERE v.chunk_id IS NOT NULL OR b.chunk_id IS NOT NULL
    ORDER BY rrf_score DESC
    LIMIT p_top_k;
END;
$$ LANGUAGE plpgsql;

-- Care-Team / Patient-Level Relationship Table (ABAC)
CREATE TABLE IF NOT EXISTS provider_patient_assignments (
    tenant_id TEXT NOT NULL,
    provider_user_id TEXT NOT NULL,
    master_entity_id TEXT NOT NULL,
    department_id TEXT,
    PRIMARY KEY (tenant_id, provider_user_id, master_entity_id)
);

-- Enable PostgreSQL Row-Level Security (RLS) on document chunks
ALTER TABLE document_chunks ENABLE ROW LEVEL SECURITY;

CREATE POLICY tenant_and_care_team_isolation ON document_chunks
    USING (
        tenant_id = current_setting('app.tenant_id', true)
        AND (
            current_setting('app.bypass_abac', true) = 'true'
            OR current_setting('app.purpose_of_use', true) = 'EMERGENCY_BREAK_GLASS'
            OR master_entity_id IN (
                SELECT master_entity_id FROM provider_patient_assignments
                WHERE tenant_id = current_setting('app.tenant_id', true)
                  AND provider_user_id = current_setting('app.user_id', true)
            )
        )
    );
