-- HIC mining pipeline schema.
-- Applied idempotently by db.engine.init_schema(). No ORM, no Alembic —
-- matches this repo's raw-SQL-via-SQLAlchemy-Core convention.
--
-- The chunk-embeddings table used for agentic RAG (e.g. "hic_document_chunks")
-- is created automatically by agno.knowledge.knowledge.Knowledge / PgVector
-- and is NOT defined here.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    document_id     BIGSERIAL PRIMARY KEY,
    source_id       TEXT NOT NULL UNIQUE,
    source_type     TEXT NOT NULL CHECK (source_type IN ('doi', 'pmid', 'pmcid', 'patent', 'unknown')),
    doi             TEXT,
    pmid            TEXT,
    pmcid           TEXT,
    patent_no       TEXT,
    oa_status       TEXT,
    fetched_path    TEXT,
    source_url      TEXT,
    retrieved_at    TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_documents_source_type ON documents (source_type);

-- Idempotent for pre-existing databases created before source_url existed.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS source_url TEXT;

CREATE TABLE IF NOT EXISTS nanobodies (
    nanobody_id     BIGSERIAL PRIMARY KEY,
    plabdab_id      TEXT NOT NULL UNIQUE,
    name            TEXT NOT NULL,
    sequence        TEXT NOT NULL,
    chain_type      TEXT,
    document_id     BIGINT REFERENCES documents(document_id) ON DELETE SET NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_nanobodies_document_id ON nanobodies (document_id);

CREATE TABLE IF NOT EXISTS hic_measurements (
    measurement_id        BIGSERIAL PRIMARY KEY,
    nanobody_id           BIGINT NOT NULL REFERENCES nanobodies(nanobody_id) ON DELETE CASCADE,
    document_id           BIGINT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    nanobody_name         TEXT,
    nanobody_sequence     TEXT,
    retention_time        DOUBLE PRECISION,
    retention_time_unit   TEXT,
    retention_volume      DOUBLE PRECISION,
    retention_volume_unit TEXT,
    hic_score             DOUBLE PRECISION,
    hic_score_unit        TEXT,
    column_type           TEXT,
    salt_type             TEXT,
    salt_concentration     DOUBLE PRECISION,
    salt_concentration_unit TEXT,
    ph                     DOUBLE PRECISION,
    gradient                TEXT,
    source_snippet           TEXT NOT NULL,
    location                  TEXT,
    confidence                 DOUBLE PRECISION NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    raw_extraction               JSONB,
    model_id                      TEXT,
    prompt_version                  TEXT,
    extracted_at                      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (nanobody_id, document_id, retention_time, retention_volume, hic_score, column_type)
);
CREATE INDEX IF NOT EXISTS ix_hic_measurements_nanobody_id ON hic_measurements (nanobody_id);
CREATE INDEX IF NOT EXISTS ix_hic_measurements_document_id ON hic_measurements (document_id);

CREATE TABLE IF NOT EXISTS processing_state (
    plabdab_id      TEXT PRIMARY KEY,
    status          TEXT NOT NULL CHECK (status IN
                       ('pending', 'resolved', 'fetched', 'no_fulltext',
                        'classified', 'irrelevant', 'extracted', 'failed')),
    document_id     BIGINT REFERENCES documents(document_id) ON DELETE SET NULL,
    error           TEXT,
    attempts        INT NOT NULL DEFAULT 0,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_processing_state_status ON processing_state (status);

-- Batch-run bookkeeping for the chat-triggered "trigger_hic_mining_run" tool.
-- Separate from processing_state (per-entry status) — this tracks one
-- triggered `cscopilot-hic-mine` invocation as a whole.
CREATE TABLE IF NOT EXISTS hic_mining_jobs (
    job_id       TEXT PRIMARY KEY,
    pid          INT,
    status       TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed')),
    args         JSONB,
    log_path     TEXT,
    started_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at  TIMESTAMPTZ,
    error        TEXT
);
CREATE INDEX IF NOT EXISTS ix_hic_mining_jobs_status ON hic_mining_jobs (status);
