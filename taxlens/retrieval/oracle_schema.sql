-- The Oracle backend's schema (docs/09-extensions.md § 9.1): one table for every workspace.
--
-- Applied by taxlens.retrieval.oracle_store.ensure_schema (scripts/init_oracle.py, and the store
-- itself on first use), which fills in {table} and {dim}, skips the objects that already exist
-- and runs the rest in order. One statement per block, each ending with ";" on its own line end.
--
-- Needs Oracle Database 23ai / 26ai (VECTOR and BOOLEAN types) with Oracle Text installed: the
-- regular gvenzl/oracle-free image has it, the -slim one doesn't.

-- id = uuid5("<workspace_id>/<chunk_id>"), as Qdrant's point id: chunk ids are unique only within
-- a workspace, so the workspace is part of the key and one tenant can't overwrite another's chunk.
CREATE TABLE {table} (
  id               VARCHAR2(36)   NOT NULL,
  chunk_id         VARCHAR2(200)  NOT NULL,
  workspace_id     VARCHAR2(100)  NOT NULL,
  document_id      VARCHAR2(150)  NOT NULL,
  content          CLOB           NOT NULL,
  embedding        VECTOR({dim}, FLOAT32) NOT NULL,
  doc_type         VARCHAR2(40)   NOT NULL,
  act              VARCHAR2(300),
  section          VARCHAR2(40),
  heading          VARCHAR2(1000),
  title            VARCHAR2(1000),
  circular_no      VARCHAR2(100),
  notification_no  VARCHAR2(100),
  issued_on        DATE,
  page             NUMBER(6),
  source_url       VARCHAR2(2000),
  suspicious       BOOLEAN        DEFAULT FALSE NOT NULL,
  CONSTRAINT {table}_pk PRIMARY KEY (id)
);

-- Every read filters on the workspace, and deletes and reviews on the document too.
CREATE INDEX {table}_ws ON {table} (workspace_id, document_id);

-- The semantic leg: an IVF index (neighbor partitions). HNSW would be faster but lives in the
-- vector pool, which needs VECTOR_MEMORY_SIZE set by a DBA; IVF works with the defaults.
CREATE VECTOR INDEX {table}_vec ON {table} (embedding)
  ORGANIZATION NEIGHBOR PARTITIONS
  DISTANCE COSINE
  WITH TARGET ACCURACY 95;

-- The keyword leg: Oracle Text, synced in the committing transaction, so a chunk can be found by
-- CONTAINS as soon as the upsert returns.
CREATE INDEX {table}_txt ON {table} (content)
  INDEXTYPE IS CTXSYS.CONTEXT
  PARAMETERS ('SYNC (ON COMMIT)');
