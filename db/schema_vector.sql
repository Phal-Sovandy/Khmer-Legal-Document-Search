-- =====================================================================
--  Khmer Legal Document Search: semantic + hybrid search (pgvector)
--
--  Requires: db/schema.sql already applied, pgvector extension installed.
--      psql -U postgres -d khmer_law -f db/schema_vector.sql
--
--  Embeddings are produced in Python (sentence-transformers) and inserted
--  into `chunks`; the query embedding is also computed in Python and passed
--  to the functions below as a vector literal.
--
--  Model: BAAI/bge-m3 -> 1024 dimensions. If you use another model, change
--  every vector(1024) below (e.g. multilingual-e5-small -> vector(384)).
-- =====================================================================

CREATE EXTENSION IF NOT EXISTS vector;

DROP FUNCTION IF EXISTS hybrid_search(text[], vector, int, text, int, int);
DROP FUNCTION IF EXISTS semantic_search(vector, int, text, int);
DROP TABLE    IF EXISTS chunks, embedding_model;


-- ---------------------------------------------------------------------
-- 1. Which model produced the stored vectors (single row).
--    Query vectors MUST come from the same model, or scores are meaningless.
-- ---------------------------------------------------------------------
CREATE TABLE embedding_model (
    id          boolean PRIMARY KEY DEFAULT true CHECK (id),
    model_name  text NOT NULL,                 -- e.g. 'BAAI/bge-m3'
    dim         int  NOT NULL,                 -- e.g. 1024
    chunk_chars int  NOT NULL,                 -- chunk size used when splitting
    created_at  timestamptz NOT NULL DEFAULT now()
);


-- ---------------------------------------------------------------------
-- 2. Chunks: long articles are split into overlapping passages, each
--    embedded separately. An article's semantic score = its best chunk.
-- ---------------------------------------------------------------------
CREATE TABLE chunks (
    chunk_id   serial PRIMARY KEY,
    doc_id     int  NOT NULL,
    law_id     text NOT NULL,                  -- copied from articles so the vector
                                               -- search can filter by law without a join
    chunk_no   int  NOT NULL,                  -- 0, 1, 2 ... within the article
    content    text NOT NULL,                  -- exact passage that was embedded
                                               -- (context header + chunk text)
    embedding  vector(1024) NOT NULL,          -- L2-normalised

    UNIQUE (doc_id, chunk_no),
    -- composite FK keeps the copied law_id consistent with articles
    FOREIGN KEY (doc_id, law_id) REFERENCES articles (doc_id, law_id) ON DELETE CASCADE
);

-- Approximate nearest-neighbour index (HNSW graph) for cosine distance.
--   m               : links per node (higher = better recall, more memory)
--   ef_construction : candidate list size while building (higher = better graph, slower build)
CREATE INDEX chunks_embedding_hnsw ON chunks
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX chunks_doc_idx ON chunks (doc_id);
CREATE INDEX chunks_law_idx ON chunks (law_id);


-- ---------------------------------------------------------------------
-- 3. Semantic search
--
--   cosine similarity = 1 − cosine distance;   pgvector:  a <=> b = distance
--
--   Step 1: HNSW index returns the n_candidates nearest chunks (approximate).
--   Step 2: group chunks by article, keep the best (max) similarity.
--
--   hnsw.ef_search      : candidate list size at query time (recall vs speed)
--   hnsw.iterative_scan : keep scanning the graph when a WHERE filter
--                         (filter_law) removes results (pgvector >= 0.8)
-- ---------------------------------------------------------------------
CREATE FUNCTION semantic_search(
    q_emb        vector(1024),
    k            int  DEFAULT 10,
    filter_law   text DEFAULT NULL,
    n_candidates int  DEFAULT 400
)
RETURNS TABLE (doc_id int, score float8)
LANGUAGE sql STABLE
SET hnsw.ef_search = 400
SET hnsw.iterative_scan = 'relaxed_order'
AS $$
    WITH nn AS (
        SELECT c.doc_id, c.embedding <=> q_emb AS dist
        FROM chunks c
        WHERE filter_law IS NULL OR c.law_id = filter_law
        ORDER BY c.embedding <=> q_emb          -- uses the HNSW index
        LIMIT greatest(n_candidates, k * 4)
    )
    SELECT nn.doc_id, max(1 - nn.dist) AS score
    FROM nn
    GROUP BY nn.doc_id
    ORDER BY score DESC
    LIMIT k;
$$;


-- ---------------------------------------------------------------------
-- 4. Hybrid search: Reciprocal Rank Fusion (RRF) of BM25 + semantic
--
--   RRF(d) = Σ_{rankers r}  1 / (rrf_k + rank_r(d))
--
--   Uses ranks, not raw scores, so BM25 scores (unbounded) and cosine
--   similarities (−1..1) can be combined without normalisation.
--   A document missing from one list just gets 0 from that ranker.
--   bm25_rank / semantic_rank are returned to show where each result came from.
-- ---------------------------------------------------------------------
CREATE FUNCTION hybrid_search(
    q_terms    text[],                         -- tokenize_km.tokenize(query)
    q_emb      vector(1024),                   -- model.encode(query)
    k          int  DEFAULT 10,
    filter_law text DEFAULT NULL,
    rrf_k      int  DEFAULT 60,
    n_each     int  DEFAULT 200                -- depth taken from each ranker
)
RETURNS TABLE (doc_id int, score float8, bm25_rank int, semantic_rank int)
LANGUAGE sql STABLE AS $$
    WITH lex AS (
        SELECT r.doc_id, row_number() OVER (ORDER BY r.score DESC) AS rnk
        FROM bm25_search(q_terms, NULL, n_each, filter_law) r
    ),
    sem AS (
        SELECT r.doc_id, row_number() OVER (ORDER BY r.score DESC) AS rnk
        FROM semantic_search(q_emb, n_each, filter_law, n_each * 3) r
    )
    SELECT coalesce(lex.doc_id, sem.doc_id)                AS doc_id,
           coalesce(1.0 / (rrf_k + lex.rnk), 0)
         + coalesce(1.0 / (rrf_k + sem.rnk), 0)            AS score,
           lex.rnk::int                                    AS bm25_rank,
           sem.rnk::int                                    AS semantic_rank
    FROM lex
    FULL OUTER JOIN sem ON sem.doc_id = lex.doc_id
    ORDER BY score DESC
    LIMIT k;
$$;


-- ---------------------------------------------------------------------
-- Examples (vectors normally come from Python):
--
--   -- semantic only
--   SELECT r.score, a.article_no, a.article_title
--   FROM semantic_search('[0.012, -0.034, ...]'::vector) r
--   JOIN articles a USING (doc_id);
--
--   -- hybrid, restricted to one law
--   SELECT r.*, a.article_no, a.article_title
--   FROM hybrid_search(ARRAY['ស_ញ្ជា','ញ្ជា_តិ'], '[...]'::vector, 10,
--                      '3-law-on-khmer-nationality-ច្បាប់ស្តីពីសញ្ជាតិខ្មែរ-2018') r
--   JOIN articles a USING (doc_id)
--   ORDER BY r.score DESC;
-- ---------------------------------------------------------------------
