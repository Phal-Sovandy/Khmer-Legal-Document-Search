-- =====================================================================
--  Khmer Legal Document Search: PostgreSQL schema
--  BM25 ranking implemented in SQL over a hand-built inverted index.
--
--  Create the database first (once):
--      CREATE DATABASE khmer_law ENCODING 'UTF8';
--  Then run:
--      psql -U postgres -d khmer_law -f db/schema.sql
--
--  Re-runnable: drops and recreates everything below.
-- =====================================================================

DROP FUNCTION  IF EXISTS bm25_search(text[], float8[], int, text, float8, float8);
DROP PROCEDURE IF EXISTS build_bm25_index();
DROP TABLE IF EXISTS chunks, postings, terms, corpus_stats, articles, laws CASCADE;


-- ---------------------------------------------------------------------
-- 1. Documents
-- ---------------------------------------------------------------------

-- One row per law file (data/processed/laws.json)
CREATE TABLE laws (
    law_id      text PRIMARY KEY,          -- file stem, e.g. '3-law-on-taxation-ច្បាប់...-2023'
    category    smallint,                  -- numeric prefix of the file name (0-7)
    slug        text,                      -- English slug, e.g. 'law-on-taxation'
    title_km    text NOT NULL,             -- Khmer title
    year        smallint,
    n_articles  int
);

-- One row per article (data/processed/articles.jsonl) = one "document" in IR terms
CREATE TABLE articles (
    doc_id          int PRIMARY KEY,           -- dense 0..N-1, used by the index
    article_key     text NOT NULL UNIQUE,      -- 'law_id#seq', the id used by the web app
    law_id          text NOT NULL REFERENCES laws ON DELETE CASCADE,
    seq             int  NOT NULL,             -- position of the article inside the law
    article_no      text,                      -- as written, e.g. '១២' or '៣ថ្មី'
    article_no_int  int,                       -- numeric value, e.g. 12
    article_title   text,
    book            text,                      -- គន្ថី
    chapter         text,                      -- ជំពូក
    section         text,                      -- ផ្នែក
    subsection      text,                      -- អនុផ្នែក / កថាភាគ
    paragraph       text,                      -- កថាខណ្ឌ
    body            text NOT NULL,             -- article text

    -- Output of src/tokenize_km.py: tokenize(searchable_text(article)),
    -- i.e. Khmer cluster unigrams + bigrams ('ភូ', 'មិ', 'ភូ_មិ', ...).
    -- Tokenization happens in Python because Postgres cannot segment Khmer.
    tokens          text[] NOT NULL,
    doc_len         int GENERATED ALWAYS AS (cardinality(tokens)) STORED,   -- |d|

    UNIQUE (law_id, seq),
    UNIQUE (doc_id, law_id)     -- lets chunks (schema_vector.sql) copy law_id safely
);
CREATE INDEX articles_law_idx ON articles (law_id);


-- ---------------------------------------------------------------------
-- 2. Inverted index + collection statistics (filled by build_bm25_index)
-- ---------------------------------------------------------------------

-- Inverted index: term -> (document, term frequency)
CREATE TABLE postings (
    term    text NOT NULL,
    doc_id  int  NOT NULL REFERENCES articles ON DELETE CASCADE,
    tf      int  NOT NULL,                     -- f(t, d): occurrences of term in document
    PRIMARY KEY (term, doc_id)                 -- btree on (term, ...) = posting-list lookup
);

-- Vocabulary with document frequency and inverse document frequency
CREATE TABLE terms (
    term    text PRIMARY KEY,
    df      int    NOT NULL,                   -- n(t): number of documents containing t
    idf     float8 NOT NULL                    -- ln(1 + (N - n(t) + 0.5) / (n(t) + 0.5))
);

-- Single-row table of collection-level statistics
CREATE TABLE corpus_stats (
    id      boolean PRIMARY KEY DEFAULT true CHECK (id),   -- forces exactly one row
    n_docs  int    NOT NULL,                   -- N
    avgdl   float8 NOT NULL                    -- average document length
);


-- ---------------------------------------------------------------------
-- 3. Indexing: build postings, df/idf and stats from articles.tokens
--    Run after loading or changing articles:   CALL build_bm25_index();
-- ---------------------------------------------------------------------
CREATE PROCEDURE build_bm25_index()
LANGUAGE plpgsql AS $$
BEGIN
    TRUNCATE postings, terms, corpus_stats;

    -- term frequencies: explode each token array and count per (term, doc)
    INSERT INTO postings (term, doc_id, tf)
    SELECT t.term, a.doc_id, count(*)
    FROM articles a
    CROSS JOIN LATERAL unnest(a.tokens) AS t(term)
    GROUP BY t.term, a.doc_id;

    INSERT INTO corpus_stats (n_docs, avgdl)
    SELECT count(*), avg(doc_len) FROM articles;

    -- document frequency and BM25 idf (Lucene / Robertson-Sparck Jones variant, always > 0)
    INSERT INTO terms (term, df, idf)
    SELECT p.term,
           count(*),
           ln(1 + (s.n_docs - count(*) + 0.5)::float8 / (count(*) + 0.5))
    FROM postings p
    CROSS JOIN corpus_stats s
    GROUP BY p.term, s.n_docs;

    ANALYZE postings;
    ANALYZE terms;
END;
$$;


-- ---------------------------------------------------------------------
-- 4. Ranking: Okapi BM25
--
--   score(D, Q) = Σ_{t ∈ Q}  w_t · idf(t) · tf(t,D)·(k1 + 1)
--                                         ─────────────────────────────────────
--                                         tf(t,D) + k1·(1 − b + b·|D| / avgdl)
--
--   q_terms   : query tokens from tokenize_km.tokenize(query)
--   q_weights : optional per-term weights; if NULL, bigrams (contain '_')
--               get 1.0 and single clusters 0.3, same as src/search.py
--   filter_law: restrict to one law_id (NULL = all laws)
-- ---------------------------------------------------------------------
CREATE FUNCTION bm25_search(
    q_terms    text[],
    q_weights  float8[] DEFAULT NULL,
    k          int      DEFAULT 10,
    filter_law text     DEFAULT NULL,
    k1         float8   DEFAULT 1.2,
    b          float8   DEFAULT 0.75
)
RETURNS TABLE (doc_id int, score float8)
LANGUAGE sql STABLE AS $$
    WITH q AS (                                   -- unique query terms with weights
        SELECT DISTINCT ON (u.term)
               u.term,
               coalesce(u.w, CASE WHEN strpos(u.term, '_') > 0 THEN 1.0 ELSE 0.3 END) AS w
        FROM unnest(q_terms, q_weights) AS u(term, w)
        WHERE u.term IS NOT NULL
    )
    SELECT p.doc_id,
           sum( q.w * t.idf
                * (p.tf * (k1 + 1))
                / (p.tf + k1 * (1 - b + b * a.doc_len / s.avgdl)) ) AS score
    FROM q
    JOIN terms     t ON t.term = q.term
    JOIN postings  p ON p.term = q.term
    JOIN articles  a ON a.doc_id = p.doc_id
    CROSS JOIN corpus_stats s
    WHERE filter_law IS NULL OR a.law_id = filter_law
    GROUP BY p.doc_id
    ORDER BY score DESC
    LIMIT k;
$$;


-- ---------------------------------------------------------------------
-- Example (tokens normally come from Python's tokenize()):
--
--   SELECT r.score, l.title_km, a.article_no, a.article_title
--   FROM bm25_search(ARRAY['ស','ញ្ជា','តិ','ស_ញ្ជា','ញ្ជា_តិ']) r
--   JOIN articles a USING (doc_id)
--   JOIN laws     l USING (law_id)
--   ORDER BY r.score DESC;
-- ---------------------------------------------------------------------


-- ---------------------------------------------------------------------
-- 5. Semantic + hybrid search: see db/schema_vector.sql (needs pgvector)
-- ---------------------------------------------------------------------
