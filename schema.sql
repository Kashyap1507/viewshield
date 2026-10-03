-- ViewShield results database (SQLite).
-- Created by `python run.py init` as data/results.db.
-- Every statement uses IF NOT EXISTS so `init` can be re-run safely.

-- One row per source database (TPC-H scale factor or BIRD database).
CREATE TABLE IF NOT EXISTS database (
    name        TEXT PRIMARY KEY,          -- e.g. tpch_sf1, california_schools
    source      TEXT NOT NULL,             -- 'tpch' or 'bird'
    sqlite_path TEXT NOT NULL,             -- path to the SQLite copy
    duckdb_path TEXT                       -- path to the DuckDB copy
);

-- BIRD natural-language questions with their gold SQL.
CREATE TABLE IF NOT EXISTS question (
    q_id       TEXT PRIMARY KEY,           -- BIRD question_id (as text)
    db         TEXT NOT NULL REFERENCES database(name),
    text       TEXT NOT NULL,              -- the natural-language question
    evidence   TEXT,                       -- BIRD external-knowledge hint
    gold_sql   TEXT NOT NULL,              -- reference SQL on the ORIGINAL schema
    difficulty TEXT                        -- simple / moderate / challenging
);

-- One row per refactored copy of a database.
CREATE TABLE IF NOT EXISTS variant (
    variant_id  TEXT PRIMARY KEY,          -- e.g. superhero__vsplit+junction
    db          TEXT NOT NULL REFERENCES database(name),
    ops         TEXT NOT NULL,             -- JSON list of operators, in order
    path        TEXT NOT NULL,             -- SQLite file of the variant
    lossless_ok INTEGER,                   -- NULL = not checked, 1 = ok, 0 = failed
    created_at  TEXT NOT NULL
);

-- The external-schema views generated for each variant.
CREATE TABLE IF NOT EXISTS view_def (
    variant_id TEXT NOT NULL REFERENCES variant(variant_id),
    table_name TEXT NOT NULL,              -- original table name (= view name)
    view_sql   TEXT NOT NULL,              -- CREATE VIEW statement
    PRIMARY KEY (variant_id, table_name)
);

-- LLMs evaluated.
CREATE TABLE IF NOT EXISTS model (
    name TEXT PRIMARY KEY                  -- Ollama tag, e.g. qwen2.5-coder:7b
);

-- One row per (variant, question, model, mode) combination.
CREATE TABLE IF NOT EXISTS run (
    run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    variant_id  TEXT NOT NULL REFERENCES variant(variant_id),
    q_id        TEXT NOT NULL REFERENCES question(q_id),
    model       TEXT NOT NULL REFERENCES model(name),
    mode        TEXT NOT NULL CHECK (mode IN ('M0', 'M1', 'M2')),
    prompt_hash TEXT,                      -- sha256(model + prompt)
    gen_sql     TEXT,                      -- SQL extracted from the LLM answer
    status      TEXT,                      -- OK / REJECTED / ERROR / TIMEOUT / NO_SQL
    correct     INTEGER,                   -- 1 if result equals gold result
    latency_ms  REAL,                      -- execution time of gen_sql
    UNIQUE (variant_id, q_id, model, mode)
);

-- Cache of raw LLM responses (same layout as data/llm_cache.db).
CREATE TABLE IF NOT EXISTS llm_cache (
    prompt_hash TEXT PRIMARY KEY,
    model       TEXT NOT NULL,
    response    TEXT,
    created_at  TEXT NOT NULL
);

-- Execution-cost measurements: base tables vs. views.
CREATE TABLE IF NOT EXISTS cost_run (
    cost_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    variant_id TEXT NOT NULL REFERENCES variant(variant_id),
    engine     TEXT NOT NULL,              -- sqlite or duckdb
    query_id   INTEGER NOT NULL,           -- TPC-H query number 1..22
    path       TEXT NOT NULL CHECK (path IN ('base', 'view')),
    median_ms  REAL,                       -- NULL if the query timed out / failed
    join_count INTEGER,
    plan_text  TEXT
);
