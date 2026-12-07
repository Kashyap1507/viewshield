# ViewShield

**COMP 8157 Advanced Database Topics, Team 6.** A research prototype that keeps LLM Text-to-SQL assistants working after a database is refactored.

## Live demo

- **Online:** <https://viewshield.onrender.com>. It shows saved AI answers and opens in any browser.
- **Laptop, with live AI:** run `bash start_demo.sh`, then open <http://localhost:8501>.
- **Presenter guide:** [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md)

## Summary

Text-to-SQL assistants are prompted with a database schema. When the database is refactored without losing data (tables split, renamed, keys moved), questions that used to work start failing, because the model now sees a schema it was never tuned for.

ViewShield keeps a **stable external schema** made of SQL **views** that have exactly the original table names and column order. After a refactoring only the views are regenerated, so the assistant keeps seeing the original schema.

We compare three prompt modes for a local LLM served by Ollama:

| Mode | What the model sees |
|------|---------------------|
| **M0** | the refactored base tables S′ |
| **M1** | S′ plus a plain-English change note |
| **M2** | the views E (identical to the original schema S) |

We measure:

- **execution accuracy** (BIRD rule)
- **cross-variant agreement**
- the **execution cost** of querying through views instead of base tables, on SQLite and DuckDB with the 22 TPC-H queries

## Team and folder ownership

| Folder | Owner | Responsibility |
|--------|-------|----------------|
| `karthick/` | Karthick Hariharan | data loading (TPC-H, BIRD), refactoring operators, losslessness checker |
| `riyaz/` | Riyaz Mohammad | prompts, LLM client and cache, safe SQL executor, evaluator |
| `kashyap/` | Kashyap Rajivbhai Patel | cost profiler, report charts, Streamlit dashboard |
| root files | Kashyap Rajivbhai Patel | `run.py`, `config.yaml`, `schema.sql`, README, setup |

Each folder is self-contained. Modules import across folders with absolute imports, for example `from karthick.refactor import build_variant`. **Run everything from the repository root.**

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Local LLM (https://ollama.com)
ollama pull qwen2.5-coder:7b       # or qwen2.5-coder:3b on 8 GB RAM machines
```

If you use the 3b model, change `models:` in `config.yaml` to match.

### BIRD dev set

Download the BIRD **dev** set from <https://bird-bench.github.io/> and unzip it so that the folder looks like this:

```
bird/dev/dev.json
bird/dev/dev_databases/california_schools/california_schools.sqlite
bird/dev/dev_databases/superhero/superhero.sqlite
```

`bird/` is git-ignored. Without it, `load` still builds TPC-H and the profiling half of the project works. The accuracy experiment needs BIRD.

## CLI usage

```bash
python run.py init        # create data/results.db
python run.py load        # TPC-H (DuckDB dbgen -> SQLite copy) + BIRD databases + questions
python run.py refactor    # build every variant in config.yaml and its views
python run.py check       # two-way EXCEPT losslessness check per variant
python run.py run         # LLM experiment: db x variant x question x model x mode (resumable)
python run.py profile     # TPC-H base vs. view cost on SQLite and DuckDB
python run.py report      # results/accuracy_by_mode.png, results/view_overhead.png, CSVs
python run.py ask --db superhero --ops vsplit --question "How many superheroes are there?"

streamlit run kashyap/dashboard.py   # interactive dashboard (Replay mode works with Ollama off)
pytest -q                            # unit tests
```

Set `replay: true` in `config.yaml`, or pass `ask --replay`, to answer only from the LLM cache.

### Re-running is cheap (resume)

Every stage skips work that is already done, so you can re-run the whole chain at any time and stop it (Ctrl+C) whenever you like. The next run continues where the last one stopped.

| Stage | Skips when | Redo with |
|-------|------------|-----------|
| `load` | the TPC-H / BIRD copies already exist and are up to date | `load --force` (BIRD), or delete `data/tpch_sf*.*` |
| `refactor` | the variant's `.sqlite` + `.json` exist and are newer than the original database | `refactor --force` |
| `check` | the variant already has a lossless verdict | `check --force` |
| `profile` | a `cost_run` row already exists for that (variant, engine, query, base/view) | `profile --force` |
| `run` | a `run` row already exists for that (variant, question, model, mode) | delete rows from `run` |

Rebuilding a variant with `refactor --force` deletes that variant's old `cost_run` rows, so the profiler measures it again automatically. Base-table timings don't depend on the variant, so they are measured once per database and engine and reused for every variant.

## Interface contract

### `karthick/loader.py`
- `make_tpch(sf=1, out_dir="data") -> {"sqlite": path, "duckdb": path}`: DuckDB `INSTALL tpch; LOAD tpch; CALL dbgen(sf=sf)` writes `data/tpch_sf{sf}.duckdb`. Every table is then copied into `data/tpch_sf{sf}.sqlite` through DuckDB's sqlite extension (DECIMAL cast to DOUBLE), and row counts are verified.
- `load_bird_db(name, bird_dir, out_dir="data") -> {"sqlite", "duckdb"}`: copies `bird_dir/dev_databases/<name>/<name>.sqlite` and makes a DuckDB copy.
- `load_bird_questions(bird_dir, db_names, per_db=50, seed=42) -> [{"q_id","db","question","evidence","gold_sql","difficulty"}]`

### `karthick/refactor.py`
- `OPERATORS = ["rename","vsplit","junction","lookup_merge","subtype_merge"]`
- `build_variant(base_sqlite, ops, out_path, table=None) -> {"variant_id","path","ops","changes":[{"op","table","new_tables","description"}],"views":{orig_table: view_sql},"lossless_ok": None}`
- `change_note(variant) -> str`: one sentence per change (used by M1)

Operators:

| Operator | Refactoring | View |
|----------|-------------|------|
| `vsplit` | `T(pk,A,B)` becomes `T_core(pk,A)` + `T_ext(pk,B)` | `JOIN USING pk` |
| `rename` | deterministic abbreviation of table and column names | `AS` restores the names |
| `junction` | a foreign-key column moves to `T_fk(pk,fk)` | `T_core LEFT JOIN T_fk` |
| `lookup_merge` | lookup `L` folded into its parent `P` as `P_wide`; unreferenced rows kept in `L_unreferenced` | `P` = projection; `L` = `DISTINCT` from `P_wide` `UNION` `L_unreferenced` |
| `subtype_merge` | tables sharing a PK domain become `A_all(pk,type,…)` | filter by `type` |

### `karthick/checker.py`
- `check_lossless(base_sqlite, variant_sqlite) -> {"tables":{t:{"missing","extra","rows_base","rows_view","ok"}},"all_ok"}`

### `riyaz/executor.py`
- `is_safe(sql, dialect="sqlite") -> bool`: exactly one read-only SELECT/UNION/INTERSECT/EXCEPT statement (WITH allowed)
- `run_sql(db_path, sql, engine="sqlite", timeout_s=30) -> {"status","rows","ms","error"}`: read-only connections with an enforced timeout

### `riyaz/llm.py`
- `generate_sql(model, prompt, replay=False, cache_path="data/llm_cache.db") -> str | None`: sha256 cache, then Ollama `/api/generate` with temperature 0 and seed 42

### `riyaz/prompts.py`
- `schema_text(db_path, mode, variant) -> str`
- `build_prompt(question, evidence, schema, dialect="sqlite") -> str`: identical template for all modes

### `riyaz/evaluator.py`
- `results_match(rows_a, rows_b) -> bool`: compares rows as sets of tuples, with floats rounded to 6 decimals
- `run_experiment(config_path="config.yaml") -> int`: resumable, one `run` row per combination
- `summary(results_db="data/results.db") -> pandas.DataFrame`

### `kashyap/profiler.py`
- `tpch_queries() -> [(int, str)]`
- `profile_query(db_path, sql, engine, repeat=5) -> {"median_ms","join_count","plan_text"}`
- `profile_variant(base_db, variant, queries, engines) -> int`: writes `cost_run` rows

### `kashyap/report.py`
- `make_report(results_db="data/results.db", out_dir="results") -> [files]`

### `kashyap/dashboard.py`
- Streamlit app with three tabs: *Ask a question*, *Experiment results*, *Views & losslessness*

## Results database

`schema.sql` defines `database`, `question`, `variant`, `view_def`, `model`, `run`, `llm_cache` and `cost_run`. `python run.py init` creates them in `data/results.db`.
