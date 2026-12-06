"""ViewShield Streamlit dashboard (owner: Kashyap Rajivbhai Patel).

Start from the repository root:

    streamlit run kashyap/dashboard.py

Sidebar: database, variant, model, engine, and Live / Replay. Replay answers only from
the LLM cache, so the whole dashboard works with Ollama switched off.

Tabs:
* Ask a question         - one question, three columns (M0 / M1 / M2) with the SQL, the
                           answer table, a correct/incorrect badge and the run time.
* Experiment results     - accuracy + agreement table and the two report charts, with
                           filters.
* Views & losslessness   - the generated view SQL and the check_lossless table.

The config file can be overridden with the VIEWSHIELD_CONFIG environment variable
(used by the tests).

Set VIEWSHIELD_HOSTED=1 for the online (Render) demo: Replay only, and databases whose
SQLite file is not deployed (TPC-H, ~9 GB) are hidden from the sidebar.
"""

from __future__ import annotations

import io
import json
import os
import sqlite3
import sys
from pathlib import Path

# `streamlit run kashyap/dashboard.py` puts kashyap/ on sys.path, not the repo root;
# add the root so cross-folder imports (karthick.*, riyaz.*) resolve.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import sqlglot  # noqa: E402
import streamlit as st  # noqa: E402
import yaml  # noqa: E402

from karthick.checker import check_lossless  # noqa: E402
from karthick.refactor import load_variant  # noqa: E402
from kashyap.profiler import ensure_duckdb  # noqa: E402
from kashyap.report import accuracy_chart, overhead_chart, overhead_table  # noqa: E402
from riyaz.evaluator import ask_question, results_match, summary  # noqa: E402
from riyaz.executor import run_sql  # noqa: E402

HOSTED = os.environ.get("VIEWSHIELD_HOSTED") == "1"
MODES = ["M0", "M1", "M2"]
MODE_TITLES = {"M0": "M0 · refactored tables", "M1": "M1 · tables + change note",
               "M2": "M2 · ViewShield views"}


# --------------------------------------------------------------------------------------
# Data access (cached so reruns of the script stay fast)
# --------------------------------------------------------------------------------------
@st.cache_data
def load_cfg(path: str) -> dict:
    """Read config.yaml (cached) and fill in the runtime-location defaults."""
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    cfg.setdefault("results_db", "data/results.db")
    cfg.setdefault("llm_cache", "data/llm_cache.db")
    return cfg


def query(results_db: str, sql: str, params=()) -> pd.DataFrame:
    """Run a read query on the results database (empty frame if it does not exist)."""
    if not Path(results_db).exists():
        return pd.DataFrame()
    con = sqlite3.connect(results_db)
    try:
        return pd.read_sql_query(sql, con, params=params)
    finally:
        con.close()


@st.cache_data(show_spinner="Checking losslessness ...")
def cached_check(base: str, variant_path: str) -> dict:
    """check_lossless is expensive on large databases; cache it per variant file."""
    return check_lossless(base, variant_path)


def chart_png(draw, data) -> bytes:
    """Render one of the report.py chart functions into PNG bytes for st.image."""
    buf = io.BytesIO()
    draw(data, buf)
    return buf.getvalue()


def run_on_engine(variant, base_db, sql, gold_sql, engine, timeout_s):
    """Re-execute generated / gold SQL on DuckDB copies (prompts are SQLite dialect)."""
    duck_view = ensure_duckdb(variant["path"], variant["views"])
    res = run_sql(duck_view, sqlglot.transpile(sql, read="sqlite", write="duckdb")[0],
                  "duckdb", timeout_s)
    gold = None
    if gold_sql:
        g = run_sql(ensure_duckdb(base_db),
                    sqlglot.transpile(gold_sql, read="sqlite", write="duckdb")[0],
                    "duckdb", timeout_s)
        gold = g["rows"] if g["status"] == "OK" else None
    correct = None if gold is None else int(res["status"] == "OK"
                                            and results_match(res["rows"], gold))
    return res, correct


# --------------------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------------------
def main():
    """Lay out the sidebar and the three tabs."""
    st.set_page_config(page_title="ViewShield", layout="wide")
    cfg = load_cfg(os.environ.get("VIEWSHIELD_CONFIG", "config.yaml"))
    rdb = cfg["results_db"]

    st.title("ViewShield")
    st.caption("Stable view-based external schemas for LLM Text-to-SQL · COMP 8157 Team 6")

    # ---- sidebar ---------------------------------------------------------------
    dbs = query(rdb, "SELECT name, sqlite_path FROM database ORDER BY source, name")
    if HOSTED and not dbs.empty:
        dbs = dbs[dbs["sqlite_path"].map(lambda p: Path(p).exists())]
    if dbs.empty:
        st.warning("No databases yet. Run `python run.py init`, `load` and `refactor`.")
        return
    with st.sidebar:
        st.header("Settings")
        db = st.selectbox("Database", dbs["name"].tolist())
        variants = query(rdb, "SELECT variant_id, path, lossless_ok FROM variant "
                              "WHERE db = ? ORDER BY variant_id", (db,))
        if variants.empty:
            st.warning("No variants for this database - run `python run.py refactor`.")
            return
        vid = st.selectbox("Variant", variants["variant_id"].tolist(),
                           format_func=lambda v: v.split("__", 1)[-1])
        model = st.selectbox("Model", cfg.get("models", ["qwen2.5-coder:7b"]))
        engine = st.selectbox("Engine", cfg.get("engines", ["sqlite", "duckdb"]))
        if HOSTED:
            live = False
            st.caption("Online demo: Replay mode only (cached LLM answers). "
                       "Pick one of the listed BIRD questions.")
        else:
            live = st.radio("LLM", ["Replay", "Live"], horizontal=True,
                            help="Replay uses cached answers only (Ollama may be off).") == "Live"
    vrow = variants[variants["variant_id"] == vid].iloc[0]
    variant = load_variant(vrow["path"])
    base_db = dbs[dbs["name"] == db].iloc[0]["sqlite_path"]

    tab_ask, tab_res, tab_views = st.tabs(
        ["Ask a question", "Experiment results", "Views & losslessness"])

    # ---- tab 1: ask ------------------------------------------------------------
    with tab_ask:
        qs = query(rdb, "SELECT q_id, text, evidence, gold_sql FROM question WHERE db = ? "
                        "ORDER BY q_id", (db,))
        options = ["(type your own question)"] + [f"{r.q_id}: {r.text}" for r in qs.itertuples()]
        pick = st.selectbox("BIRD question", options)
        chosen = None if pick == options[0] else qs.iloc[options.index(pick) - 1]
        question = st.text_area("Question", value="" if chosen is None else chosen["text"])
        evidence = st.text_input("Evidence (optional)",
                                 value="" if chosen is None else (chosen["evidence"] or ""))
        gold_sql = None if chosen is None else chosen["gold_sql"]
        if st.button("Ask", type="primary", disabled=not question.strip()):
            cols = st.columns(3)
            for col, mode in zip(cols, MODES):
                with col:
                    st.subheader(MODE_TITLES[mode])
                    try:
                        res = ask_question(variant, question, evidence, model, mode,
                                           replay=not live, gold_sql=gold_sql, base_db=base_db,
                                           timeout_s=cfg.get("timeout_s", 30),
                                           cache_path=cfg["llm_cache"])
                    except Exception as exc:  # e.g. Ollama not running in Live mode
                        st.error(f"LLM call failed: {exc}")
                        continue
                    if res["status"] == "NOT_CACHED":
                        st.info("No cached answer for this prompt. "
                                + ("Pick a listed BIRD question." if HOSTED else "Switch to Live."))
                        continue
                    correct, rows, ms, status = res["correct"], res["rows"], res["ms"], res["status"]
                    if engine == "duckdb" and res["sql"]:
                        r2, correct = run_on_engine(variant, base_db, res["sql"], gold_sql,
                                                    "duckdb", cfg.get("timeout_s", 30))
                        rows, ms, status = r2["rows"], r2["ms"], r2["status"]
                    st.code(res["sql"] or "-- no SQL in the answer", language="sql")
                    if correct == 1:
                        st.success("Correct")
                    elif correct == 0:
                        st.error(f"Incorrect ({status})")
                    else:
                        st.info(f"Not graded ({status})")
                    st.caption(f"{engine} · {ms:.1f} ms")
                    if rows is not None:
                        st.dataframe(pd.DataFrame(rows), hide_index=True,
                                     use_container_width=True)
                    elif res["error"]:
                        st.caption(res["error"])
                    with st.expander("Prompt"):
                        st.code(res["prompt"], language="sql")

    # ---- tab 2: results --------------------------------------------------------
    with tab_res:
        summ = summary(rdb) if Path(rdb).exists() else pd.DataFrame()
        if summ.empty:
            st.info("No experiment runs yet - run `python run.py run`.")
        else:
            c1, c2 = st.columns(2)
            f_db = c1.multiselect("Databases", sorted(summ["db"].unique()),
                                  default=sorted(summ["db"].unique()))
            f_model = c2.multiselect("Models", sorted(summ["model"].unique()),
                                     default=sorted(summ["model"].unique()))
            view = summ[summ["db"].isin(f_db) & summ["model"].isin(f_model)]
            runs = query(rdb, "SELECT r.mode, r.correct, r.model, v.db, v.ops FROM run r "
                              "JOIN variant v ON v.variant_id = r.variant_id")
            runs = runs[runs["db"].isin(f_db) & runs["model"].isin(f_model)].copy()
            runs["ops"] = runs["ops"].map(lambda s: "+".join(json.loads(s)))
            runs["correct"] = runs["correct"].fillna(0).astype(int)
            st.image(chart_png(accuracy_chart, runs))
            st.dataframe(view, hide_index=True, use_container_width=True)
        cost = query(rdb, "SELECT variant_id, engine, query_id, path, median_ms, join_count "
                          "FROM cost_run WHERE engine = ?", (engine,))
        st.subheader(f"View overhead on TPC-H ({engine})")
        if cost.empty:
            st.info("No profiling data for this engine - run `python run.py profile`.")
        else:
            ratios = overhead_table(cost)
            st.image(chart_png(overhead_chart, ratios))
            st.dataframe(ratios, hide_index=True, use_container_width=True)

    # ---- tab 3: views ----------------------------------------------------------
    with tab_views:
        st.markdown("**Changes**  \n" + "  \n".join(f"- {c['description']}"
                                                   for c in variant["changes"]))
        for name, sql in variant["views"].items():
            with st.expander(f"View {name}", expanded=len(variant["views"]) <= 2):
                st.code(sql, language="sql")
        if st.button("Run losslessness check"):
            res = cached_check(base_db, variant["path"])
            badge = st.success if res["all_ok"] else st.error
            badge("All original tables are reproduced exactly." if res["all_ok"]
                  else "Some tables differ from the original.")
            st.dataframe(pd.DataFrame(res["tables"]).T.rename_axis("table").reset_index(),
                         hide_index=True, use_container_width=True)


main()
