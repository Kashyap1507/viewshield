"""ViewShield Streamlit dashboard (owner: Kashyap Rajivbhai Patel).

Start from the repository root:

    streamlit run kashyap/dashboard.py

All labels use plain language for a non-expert audience (M0 = "No protection",
M1 = "Change note", M2 = "ViewShield").

Sidebar: database, change (variant), model, engine, and Saved answers / Live AI. Saved
answers come only from the LLM cache, so the dashboard works with Ollama switched off.

Tabs:
* Try a question  - one question, three cards (M0 / M1 / M2) with a correct/wrong badge,
                    the answer table, the run time, the SQL and the prompt.
* Results         - accuracy and stability cards, the accuracy chart, the view-overhead
                    metric and chart, and the full tables.
* What changed    - the change description, the generated view SQL and the
                    losslessness check.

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

# Plain-language names for everything a visitor sees.
MODE_INFO = {
    "M0": ("No protection", "The AI sees the changed tables as they are now.", "🔴"),
    "M1": ("Change note", "The AI sees the changed tables plus a note on what changed.", "🟡"),
    "M2": ("ViewShield", "The AI sees our views, which look like the original tables.", "🔵"),
}
DB_NAMES = {"california_schools": "California Schools", "superhero": "Superheroes",
            "tpch_sf1": "TPC-H (speed benchmark)"}
OP_NAMES = {
    "rename": "Tables and columns renamed",
    "vsplit": "A table split into two",
    "junction": "A link moved into its own table",
    "lookup_merge": "A small lookup table merged in",
    "subtype_merge": "Similar tables merged into one",
}
ENGINE_NAMES = {"sqlite": "SQLite", "duckdb": "DuckDB"}

CSS = """
<style>
.vs-hero {background: linear-gradient(120deg, #005596 0%, #0a78c2 100%); color: #fff;
          padding: 1.6rem 1.8rem; border-radius: 14px; margin-bottom: 1.2rem;}
.vs-hero h1 {color: #fff; margin: 0 0 .3rem 0; font-size: 2.1rem;}
.vs-hero p {color: #e6f0f8; margin: 0; font-size: 1.05rem;}
.vs-hero .vs-tag {display: inline-block; background: #FECE00; color: #1F2328;
          font-weight: 600; border-radius: 999px; padding: .1rem .7rem; font-size: .8rem;
          margin-bottom: .6rem;}
.vs-step {background: #f3f7fb; border-radius: 12px; padding: 1rem 1.1rem; height: 100%;}
.vs-step b {color: #005596;}
</style>
"""


def op_label(ops: str) -> str:
    """'vsplit+junction' -> 'A table split into two, then a link moved ...'."""
    parts = [OP_NAMES.get(o, o) for o in ops.split("+")]
    return parts[0] if len(parts) == 1 else parts[0] + ", then " + parts[1][0].lower() \
        + parts[1][1:]


def db_label(name: str) -> str:
    """Friendly database name."""
    return DB_NAMES.get(name, name.replace("_", " ").title())


def mode_label(mode: str) -> str:
    """'M2' -> '🔵 ViewShield (M2)'."""
    title, _, icon = MODE_INFO[mode]
    return f"{icon} {title} ({mode})"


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
def hero():
    """Title banner and a three-step 'how it works' strip."""
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="vs-hero"><span class="vs-tag">COMP 8157 · Team 6</span>'
        "<h1>🛡️ ViewShield</h1>"
        "<p>Keeps AI database assistants working after the database is reorganised.</p>"
        "</div>", unsafe_allow_html=True)
    with st.expander("How does it work?", expanded=False):
        c1, c2, c3 = st.columns(3)
        c1.markdown('<div class="vs-step"><b>1 · The problem</b><br>An AI turns plain '
                    "English questions into SQL. When the database is reorganised (tables "
                    "split, renamed or merged), the AI starts writing wrong SQL.</div>",
                    unsafe_allow_html=True)
        c2.markdown('<div class="vs-step"><b>2 · Our fix</b><br>ViewShield adds SQL '
                    "<i>views</i> with the original table names. The AI keeps seeing the "
                    "layout it knows, while the real tables underneath have changed."
                    "</div>", unsafe_allow_html=True)
        c3.markdown('<div class="vs-step"><b>3 · The test</b><br>We ask the same question '
                    "three ways: 🔴 no protection, 🟡 with a change note, and 🔵 with "
                    "ViewShield. Then we check whose answer is correct.</div>",
                    unsafe_allow_html=True)


def main():
    """Lay out the sidebar and the three tabs."""
    st.set_page_config(page_title="ViewShield", page_icon="🛡️", layout="wide")
    cfg = load_cfg(os.environ.get("VIEWSHIELD_CONFIG", "config.yaml"))
    rdb = cfg["results_db"]
    hero()

    # ---- sidebar ---------------------------------------------------------------
    dbs = query(rdb, "SELECT name, sqlite_path FROM database ORDER BY source, name")
    if HOSTED and not dbs.empty:
        dbs = dbs[dbs["sqlite_path"].map(lambda p: Path(p).exists())]
    if dbs.empty:
        st.warning("No databases yet. Run `python run.py init`, `load` and `refactor`.")
        return
    with st.sidebar:
        st.header("⚙️ Settings")
        db = st.selectbox("1 · Database", dbs["name"].tolist(), format_func=db_label)
        variants = query(rdb, "SELECT variant_id, ops, path, lossless_ok FROM variant "
                              "WHERE db = ? ORDER BY variant_id", (db,))
        if variants.empty:
            st.warning("No changes built for this database - run `python run.py refactor`.")
            return
        vid = st.selectbox("2 · How the database was changed", variants["variant_id"].tolist(),
                           format_func=lambda v: op_label(v.split("__", 1)[-1]))
        model = st.selectbox("3 · AI model", cfg.get("models", ["qwen2.5-coder:7b"]))
        engine = st.selectbox("4 · Database engine", cfg.get("engines", ["sqlite", "duckdb"]),
                              format_func=lambda e: ENGINE_NAMES.get(e, e))
        if HOSTED:
            live = False
            st.info("**Online demo:** shows saved AI answers. Pick one of the sample "
                    "questions.", icon="💾")
        else:
            live = st.radio("5 · Answers from", ["Saved answers", "Live AI"],
                            horizontal=True,
                            help="Saved answers work without Ollama. Live AI asks the "
                                 "model on this computer.") == "Live AI"
        st.divider()
        st.caption("🔴 **No protection**: the AI sees the changed tables.  \n"
                   "🟡 **Change note**: changed tables plus a short note.  \n"
                   "🔵 **ViewShield**: our views that look like the original tables.")
    vrow = variants[variants["variant_id"] == vid].iloc[0]
    variant = load_variant(vrow["path"])
    base_db = dbs[dbs["name"] == db].iloc[0]["sqlite_path"]

    tab_ask, tab_res, tab_views = st.tabs(
        ["💬 Try a question", "📊 Results", "🔍 What changed"])

    # ---- tab 1: ask ------------------------------------------------------------
    with tab_ask:
        st.markdown(f"Ask a question about **{db_label(db)}**. The database has been "
                    f"changed (**{op_label(vid.split('__', 1)[-1]).lower()}**), and we "
                    "check which of the three approaches still gets the right answer.")
        qs = query(rdb, "SELECT q_id, text, evidence, gold_sql FROM question WHERE db = ? "
                        "ORDER BY q_id", (db,))
        # ⭐ = questions where ViewShield was right and both other approaches were wrong.
        wins = set(query(rdb, "SELECT q_id FROM run WHERE variant_id = ? AND model = ? "
                              "GROUP BY q_id HAVING "
                              "SUM(mode = 'M2' AND correct = 1) = 1 AND "
                              "SUM(mode IN ('M0', 'M1') AND correct = 0) = 2",
                         (vid, model)).get("q_id", pd.Series(dtype=str)).astype(str))
        labels = [("⭐ " if str(r.q_id) in wins else "") + f"{r.q_id}: {r.text}"
                  for r in qs.itertuples()]
        typed = "✏️ Type my own question (Live AI)"
        options = labels + ([] if HOSTED else [typed])
        first_win = next((i for i, lab in enumerate(labels) if lab.startswith("⭐")), 0)
        if wins:
            st.caption("⭐ = a question where only ViewShield got the right answer. "
                       "These are the best ones to show.")
        pick = st.selectbox("Pick a sample question", options, index=first_win)
        chosen = None if pick == typed else qs.iloc[options.index(pick)]
        question = st.text_area("Question", value="" if chosen is None else chosen["text"],
                                height=80, disabled=HOSTED,
                                placeholder="e.g. How many superheroes have blue eyes?")
        evidence = st.text_input(
            "Hint for the AI (optional)",
            value="" if chosen is None else (chosen["evidence"] or ""), disabled=HOSTED,
            placeholder="e.g. blue eyes refers to colour = 'Blue'",
            help="Extra facts the AI cannot guess, for example how a value is spelled in "
                 "the data ('Blue', not 'blue') or what a column abbreviation means.")
        if chosen is None:
            st.caption("💡 Tip: values in the data are case-sensitive. If your question "
                       "names a value (a colour, a county, a publisher), put its exact "
                       "spelling in the hint.")
        gold_sql = None if chosen is None else chosen["gold_sql"]
        if st.button("Ask all three ▶", type="primary", disabled=not question.strip()):
            cols = st.columns(3)
            verdicts = {}
            for col, mode in zip(cols, MODES):
                title, desc, icon = MODE_INFO[mode]
                with col, st.container(border=True):
                    st.subheader(f"{icon} {title}")
                    st.caption(desc)
                    try:
                        with st.spinner("Thinking ..."):
                            res = ask_question(variant, question, evidence, model, mode,
                                               replay=not live, gold_sql=gold_sql,
                                               base_db=base_db,
                                               timeout_s=cfg.get("timeout_s", 30),
                                               cache_path=cfg["llm_cache"])
                    except Exception as exc:  # e.g. Ollama not running in Live mode
                        st.error(f"Could not reach the AI model: {exc}")
                        continue
                    if res["status"] == "NOT_CACHED":
                        st.info("No saved answer for this question. "
                                + ("Pick a sample question." if HOSTED
                                   else "Switch to Live AI."))
                        continue
                    correct, rows, ms, status = (res["correct"], res["rows"], res["ms"],
                                                 res["status"])
                    if engine == "duckdb" and res["sql"]:
                        r2, correct = run_on_engine(variant, base_db, res["sql"], gold_sql,
                                                    "duckdb", cfg.get("timeout_s", 30))
                        rows, ms, status = r2["rows"], r2["ms"], r2["status"]
                    verdicts[mode] = correct
                    if correct == 1:
                        st.success("**Correct answer** ✅")
                    elif correct == 0:
                        why = "wrong result" if status == "OK" else "the SQL failed"
                        st.error(f"**Wrong answer** ❌ ({why})")
                    else:
                        st.info("Answer not checked (no reference answer).")
                    if rows is not None:
                        table = pd.DataFrame(rows)
                        table.columns = (["Answer"] if table.shape[1] == 1 else
                                         [f"Column {i + 1}" for i in range(table.shape[1])])
                        st.dataframe(table, hide_index=True, width="stretch",
                                     height=min(38 + 35 * len(rows), 220))
                    elif res["error"]:
                        st.caption(f"Error: {res['error']}")
                    st.caption(f"⏱️ {ms:.1f} ms on {ENGINE_NAMES.get(engine, engine)}")
                    with st.expander("SQL the AI wrote"):
                        st.code(res["sql"] or "-- the AI gave no SQL", language="sql")
                    with st.expander("What the AI was shown"):
                        st.code(res["prompt"], language="sql")
            right = [MODE_INFO[m][0] for m in MODES if verdicts.get(m) == 1]
            if any(v is not None for v in verdicts.values()):
                if right:
                    st.markdown(f"**Got it right:** {', '.join(right)}.")
                else:
                    st.markdown("**None of the three got this one right.**")

    # ---- tab 2: results --------------------------------------------------------
    with tab_res:
        summ = summary(rdb) if Path(rdb).exists() else pd.DataFrame()
        st.subheader("How often does the AI get the right answer?")
        if summ.empty:
            st.info("No experiment results yet - run `python run.py run`.")
        else:
            c1, c2 = st.columns(2)
            f_db = c1.multiselect("Databases", sorted(summ["db"].unique()),
                                  default=sorted(summ["db"].unique()), format_func=db_label)
            f_model = c2.multiselect("AI models", sorted(summ["model"].unique()),
                                     default=sorted(summ["model"].unique()))
            view = summ[summ["db"].isin(f_db) & summ["model"].isin(f_model)]
            runs = query(rdb, "SELECT r.mode, r.correct, r.model, v.db, v.ops FROM run r "
                              "JOIN variant v ON v.variant_id = r.variant_id")
            runs = runs[runs["db"].isin(f_db) & runs["model"].isin(f_model)].copy()
            runs["ops"] = runs["ops"].map(lambda s: "+".join(json.loads(s)))
            runs["correct"] = runs["correct"].fillna(0).astype(int)
            if not runs.empty:
                acc = runs.groupby("mode")["correct"].mean()
                agr = view.groupby("mode")["agreement"].mean()
                cards = st.columns(3)
                for card, mode in zip(cards, MODES):
                    if mode in acc:
                        with card, st.container(border=True):
                            st.metric(mode_label(mode), f"{acc[mode]:.0%} correct",
                                      help=MODE_INFO[mode][1])
                            if mode in agr:
                                st.caption(f"Same result on every change: "
                                           f"**{agr[mode]:.0%}** of questions")
                st.caption("**Same result on every change** shows stability: how often a "
                           "question gets the same outcome however the database was "
                           "changed. ViewShield aims for 100%.")
                st.image(chart_png(accuracy_chart, runs))
            with st.expander("Full results table"):
                table = view.assign(
                    db=view["db"].map(db_label), ops=view["ops"].map(op_label),
                    mode=view["mode"].map(mode_label),
                    accuracy=(view["accuracy"] * 100).round(1),
                    agreement=(view["agreement"] * 100).round(1),
                ).rename(columns={"db": "Database", "ops": "Change", "model": "AI model",
                                  "mode": "Approach", "n": "Questions",
                                  "accuracy": "Correct %", "agreement": "Stable %"})
                st.dataframe(table, hide_index=True, width="stretch")

        st.divider()
        st.subheader(f"Do the views slow queries down? ({ENGINE_NAMES.get(engine, engine)})")
        cost = query(rdb, "SELECT variant_id, engine, query_id, path, median_ms, join_count "
                          "FROM cost_run WHERE engine = ?", (engine,))
        if cost.empty:
            st.info("No speed measurements for this engine - run `python run.py profile`.")
        else:
            ratios = overhead_table(cost)
            med = ratios["ratio"].dropna().median()
            st.metric("Typical extra time when querying through views",
                      f"{(med - 1) * 100:+.0f}%",
                      help="Median of (time through views ÷ time on the real tables) over "
                           "the TPC-H benchmark queries the change affects. 0% = no slowdown.")
            st.caption("Each dot is one TPC-H benchmark query. 1× means the view is exactly "
                       "as fast as the real tables; above 1× means slower.")
            st.image(chart_png(overhead_chart, ratios))
            with st.expander("Full timing table"):
                st.dataframe(ratios.rename(columns={
                    "variant_id": "Change", "engine": "Engine", "query_id": "Query",
                    "base_ms": "Real tables (ms)", "view_ms": "Through views (ms)",
                    "ratio": "Times slower", "base_joins": "Joins (tables)",
                    "view_joins": "Joins (views)"}), hide_index=True, width="stretch")

    # ---- tab 3: views ----------------------------------------------------------
    with tab_views:
        st.subheader("What was changed in the database")
        for c in variant["changes"]:
            st.markdown(f"- {c['description']}")
        st.subheader("How ViewShield rebuilds the original tables")
        st.caption("Each view keeps an original table name and columns, so the AI "
                   "(and old queries) never notice the change.")
        for name, sql in variant["views"].items():
            with st.expander(f"View `{name}`", expanded=len(variant["views"]) <= 2):
                st.code(sql, language="sql")
        st.subheader("Prove that no data was lost")
        st.caption("Compares every original table with its view, row by row, in both "
                   "directions.")
        if st.button("Run the check ✔"):
            res = cached_check(base_db, variant["path"])
            if res["all_ok"]:
                st.success("✅ No data lost: every original table is reproduced exactly.")
            else:
                st.error("❌ Some tables differ from the original.")
            st.dataframe(pd.DataFrame(res["tables"]).T.rename_axis("table").reset_index(),
                         hide_index=True, width="stretch")


main()
