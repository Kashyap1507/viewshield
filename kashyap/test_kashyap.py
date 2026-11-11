"""Tests for kashyap/ (profiler, report, dashboard smoke test).

Run from the repository root with ``pytest -q``.
"""

import json
import sqlite3
import sys
from pathlib import Path

import pytest

# Put the repo root on sys.path so cross-folder imports work (no conftest.py allowed).
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from karthick.loader import make_tpch  # noqa: E402
from karthick.refactor import build_variant  # noqa: E402
from kashyap.profiler import (ensure_duckdb, profile_query, profile_variant,  # noqa: E402
                              to_engine_sql, tpch_queries)
from kashyap.report import make_report  # noqa: E402


@pytest.fixture(scope="module")
def tpch(tmp_path_factory):
    """TPC-H sf=0.01 (SQLite + DuckDB) in a temporary folder."""
    return make_tpch(sf=0.01, out_dir=str(tmp_path_factory.mktemp("tpch")))


def test_profile_query_sqlite(tpch):
    """profile_query returns a median time and a join count on SQLite."""
    sql = ("SELECT COUNT(*) FROM orders JOIN customer ON o_custkey = c_custkey "
           "JOIN nation ON c_nationkey = n_nationkey")
    r = profile_query(tpch["sqlite"], sql, "sqlite", repeat=3)
    assert r["median_ms"] is not None and r["median_ms"] >= 0
    assert r["join_count"] == 2  # three table accesses -> two joins
    assert "SCAN" in r["plan_text"] or "SEARCH" in r["plan_text"]


def test_profile_query_duckdb(tpch):
    """On DuckDB the join count comes from the physical EXPLAIN plan."""
    sql = "SELECT COUNT(*) FROM orders JOIN customer ON o_custkey = c_custkey"
    r = profile_query(tpch["duckdb"], sql, "duckdb", repeat=3)
    assert r["median_ms"] is not None
    assert r["join_count"] == 1


def test_all_tpch_queries_translate_to_sqlite(tpch):
    """All 22 TPC-H queries run on SQLite after translation."""
    from riyaz.executor import run_sql
    qs = tpch_queries()
    assert [q[0] for q in qs] == list(range(1, 23))
    for qid, q in qs:
        assert run_sql(tpch["sqlite"], to_engine_sql(q, "sqlite"))["status"] == "OK", qid


def test_profile_variant_writes_rows(tpch, tmp_path):
    """profile_variant writes base and view rows for queries touching replaced tables."""
    results = tmp_path / "results.db"
    sqlite3.connect(results).executescript((ROOT / "schema.sql").read_text())
    v = build_variant(tpch["sqlite"], ["vsplit"], str(tmp_path / "v.sqlite"))
    queries = [q for q in tpch_queries() if q[0] in (3, 6)]  # Q3 reads orders, Q6 not
    n = profile_variant({"sqlite": tpch["sqlite"]}, v, queries, ["sqlite", "duckdb"],
                        results_db=str(results), repeat=1)
    assert n == 4  # Q3 only x 2 engines x 2 paths
    rows = sqlite3.connect(results).execute(
        "SELECT engine, path, median_ms FROM cost_run").fetchall()
    assert {(e, p) for e, p, _ in rows} == {("sqlite", "base"), ("sqlite", "view"),
                                           ("duckdb", "base"), ("duckdb", "view")}
    assert all(ms is not None for _, _, ms in rows)
    # The DuckDB copy of the variant exposes the view under the original name.
    import duckdb
    con = duckdb.connect(ensure_duckdb(v["path"], v["views"]), read_only=True)
    assert con.execute("SELECT COUNT(*) FROM orders").fetchone()[0] > 0
    con.close()


def test_profile_variant_resumes(tpch, tmp_path):
    """A second profile_variant call measures nothing; force=True measures again."""
    results = tmp_path / "results.db"
    sqlite3.connect(results).executescript((ROOT / "schema.sql").read_text())
    v = build_variant(tpch["sqlite"], ["vsplit"], str(tmp_path / "v.sqlite"))
    queries = [q for q in tpch_queries() if q[0] == 3]
    args = ({"sqlite": tpch["sqlite"]}, v, queries, ["sqlite"])
    assert profile_variant(*args, results_db=str(results), repeat=1) == 2
    assert profile_variant(*args, results_db=str(results), repeat=1) == 0  # resumed
    # Simulate an interruption: drop the view row only -> only that row is redone.
    with sqlite3.connect(results) as con:
        con.execute("DELETE FROM cost_run WHERE path = 'view'")
    assert profile_variant(*args, results_db=str(results), repeat=1) == 1
    assert profile_variant(*args, results_db=str(results), repeat=1, force=True) == 2
    n = sqlite3.connect(results).execute("SELECT COUNT(*) FROM cost_run").fetchone()[0]
    assert n == 2  # force replaced the rows instead of duplicating them


def _fake_results(path: Path):
    """Create a tiny results.db with runs and cost rows for two variants."""
    con = sqlite3.connect(path)
    con.executescript((ROOT / "schema.sql").read_text())
    for vid, ops in (("db__vsplit", ["vsplit"]), ("db__rename", ["rename"])):
        con.execute("INSERT INTO variant VALUES (?, 'db', ?, 'x.sqlite', 1, 'now')",
                    (vid, json.dumps(ops)))
        for q in range(4):
            for mode, ok in (("M0", q % 2), ("M1", int(q < 3)), ("M2", 1)):
                con.execute("INSERT INTO run (variant_id, q_id, model, mode, status, correct, "
                            "latency_ms) VALUES (?,?,?,?,?,?,?)",
                            (vid, str(q), "m", mode, "OK", ok, 1.0))
        for engine in ("sqlite", "duckdb"):
            for qid in (1, 3, 5):
                for path, ms in (("base", 10.0), ("view", 10.0 + qid)):
                    con.execute("INSERT INTO cost_run (variant_id, engine, query_id, path, "
                                "median_ms, join_count, plan_text) VALUES (?,?,?,?,?,?,?)",
                                (vid, engine, qid, path, ms, qid, "plan"))
    con.commit()
    con.close()


def test_make_report_on_fake_results(tmp_path):
    """make_report writes both charts and the CSV exports."""
    db = tmp_path / "results.db"
    _fake_results(db)
    files = make_report(str(db), str(tmp_path / "out"))
    names = {Path(f).name for f in files}
    assert {"accuracy_by_mode.png", "view_overhead.png", "accuracy_summary.csv",
            "view_overhead.csv"} <= names
    for f in files:
        assert Path(f).stat().st_size > 0
    import pandas as pd
    ratios = pd.read_csv(tmp_path / "out" / "view_overhead.csv")
    assert ratios["ratio"].round(2).max() == 1.5  # (10 + 5) / 10


def test_make_report_on_empty_results(tmp_path):
    """With no data the charts are placeholders instead of crashes."""
    db = tmp_path / "results.db"
    sqlite3.connect(db).executescript((ROOT / "schema.sql").read_text())
    files = make_report(str(db), str(tmp_path / "out"))
    assert all(Path(f).exists() for f in files)


def test_dashboard_renders_in_replay_mode(tmp_path, monkeypatch):
    """The Streamlit app renders all tabs from a tiny results.db with Ollama off."""
    from streamlit.testing.v1 import AppTest

    base = tmp_path / "tiny.sqlite"
    con = sqlite3.connect(base)
    con.executescript("CREATE TABLE t (id INTEGER PRIMARY KEY, a TEXT, b TEXT, c TEXT);"
                      "INSERT INTO t VALUES (1,'x','y','z'),(2,'p','q','r');")
    con.commit()
    con.close()
    v = build_variant(str(base), ["vsplit"], str(tmp_path / "tiny__vsplit.sqlite"))
    db = tmp_path / "results.db"
    _fake_results(db)
    con = sqlite3.connect(db)
    con.execute("INSERT INTO database VALUES ('tiny','test',?,NULL)", (str(base),))
    con.execute("INSERT INTO variant VALUES (?, 'tiny', ?, ?, 1, 'now')",
                (v["variant_id"], json.dumps(["vsplit"]), v["path"]))
    con.execute("INSERT INTO question VALUES ('1','tiny','How many rows?','',"
                "'SELECT COUNT(*) FROM t','simple')")
    con.commit()
    con.close()
    cfg = tmp_path / "config.yaml"
    cfg.write_text(json.dumps({"results_db": str(db), "llm_cache": str(tmp_path / "c.db"),
                               "models": ["m"], "engines": ["sqlite", "duckdb"]}))
    monkeypatch.setenv("VIEWSHIELD_CONFIG", str(cfg))

    at = AppTest.from_file(str(ROOT / "kashyap" / "dashboard.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Ask a question", "Experiment results",
                                          "Views & losslessness"]
    # Ask in replay mode with an empty cache -> informative message, no crash.
    picker = next(s for s in at.selectbox if s.label == "BIRD question")
    picker.select("1: How many rows?").run()
    at.button[0].click().run()
    assert not at.exception
    assert any("No cached answer" in i.value for i in at.info)
