"""Tests for riyaz/ (executor safety + timeouts, LLM cache, prompts, evaluator).

The LLM is never contacted: ``requests.post`` is replaced by a mock that returns a
canned Ollama response. Run from the repository root with ``pytest -q``.
"""

import json
import sqlite3
import sys
from pathlib import Path
from unittest import mock

import pytest

# Put the repo root on sys.path so cross-folder imports work (no conftest.py allowed).
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from karthick.refactor import build_variant  # noqa: E402
from riyaz import llm  # noqa: E402
from riyaz.evaluator import results_match, run_experiment, summary  # noqa: E402
from riyaz.executor import is_safe, run_sql  # noqa: E402
from riyaz.prompts import build_prompt, schema_text  # noqa: E402


@pytest.fixture()
def tiny_db(tmp_path):
    """A small SQLite database with one parent and one child table."""
    p = tmp_path / "tiny.sqlite"
    con = sqlite3.connect(p)
    con.executescript("""
        CREATE TABLE team (id INTEGER PRIMARY KEY, name TEXT, city TEXT, founded INTEGER);
        CREATE TABLE player (id INTEGER PRIMARY KEY, name TEXT, team_id INTEGER
                             REFERENCES team(id), salary REAL);
        INSERT INTO team VALUES (1,'Lions','Windsor',1990),(2,'Hawks','Detroit',2001);
        INSERT INTO player VALUES (1,'Ann',1,10.5),(2,'Bob',1,20.25),(3,'Cy',2,30.0),
                                  (4,'Di',NULL,5.0);
    """)
    con.commit()
    con.close()
    return str(p)


HARMFUL = [
    "DROP TABLE team",
    "DELETE FROM team",
    "UPDATE team SET name = 'x'",
    "INSERT INTO team VALUES (3, 'x', 'y', 1)",
    "CREATE TABLE evil (a INT)",
    "ALTER TABLE team ADD COLUMN x INT",
    "PRAGMA writable_schema = 1",
    "ATTACH DATABASE 'other.db' AS o",
    "SELECT * FROM team; DROP TABLE team",
    "SELECT load_extension('evil.so')",
]


@pytest.mark.parametrize("sql", HARMFUL)
def test_harmful_statements_rejected(tiny_db, sql):
    """All 10 harmful statements fail is_safe and are never executed."""
    assert not is_safe(sql)
    assert run_sql(tiny_db, sql)["status"] == "REJECTED"
    # The data is untouched.
    assert run_sql(tiny_db, "SELECT COUNT(*) FROM team")["rows"] == [(2,)]


def test_safe_queries_accepted(tiny_db):
    """SELECT, WITH and set operations are accepted and run."""
    assert is_safe("WITH t AS (SELECT 1 AS a) SELECT a FROM t")
    assert is_safe("SELECT 1 UNION SELECT 2")
    assert is_safe("SELECT name FROM team WHERE name GLOB 'L*'")
    res = run_sql(tiny_db, "SELECT name FROM team ORDER BY id")
    assert res["status"] == "OK" and res["rows"] == [("Lions",), ("Hawks",)]
    assert run_sql(tiny_db, "SELECT nope FROM team")["status"] == "ERROR"


SLOW_SQLITE = ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c "
               "WHERE x < 1000000000) SELECT COUNT(*) FROM c")


def test_slow_query_times_out_sqlite(tiny_db):
    """A billion-row recursive CTE is aborted by the progress-handler timeout."""
    res = run_sql(tiny_db, SLOW_SQLITE, timeout_s=1)
    assert res["status"] == "TIMEOUT"
    assert res["ms"] < 5000


def test_slow_query_times_out_duckdb(tmp_path):
    """A huge cross join on DuckDB is interrupted from the timer thread."""
    import duckdb
    path = str(tmp_path / "t.duckdb")
    duckdb.connect(path).close()
    sql = "SELECT SUM(a.range * b.range) FROM range(1000000) a, range(1000000) b"
    res = run_sql(path, sql, engine="duckdb", timeout_s=1)
    assert res["status"] == "TIMEOUT"


def _fake_response(text):
    """Build a mock ``requests.Response`` whose JSON looks like Ollama's."""
    r = mock.Mock()
    r.json.return_value = {"response": text}
    r.raise_for_status.return_value = None
    return r


def test_cache_causes_only_one_model_call(tmp_path):
    """The second identical request is answered from the cache."""
    cache = str(tmp_path / "cache.db")
    answer = "Here you go:\n```sql\nSELECT name FROM team;\n```\nThis lists teams."
    with mock.patch("riyaz.llm.requests.post", return_value=_fake_response(answer)) as post:
        a = llm.generate_sql("m", "prompt", cache_path=cache)
        b = llm.generate_sql("m", "prompt", cache_path=cache)
    assert post.call_count == 1
    assert a == b == "SELECT name FROM team"
    # The request body follows the contract.
    body = post.call_args.kwargs["json"]
    assert body["stream"] is False and body["options"] == {"temperature": 0, "seed": 42}


def test_replay_never_calls_model(tmp_path):
    """Replay mode returns None on a cache miss without any HTTP request."""
    with mock.patch("riyaz.llm.requests.post") as post:
        assert llm.generate_sql("m", "new prompt", replay=True,
                                cache_path=str(tmp_path / "c.db")) is None
    post.assert_not_called()


def test_extract_sql_variants():
    """SQL is extracted from fences, prose prefixes and trailing explanations."""
    assert llm.extract_sql("SELECT 1; SELECT 2;") == "SELECT 1"
    assert llm.extract_sql("Sure! SELECT a FROM t WHERE b = ';'") == "SELECT a FROM t WHERE b = ';'"
    assert llm.extract_sql("SELECT a\nFROM t\n\nThis query returns a.") == "SELECT a\nFROM t"
    assert llm.extract_sql("I cannot answer that.") is None


def test_results_match_ignores_row_order():
    """Row order is irrelevant and floats are compared at 6 decimals."""
    assert results_match([(1, "a"), (2, "b")], [(2, "b"), (1, "a")])
    assert results_match([(0.1 + 0.2,)], [(0.3,)])
    assert not results_match([(1,)], [(2,)])
    assert not results_match(None, [(1,)])


def test_prompt_modes(tiny_db, tmp_path):
    """M0 shows S' tables only, M1 adds the note, M2 shows the original tables."""
    v = build_variant(tiny_db, ["vsplit"], str(tmp_path / "v.sqlite"), table="team")
    m0 = schema_text(v["path"], "M0", v)
    m1 = schema_text(v["path"], "M1", v)
    m2 = schema_text(v["path"], "M2", v)
    assert '"team_core"' in m0 and 'CREATE TABLE "team" ' not in m0
    assert m1.startswith(m0) and "-- Schema change note:" in m1
    assert 'CREATE TABLE "team" ' in m2 and "team_core" not in m2
    p = build_prompt("How many teams?", "", m2)
    assert p.endswith("Question: How many teams?\nReturn only one SQLite SELECT statement.")


def test_run_experiment_resumes(tiny_db, tmp_path):
    """run_experiment writes one row per combination and skips them on a rerun."""
    results = tmp_path / "results.db"
    con = sqlite3.connect(results)
    con.executescript((ROOT / "schema.sql").read_text())
    v = build_variant(tiny_db, ["vsplit"], str(tmp_path / "tiny__vsplit.sqlite"), table="team")
    con.execute("INSERT INTO database VALUES ('tiny','test',?,NULL)", (tiny_db,))
    con.execute("INSERT INTO variant VALUES (?, 'tiny', ?, ?, 1, 'now')",
                (v["variant_id"], json.dumps(["vsplit"]), v["path"]))
    con.execute("INSERT INTO question VALUES ('1','tiny','How many teams?','',"
                "'SELECT COUNT(*) FROM team','simple')")
    con.commit()
    con.close()
    cfg = {"databases": ["tiny"], "operators": [["vsplit"]], "models": ["m"],
           "modes": ["M0", "M1", "M2"], "timeout_s": 5, "replay": False,
           "results_db": str(results), "llm_cache": str(tmp_path / "cache.db")}
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(json.dumps(cfg))  # JSON is valid YAML
    with mock.patch("riyaz.llm.requests.post",
                    return_value=_fake_response("SELECT COUNT(*) FROM team")):
        assert run_experiment(str(cfg_path)) == 3
        assert run_experiment(str(cfg_path)) == 0  # resumed: nothing new
    df = summary(str(results))
    assert list(df["mode"]) == ["M0", "M1", "M2"]
    assert (df["accuracy"] == 1.0).all()
