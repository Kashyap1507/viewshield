"""Safe, read-only SQL execution with timeouts (owner: Riyaz Mohammad).

LLM-generated SQL is untrusted input. Two independent defences are applied:

1. ``is_safe`` - a static check on the sqlglot parse tree: exactly one statement whose
   root is a query (SELECT / UNION / INTERSECT / EXCEPT, optionally with WITH), and no
   data-modifying, DDL or administrative node anywhere in the tree.
2. ``run_sql`` - the database is opened READ-ONLY (SQLite ``mode=ro`` URI, DuckDB
   ``read_only=True``), so even a statement that slipped through cannot write.

Every execution also has a wall-clock timeout so a runaway cross join cannot stall the
experiment: SQLite uses a progress handler that aborts the query, DuckDB is interrupted
from a timer thread.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

import sqlglot
from sqlglot import exp

# Statement types that are always rejected wherever they appear in the parse tree.
# getattr(...) keeps this working across sqlglot versions that lack some classes.
_FORBIDDEN = tuple(c for c in (
    getattr(exp, name, None) for name in (
        "Insert", "Update", "Delete", "Drop", "Create", "Alter", "Command", "Merge",
        "Pragma", "Attach", "Detach", "Transaction", "Commit", "Rollback", "Use", "Set",
        "Copy", "TruncateTable", "Analyze", "Into",
    )) if c is not None)

# Root node types that count as a read-only query.
_ALLOWED_ROOTS = tuple(c for c in (
    getattr(exp, name, None) for name in ("Select", "Union", "Intersect", "Except"))
    if c is not None)

# Functions that touch the file system or load code (SQLite / DuckDB).
_FORBIDDEN_FUNCS = {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer",
                    "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_text",
                    "read_blob", "sqlite_scan", "duckdb_secrets"}


def is_safe(sql, dialect="sqlite") -> bool:
    """Return True only if ``sql`` is exactly one read-only query.

    Rules (any violation -> False):
      * the text parses with sqlglot in ``dialect``;
      * there is exactly one non-empty statement;
      * the root is Select/Union/Intersect/Except (a WITH clause is part of the Select);
      * no Insert/Update/Delete/Drop/Create/Alter/Command (PRAGMA, ATTACH, VACUUM, ...)
        node appears anywhere in the tree, e.g. inside a CTE or subquery;
      * no file-system / extension function such as load_extension() is called.
    """
    if not sql or not str(sql).strip():
        return False
    try:
        statements = [s for s in sqlglot.parse(str(sql), read=dialect) if s is not None]
    except Exception:  # sqlglot.errors.ParseError and friends -> not provably safe
        return False
    if len(statements) != 1:
        return False
    root = statements[0]
    if not isinstance(root, _ALLOWED_ROOTS):
        return False
    for node in root.walk():
        # Older sqlglot yields (node, parent, key) tuples from walk(); newer yields nodes.
        node = node[0] if isinstance(node, tuple) else node
        if isinstance(node, _FORBIDDEN):
            return False
        if isinstance(node, (exp.Anonymous, exp.Func)):
            name = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
            if name in _FORBIDDEN_FUNCS:
                return False
    return True


def _result(status, rows=None, ms=0.0, error=None) -> dict:
    """Build the uniform result dict returned by ``run_sql``."""
    return {"status": status, "rows": rows, "ms": ms, "error": error}


def _run_sqlite(db_path, sql, timeout_s):
    """Execute on SQLite read-only; abort via progress handler after ``timeout_s``."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True, check_same_thread=False)
    deadline = time.perf_counter() + timeout_s
    timed_out = {"flag": False}

    def _progress():
        """Called every N VM instructions; a non-zero return aborts the statement."""
        if time.perf_counter() > deadline:
            timed_out["flag"] = True
            return 1
        return 0

    con.set_progress_handler(_progress, 10_000)
    t0 = time.perf_counter()
    try:
        rows = con.execute(sql).fetchall()
        return _result("OK", rows, (time.perf_counter() - t0) * 1000)
    except sqlite3.Error as e:
        ms = (time.perf_counter() - t0) * 1000
        if timed_out["flag"]:
            return _result("TIMEOUT", None, ms, f"timed out after {timeout_s}s")
        return _result("ERROR", None, ms, str(e))
    finally:
        con.close()


def _run_duckdb(db_path, sql, timeout_s):
    """Execute on DuckDB read-only; ``con.interrupt()`` from a timer after ``timeout_s``."""
    import duckdb  # local import: SQLite-only users never pay for loading DuckDB

    con = duckdb.connect(str(db_path), read_only=True)
    timed_out = {"flag": False}

    def _stop():
        """Timer callback: flag the timeout and interrupt the running query."""
        timed_out["flag"] = True
        con.interrupt()

    timer = threading.Timer(timeout_s, _stop)
    t0 = time.perf_counter()
    timer.start()
    try:
        rows = con.execute(sql).fetchall()
        return _result("OK", rows, (time.perf_counter() - t0) * 1000)
    except Exception as e:  # duckdb.Error, duckdb.InterruptException, ...
        ms = (time.perf_counter() - t0) * 1000
        if timed_out["flag"]:
            return _result("TIMEOUT", None, ms, f"timed out after {timeout_s}s")
        return _result("ERROR", None, ms, str(e))
    finally:
        timer.cancel()
        con.close()


def run_sql(db_path, sql, engine="sqlite", timeout_s=30) -> dict:
    """Run one query safely and return ``{"status", "rows", "ms", "error"}``.

    status is one of:
      * ``OK``       - rows is a list of tuples, ms the execution time in milliseconds;
      * ``REJECTED`` - ``is_safe`` refused the statement (nothing was executed);
      * ``ERROR``    - the engine raised an error (bad column, syntax, ...);
      * ``TIMEOUT``  - the query ran longer than ``timeout_s`` seconds and was aborted.
    """
    if engine not in ("sqlite", "duckdb"):
        raise ValueError(f"unknown engine {engine!r}")
    if not is_safe(sql, dialect=engine):
        return _result("REJECTED", None, 0.0, "statement is not a single read-only query")
    if engine == "sqlite":
        return _run_sqlite(db_path, sql, timeout_s)
    return _run_duckdb(db_path, sql, timeout_s)
