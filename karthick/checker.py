"""Losslessness checker (owner: Karthick Hariharan).

A refactoring is *lossless* if every original table can be reconstructed exactly from
the refactored database. ViewShield's claim is stronger: the reconstruction is the view
with the original name, so ``SELECT * FROM T`` on the variant must return exactly the
rows of ``T`` in the original database.

For each original table T we open the variant read-only, ATTACH the original database
read-only as ``base`` and compute

* missing = |base.T  EXCEPT  main.T|   rows lost by the refactoring
* extra   = |main.T  EXCEPT  base.T|   rows invented by the refactoring
* rows_base, rows_view                  plain counts (EXCEPT is set-based and would not
                                        notice a duplicated row on its own)

T passes when missing = extra = 0 and the counts are equal. ``main.T`` resolves to the
view when T was replaced, and to the untouched table otherwise.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path


def _q(name: str) -> str:
    """Quote an SQL identifier with double quotes."""
    return '"' + name.replace('"', '""') + '"'


def _ro_uri(path) -> str:
    """Build a read-only SQLite URI for ``path`` (absolute, so ATTACH resolves it)."""
    return f"file:{Path(path).resolve()}?mode=ro"


def check_lossless(base_sqlite, variant_sqlite) -> dict:
    """Compare every original table with its counterpart (view or table) in the variant.

    Returns ``{"tables": {t: {"missing", "extra", "rows_base", "rows_view", "ok"}},
    "all_ok": bool}``. A table that cannot be queried in the variant at all (for
    example a missing view) is reported with ``rows_view = None`` and ``ok = False``.
    """
    con = sqlite3.connect(_ro_uri(variant_sqlite), uri=True)
    try:
        con.execute("ATTACH DATABASE ? AS base", (_ro_uri(base_sqlite),))
        tables = [r[0] for r in con.execute(
            "SELECT name FROM base.sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        result = {}
        for t in tables:
            b, v = f"base.{_q(t)}", f"main.{_q(t)}"
            try:
                rows_base = con.execute(f"SELECT COUNT(*) FROM {b}").fetchone()[0]
                rows_view = con.execute(f"SELECT COUNT(*) FROM {v}").fetchone()[0]
                # Two-way set difference; both sides use SELECT * so the original
                # column ORDER is part of the check as well.
                missing = con.execute(
                    f"SELECT COUNT(*) FROM (SELECT * FROM {b} EXCEPT SELECT * FROM {v})"
                ).fetchone()[0]
                extra = con.execute(
                    f"SELECT COUNT(*) FROM (SELECT * FROM {v} EXCEPT SELECT * FROM {b})"
                ).fetchone()[0]
                # EXCEPT compares by position only, so also require identical names.
                names_b = [d[0] for d in con.execute(f"SELECT * FROM {b} LIMIT 0").description]
                names_v = [d[0] for d in con.execute(f"SELECT * FROM {v} LIMIT 0").description]
            except sqlite3.Error:
                # View missing or with a different number of columns.
                result[t] = {"missing": None, "extra": None, "rows_base": None,
                             "rows_view": None, "ok": False}
                continue
            result[t] = {"missing": missing, "extra": extra, "rows_base": rows_base,
                         "rows_view": rows_view,
                         "ok": (missing == 0 and extra == 0 and rows_base == rows_view
                                and names_b == names_v)}
    finally:
        con.close()
    return {"tables": result, "all_ok": bool(result) and all(r["ok"] for r in result.values())}
