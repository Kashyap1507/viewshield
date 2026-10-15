"""Prompt construction for the three ViewShield modes (owner: Riyaz Mohammad).

* M0 - the model sees the refactored base tables S' (CREATE TABLE of real tables only;
       the views are hidden).
* M1 - M0 plus a plain-English change note ("-- Schema change note: ...").
* M2 - the model sees the external schema E: every original table, rendered as a
       CREATE TABLE with the original name, columns, keys and types. Since E is built
       to equal S, the M2 prompt is the same for every variant of a database.

All modes render DDL with the same function (``table_ddl``) and go through the same
``build_prompt`` template, so the ONLY difference between modes is schema content.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from karthick.refactor import change_note, read_model, table_ddl

MODES = ("M0", "M1", "M2")


def _ddl_block(model: dict) -> str:
    """Render a whole schema model as CREATE TABLE statements separated by blank lines."""
    return "\n\n".join(table_ddl(t, d) + ";" for t, d in model.items())


def schema_text(db_path, mode, variant) -> str:
    """Return the schema part of the prompt for ``mode`` on the variant at ``db_path``.

    ``variant`` is the dict from ``build_variant``/``load_variant`` (may be None when
    prompting on an unrefactored database - then all modes show the real tables).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode == "M2":
        if variant and variant.get("orig_schema"):
            # E == S: the original tables with their original keys. Untouched tables are
            # included too, using their ORIGINAL FKs (rebuilt tables may now point at
            # S' tables, which must not leak into the M2 prompt).
            return _ddl_block(variant["orig_schema"])
        return _external_from_db(db_path)

    # M0 / M1: real tables of the variant only (read_model ignores views).
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        text = _ddl_block(read_model(con))
    finally:
        con.close()
    if mode == "M1" and variant and variant.get("changes"):
        text += "\n\n-- Schema change note: " + change_note(variant)
    return text


def _external_from_db(db_path) -> str:
    """Fallback for M2 without variant metadata: render views (and the tables they do
    not shadow) as CREATE TABLE using PRAGMA table_info. Keys are unknown here."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        model = read_model(con)
        views = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='view' ORDER BY name")]
        for v in views:
            info = con.execute(f'PRAGMA table_info("{v}")').fetchall()
            model[v] = {"cols": [{"name": r[1], "type": r[2] or "", "notnull": False}
                                 for r in info], "pk": [], "fks": []}
        return _ddl_block(model)
    finally:
        con.close()


def build_prompt(question, evidence, schema, dialect="sqlite") -> str:
    """Assemble the prompt; the template is identical for M0, M1 and M2.

    Layout: schema DDL, optional BIRD evidence (external knowledge), the question and
    a one-line output instruction.
    """
    engine = {"sqlite": "SQLite", "duckdb": "DuckDB"}.get(dialect, dialect)
    parts = [f"-- {engine} database schema:", schema, ""]
    if evidence and str(evidence).strip():
        parts.append(f"-- External knowledge: {str(evidence).strip()}")
    parts.append(f"Question: {question}")
    parts.append(f"Return only one {engine} SELECT statement.")
    return "\n".join(parts)
