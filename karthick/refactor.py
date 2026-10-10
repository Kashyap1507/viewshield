"""Lossless schema refactoring + external-schema views (owner: Karthick Hariharan).

``build_variant`` takes an original SQLite database (schema S), copies it, applies a
list of refactoring operators to the copy (giving the refactored base schema S'), and
finally creates one SQL VIEW for every original table that the operators replaced.
Each view has the ORIGINAL table name and column order, so the set of views plus the
untouched tables (the external schema E) looks exactly like S to any query or LLM.

Operators (all lossless by construction, verified by ``karthick/checker.py``):

* ``rename``         T(a, b)        -> abbreviated T'(a', b'); view restores names with AS
* ``vsplit``         T(pk, A, B)    -> T_core(pk, A) + T_ext(pk, B); view = JOIN USING pk
* ``junction``       T(pk, .., fk)  -> T_core(pk, ..) + T_<ref>(pk, fk) for non-NULL fk;
                                       view = T_core LEFT JOIN T_<ref>
* ``lookup_merge``   P(.., fk) + L(lk, X) -> P_wide(.., fk, X) + L_unreferenced(lk, X);
                                       views P = projection, L = DISTINCT .. UNION ..
* ``subtype_merge``  A(pk, X), B(pk, Y) (same PK name/type) -> A_all(pk, type, X, Y);
                                       views filter on type

Design notes
------------
* The current *physical* schema is tracked in a small Python model (columns, primary
  key, foreign keys). Every operator edits that model and moves the data with
  ``CREATE TABLE ... ; INSERT INTO ... SELECT ...``.
* For every original table we keep a "reconstruction query" over the current physical
  tables (``defs``). When a later operator replaces a physical table X that an
  earlier reconstruction query reads, X is substituted by X's own reconstruction query
  (using sqlglot on the parse tree, not string replacement). This is what makes chains
  such as ``[vsplit, junction]`` compose correctly.
* Foreign keys of other tables that point at a replaced table are rewritten to point at
  its replacement (or dropped when no single-key replacement exists). SQLite cannot
  ALTER a constraint, so such tables are rebuilt at the end.
* Tables that no operator touched keep their name; they need no view because they
  already are part of E.
"""

from __future__ import annotations

import copy
import json
import re
import shutil
import sqlite3
from pathlib import Path

import sqlglot
from sqlglot import exp

OPERATORS = ["rename", "vsplit", "junction", "lookup_merge", "subtype_merge"]


# ======================================================================================
# Small helpers
# ======================================================================================
def _q(name: str) -> str:
    """Quote an identifier for SQLite/DuckDB (double quotes, embedded quotes doubled)."""
    return '"' + str(name).replace('"', '""') + '"'


def _lit(value: str) -> str:
    """Render a Python string as an SQL string literal."""
    return "'" + str(value).replace("'", "''") + "'"


def read_model(con: sqlite3.Connection) -> dict:
    """Read the physical schema of a SQLite database into a plain-dict model.

    Returns ``{table: {"cols": [{"name","type","notnull"}], "pk": [col, ...],
    "fks": [{"cols": [...], "ref": table, "ref_cols": [...]}]}}`` in creation order.
    Views and SQLite's internal ``sqlite_*`` tables are ignored.
    """
    names = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
        "ORDER BY rowid")]
    # SQLite identifiers are case-insensitive; FK metadata may use a different case.
    canon = {n.lower(): n for n in names}
    model = {}
    for t in names:
        info = con.execute(f"PRAGMA table_info({_q(t)})").fetchall()
        # PRAGMA table_info rows: (cid, name, type, notnull, dflt_value, pk_index)
        cols = [{"name": r[1], "type": r[2] or "", "notnull": bool(r[3])} for r in info]
        pk = [r[1] for r in sorted((r for r in info if r[5] > 0), key=lambda r: r[5])]
        model[t] = {"cols": cols, "pk": pk, "fks": []}
    for t in names:
        # PRAGMA foreign_key_list rows: (id, seq, table, from, to, on_update, ...)
        groups: dict[int, list] = {}
        for r in con.execute(f"PRAGMA foreign_key_list({_q(t)})").fetchall():
            groups.setdefault(r[0], []).append(r)
        for _, rows in sorted(groups.items()):
            rows.sort(key=lambda r: r[1])
            ref = canon.get(str(rows[0][2]).lower())
            if ref is None:
                continue  # FK to a table that does not exist: ignore it
            ref_cols = [r[4] for r in rows]
            if any(c is None for c in ref_cols):
                ref_cols = list(model[ref]["pk"])  # "REFERENCES T" means T's primary key
            model[t]["fks"].append({"cols": [r[3] for r in rows], "ref": ref,
                                    "ref_cols": ref_cols})
    return model


def table_ddl(name: str, tdef: dict) -> str:
    """Render a CREATE TABLE statement (with PK and FK constraints) from a model entry."""
    parts = [f"{_q(c['name'])} {c['type']}".rstrip() + (" NOT NULL" if c["notnull"] else "")
             for c in tdef["cols"]]
    if tdef["pk"]:
        parts.append("PRIMARY KEY (" + ", ".join(map(_q, tdef["pk"])) + ")")
    for fk in tdef["fks"]:
        parts.append(f"FOREIGN KEY ({', '.join(map(_q, fk['cols']))}) REFERENCES "
                     f"{_q(fk['ref'])} ({', '.join(map(_q, fk['ref_cols']))})")
    return f"CREATE TABLE {_q(name)} (\n  " + ",\n  ".join(parts) + "\n)"


def _abbr_token(tok: str) -> str:
    """Abbreviate one word: keep short words, else first letter + next consonants (max 4)."""
    tok = tok.lower()
    if len(tok) <= 3:
        return tok
    rest = "".join(ch for ch in tok[1:] if ch not in "aeiou")
    return (tok[0] + rest)[:4]


def abbreviate(name: str) -> str:
    """Deterministically abbreviate an identifier, e.g. 'lineitem' -> 'lntm',
    'Free Meal Count (K-12)' -> 'fr_ml_cnt_k_12', 'publisher_id' -> 'pbls_id'.

    Words are split on any non-alphanumeric character and on lower->Upper camel-case
    boundaries; each word is abbreviated with ``_abbr_token`` and the words are joined
    with underscores. The same input always yields the same output.
    """
    words = [w for w in re.split(r"[^0-9A-Za-z]+|(?<=[a-z])(?=[A-Z])", name) if w]
    return "_".join(_abbr_token(w) for w in words)


def _cols(tdef: dict) -> list[str]:
    """Return the column names of a model entry, in order."""
    return [c["name"] for c in tdef["cols"]]


# ======================================================================================
# Build state shared by the operators
# ======================================================================================
class _State:
    """Mutable state of one ``build_variant`` call.

    Attributes:
        con:     connection to the variant database being refactored.
        orig:    model of the ORIGINAL schema (never modified).
        model:   model of the CURRENT physical schema.
        defs:    {original table: reconstruction SELECT over current physical tables,
                  or None while the original table is still physically present}.
        changes: list of change records returned to the caller.
        dirty:   physical tables whose FK constraints changed and must be rebuilt.
        used:    lower-cased names ever used, so new names never collide (including
                 original names, which the views will occupy).
    """

    def __init__(self, con: sqlite3.Connection):
        """Snapshot the original schema of ``con``."""
        self.con = con
        self.orig = read_model(con)
        self.model = copy.deepcopy(self.orig)
        self.defs = {t: None for t in self.orig}
        self.changes: list[dict] = []
        self.dirty: set[str] = set()
        self.used = {t.lower() for t in self.orig}

    # ---- naming / statistics -------------------------------------------------------
    def fresh(self, base: str) -> str:
        """Return ``base`` (or base2, base3, ...) - a table name not used before."""
        cand, i = base, 2
        while cand.lower() in self.used:
            cand, i = f"{base}{i}", i + 1
        self.used.add(cand.lower())
        return cand

    def count(self, table: str) -> int:
        """Row count of a physical table (used to pick the largest candidate)."""
        return self.con.execute(f"SELECT COUNT(*) FROM {_q(table)}").fetchone()[0]

    def pick(self, candidates: list[str], table: str | None, op: str) -> str:
        """Choose the operator's target table.

        If the caller asked for a specific ``table`` it must satisfy the precondition;
        otherwise the largest candidate wins (ties broken by name, so it is
        deterministic). Raises ValueError when no table qualifies.
        """
        if table is not None and table in candidates:
            return table
        if not candidates:
            raise ValueError(f"no table satisfies the precondition of '{op}'")
        return max(candidates, key=lambda t: (self.count(t), t))

    # ---- physical changes ----------------------------------------------------------
    def create(self, name: str, tdef: dict, select_sql: str) -> None:
        """Create physical table ``name`` and fill it with the rows of ``select_sql``."""
        self.con.execute(table_ddl(name, tdef))
        cols = ", ".join(map(_q, _cols(tdef)))
        self.con.execute(f"INSERT INTO {_q(name)} ({cols}) {select_sql}")

    def drop(self, name: str) -> None:
        """Drop a physical table that has been replaced."""
        self.con.execute(f"DROP TABLE {_q(name)}")
        self.dirty.discard(name)

    def retarget(self, old: str, new: str | None, colmap: dict | None = None) -> None:
        """Rewrite every FK that references ``old`` so it references ``new``.

        ``colmap`` maps old referenced column names to new ones (rename operator).
        If ``new`` is None the FK is dropped (no single table holds the key any more).
        Affected tables are marked dirty so ``finish`` rebuilds their DDL.
        """
        colmap = colmap or {}
        for t, tdef in self.model.items():
            kept = []
            changed = False
            for fk in tdef["fks"]:
                if fk["ref"] == old:
                    changed = True
                    if new is None:
                        continue
                    fk = {"cols": fk["cols"], "ref": new,
                          "ref_cols": [colmap.get(c, c) for c in fk["ref_cols"]]}
                kept.append(fk)
            if changed:
                tdef["fks"] = kept
                self.dirty.add(t)

    def replace(self, old: str, recon_sql: str) -> None:
        """Record that physical table ``old`` is gone and can be rebuilt by ``recon_sql``.

        * If ``old`` is itself an original table that was still physical, its view
          definition simply becomes ``recon_sql``.
        * Any existing view definition that reads ``old`` gets ``old`` replaced by
          ``(recon_sql) AS old`` in its parse tree (keeping the alias it used).
        """
        for o, d in self.defs.items():
            if d is None:
                if o == old:
                    self.defs[o] = recon_sql
                continue
            tree = sqlglot.parse_one(d, read="sqlite")
            if not any(t.name == old for t in tree.find_all(exp.Table)):
                continue

            def _sub(node):
                """sqlglot transform: swap a reference to ``old`` for a subquery."""
                if isinstance(node, exp.Table) and node.name == old:
                    alias = node.alias or old
                    return exp.Subquery(
                        this=sqlglot.parse_one(recon_sql, read="sqlite"),
                        alias=exp.TableAlias(this=exp.to_identifier(alias, quoted=True)))
                return node

            self.defs[o] = tree.transform(_sub).sql(dialect="sqlite", pretty=True)

    def finish(self) -> dict:
        """Rebuild FK-dirty tables, create the external views, return {table: sql}."""
        for t in sorted(self.dirty):
            if t not in self.model:
                continue
            tmp = self.fresh(f"__rebuild_{t}")
            self.create(tmp, self.model[t], f"SELECT {', '.join(map(_q, _cols(self.model[t])))} "
                                            f"FROM {_q(t)}")
            self.con.execute(f"DROP TABLE {_q(t)}")
            self.con.execute(f"ALTER TABLE {_q(tmp)} RENAME TO {_q(t)}")
        self.dirty.clear()

        views = {}
        for o in self.orig:  # original table order
            if self.defs[o] is None:
                continue  # untouched table: still physical, no view needed
            views[o] = f"CREATE VIEW {_q(o)} AS\n{self.defs[o]}"
            self.con.execute(views[o])
            # Fail fast if the view does not compile (wrong column, bad join...).
            self.con.execute(f"SELECT * FROM {_q(o)} LIMIT 0").fetchall()
        return views


# ======================================================================================
# Operators. Each takes the state and an optional requested table and returns one
# change record {"op", "table", "new_tables", "description"}.
# ======================================================================================
def _op_vsplit(st: _State, table: str | None) -> dict:
    """Vertical split: T(pk, A, B) -> T_core(pk, A) + T_ext(pk, B).

    Precondition: single-column primary key and at least two non-key columns. Every pk
    value is stored in BOTH halves, so the inner JOIN USING (pk) is lossless.
    """
    cands = [t for t, d in st.model.items()
             if len(d["pk"]) == 1 and len(d["cols"]) - 1 >= 2]
    t = st.pick(cands, table, "vsplit")
    d = st.model[t]
    pk = d["pk"][0]
    nonpk = [c for c in _cols(d) if c != pk]
    half = (len(nonpk) + 1) // 2
    a_cols, b_cols = set(nonpk[:half]), set(nonpk[half:])
    core, ext = st.fresh(f"{t}_core"), st.fresh(f"{t}_ext")

    # Core keeps the original column order (pk + first half); ext = pk + second half.
    core_def = {"cols": [c for c in d["cols"] if c["name"] == pk or c["name"] in a_cols],
                "pk": [pk], "fks": []}
    ext_def = {"cols": [c for c in d["cols"] if c["name"] == pk]
               + [c for c in d["cols"] if c["name"] in b_cols],
               "pk": [pk], "fks": [{"cols": [pk], "ref": core, "ref_cols": [pk]}]}
    # Each FK follows its columns; an FK whose columns end up in both halves is dropped.
    for fk in d["fks"]:
        if set(fk["cols"]) <= set(_cols(core_def)):
            core_def["fks"].append(fk)
        elif set(fk["cols"]) <= set(_cols(ext_def)):
            ext_def["fks"].append(fk)

    del st.model[t]
    st.model[core], st.model[ext] = core_def, ext_def
    st.retarget(t, core)  # tables that referenced T now reference T_core (same pk)
    st.dirty -= {core, ext}  # new tables are created with the final DDL below
    st.create(core, core_def, f"SELECT {', '.join(map(_q, _cols(core_def)))} FROM {_q(t)}")
    st.create(ext, ext_def, f"SELECT {', '.join(map(_q, _cols(ext_def)))} FROM {_q(t)}")
    st.drop(t)

    # Reconstruction: original column order, each column taken from the half holding it.
    sel = ", ".join(f'"e".{_q(c)}' if c in b_cols else f'"c".{_q(c)}' for c in _cols(d))
    st.replace(t, f'SELECT {sel}\nFROM {_q(core)} AS "c"\nJOIN {_q(ext)} AS "e" USING ({_q(pk)})')
    return {"op": "vsplit", "table": t, "new_tables": [core, ext],
            "description": (f"Table {t} was split vertically into {core} "
                            f"({', '.join(_cols(core_def))}) and {ext} "
                            f"({', '.join(_cols(ext_def))}); join them on {pk} to get the "
                            f"original {t}.")}


def _op_rename(st: _State, table: str | None) -> dict:
    """Rename: T and its columns get deterministic abbreviations; view maps them back."""
    t = st.pick(list(st.model), table, "rename")
    d = st.model[t]
    base = abbreviate(t) or "t"
    if base.lower() == t.lower():
        base += "_r"  # the abbreviation must actually change the name
    new_t = st.fresh(base)

    colmap, seen = {}, set()
    for i, c in enumerate(_cols(d)):
        cand = abbreviate(c) or f"c{i}"
        n, k = cand, 2
        while n.lower() in seen:  # keep column names unique inside the table
            n, k = f"{cand}_{k}", k + 1
        seen.add(n.lower())
        colmap[c] = n

    new_def = {"cols": [{**c, "name": colmap[c["name"]]} for c in d["cols"]],
               "pk": [colmap[c] for c in d["pk"]],
               "fks": [{"cols": [colmap[c] for c in fk["cols"]],
                        # A self-reference must follow both the table and column renames.
                        "ref": new_t if fk["ref"] == t else fk["ref"],
                        "ref_cols": [colmap[c] for c in fk["ref_cols"]] if fk["ref"] == t
                        else fk["ref_cols"]} for fk in d["fks"]]}
    del st.model[t]
    st.model[new_t] = new_def
    st.retarget(t, new_t, colmap)
    st.dirty.discard(new_t)
    src = ", ".join(_q(c) for c in _cols(d))
    st.create(new_t, new_def, f"SELECT {src} FROM {_q(t)}")
    st.drop(t)

    sel = ", ".join(f"{_q(colmap[c])} AS {_q(c)}" for c in _cols(d))
    st.replace(t, f"SELECT {sel}\nFROM {_q(new_t)}")
    pairs = ", ".join(f"{c} -> {colmap[c]}" for c in _cols(d))
    return {"op": "rename", "table": t, "new_tables": [new_t],
            "description": f"Table {t} was renamed to {new_t} and its columns were renamed "
                           f"({pairs})."}


def _op_junction(st: _State, table: str | None) -> dict:
    """Junction: move FK column fk of T(pk, ..., fk) into T_<ref>(pk, fk).

    Precondition: single-column PK and a single-column FK that is not the PK. Only rows
    with a non-NULL fk get a junction row; the LEFT JOIN restores NULLs for the rest.
    """
    def _fk(dd):
        """First single-column FK of a table that is not its primary key, or None."""
        return next((f for f in dd["fks"] if len(f["cols"]) == 1
                     and f["cols"][0] not in dd["pk"]), None)

    cands = [t for t, dd in st.model.items() if len(dd["pk"]) == 1 and _fk(dd)]
    t = st.pick(cands, table, "junction")
    d = st.model[t]
    pk, fk = d["pk"][0], _fk(d)
    fcol = fk["cols"][0]
    core, jt = st.fresh(f"{t}_core"), st.fresh(f"{t}_{fk['ref']}")

    core_def = {"cols": [c for c in d["cols"] if c["name"] != fcol], "pk": [pk],
                "fks": [f for f in d["fks"] if f is not fk]}
    pk_col = next(c for c in d["cols"] if c["name"] == pk)
    f_col = next(c for c in d["cols"] if c["name"] == fcol)
    jt_def = {"cols": [pk_col, {**f_col, "notnull": True}], "pk": [pk],
              "fks": [{"cols": [pk], "ref": core, "ref_cols": [pk]},
                      {"cols": [fcol], "ref": fk["ref"], "ref_cols": fk["ref_cols"]}]}
    del st.model[t]
    st.model[core], st.model[jt] = core_def, jt_def
    st.retarget(t, core)
    # A self-referencing FK that moved into the junction must point at T_core too.
    for f in jt_def["fks"][1:]:
        if f["ref"] == t:
            f["ref"] = core
    st.dirty -= {core, jt}
    st.create(core, core_def, f"SELECT {', '.join(map(_q, _cols(core_def)))} FROM {_q(t)}")
    st.create(jt, jt_def, f"SELECT {_q(pk)}, {_q(fcol)} FROM {_q(t)} "
                          f"WHERE {_q(fcol)} IS NOT NULL")
    st.drop(t)

    sel = ", ".join(f'"f".{_q(c)}' if c == fcol else f'"c".{_q(c)}' for c in _cols(d))
    st.replace(t, f'SELECT {sel}\nFROM {_q(core)} AS "c"\n'
                  f'LEFT JOIN {_q(jt)} AS "f" USING ({_q(pk)})')
    return {"op": "junction", "table": t, "new_tables": [core, jt],
            "description": (f"Column {fcol} of table {t} was moved into a separate table "
                            f"{jt}({pk}, {fcol}) that only has rows where {fcol} is not "
                            f"NULL; the remaining columns of {t} are in {core}; LEFT JOIN "
                            f"{core} with {jt} on {pk} to get the original {t}.")}


def _op_lookup_merge(st: _State, table: str | None) -> dict:
    """Lookup merge: fold lookup L(lk, X) into its only referencing table P as P_wide.

    Precondition on L: single-column PK, at least one other column, referenced by
    exactly one single-column FK (from P != L) and no dangling references (every
    non-NULL P.fk has a matching L row; otherwise the L view would invent rows).
    L rows that no P row references are kept in L_unreferenced so nothing is lost.
    """
    inbound: dict[str, list] = {t: [] for t in st.model}
    for p, dd in st.model.items():
        for f in dd["fks"]:
            inbound.setdefault(f["ref"], []).append((p, f))

    def _ok(l_name):
        """True if lookup ``l_name`` satisfies the operator's precondition."""
        ld = st.model[l_name]
        refs = inbound.get(l_name, [])
        if len(ld["pk"]) != 1 or len(ld["cols"]) < 2 or len(refs) != 1:
            return False
        p, f = refs[0]
        if p == l_name or len(f["cols"]) != 1 or f["ref_cols"] != ld["pk"]:
            return False
        dangling = st.con.execute(
            f"SELECT COUNT(*) FROM {_q(p)} WHERE {_q(f['cols'][0])} IS NOT NULL AND "
            f"{_q(f['cols'][0])} NOT IN (SELECT {_q(ld['pk'][0])} FROM {_q(l_name)})"
        ).fetchone()[0]
        return dangling == 0

    cands = [t for t in st.model if _ok(t)]
    lk_t = st.pick(cands, table, "lookup_merge")
    ld = st.model[lk_t]
    p, fk = inbound[lk_t][0]
    pd = st.model[p]
    lk, fcol = ld["pk"][0], fk["cols"][0]
    wide, unref = st.fresh(f"{p}_wide"), st.fresh(f"{lk_t}_unreferenced")

    # L's non-key columns are appended to P; prefix with L's name only on a clash.
    lmap, taken = {}, {c.lower() for c in _cols(pd)}
    for c in _cols(ld):
        if c == lk:
            continue
        n = c if c.lower() not in taken else f"{lk_t}_{c}"
        taken.add(n.lower())
        lmap[c] = n
    wide_def = {
        "cols": pd["cols"] + [{**c, "name": lmap[c["name"]], "notnull": False}
                              for c in ld["cols"] if c["name"] != lk],
        "pk": list(pd["pk"]),
        "fks": [f for f in pd["fks"] if f is not fk]
               + [{"cols": [lmap[c] for c in f["cols"]], "ref": f["ref"],
                   "ref_cols": f["ref_cols"]} for f in ld["fks"] if lk not in f["cols"]],
    }
    unref_def = copy.deepcopy(ld)
    del st.model[p], st.model[lk_t]
    st.model[wide], st.model[unref] = wide_def, unref_def
    st.retarget(p, wide)     # e.g. lineitem -> partsupp_wide
    st.retarget(lk_t, None)  # nothing else referenced L (precondition)
    st.dirty -= {wide, unref}

    psel = ", ".join(f'"p".{_q(c)}' for c in _cols(pd))
    lsel = ", ".join(f'"l".{_q(c)}' for c in lmap)
    st.create(wide, wide_def, f'SELECT {psel}, {lsel} FROM {_q(p)} AS "p" LEFT JOIN '
                              f'{_q(lk_t)} AS "l" ON "p".{_q(fcol)} = "l".{_q(lk)}')
    st.create(unref, unref_def,
              f"SELECT {', '.join(map(_q, _cols(ld)))} FROM {_q(lk_t)} WHERE {_q(lk)} NOT IN "
              f"(SELECT {_q(fcol)} FROM {_q(p)} WHERE {_q(fcol)} IS NOT NULL)")
    st.drop(p)
    st.drop(lk_t)

    st.replace(p, f"SELECT {', '.join(map(_q, _cols(pd)))}\nFROM {_q(wide)}")
    lrec = ", ".join(f"{_q(fcol)} AS {_q(lk)}" if c == lk else f"{_q(lmap[c])} AS {_q(c)}"
                     for c in _cols(ld))
    st.replace(lk_t, f"SELECT DISTINCT {lrec}\nFROM {_q(wide)}\nWHERE {_q(fcol)} IS NOT NULL\n"
                     f"UNION\nSELECT {', '.join(map(_q, _cols(ld)))}\nFROM {_q(unref)}")
    return {"op": "lookup_merge", "table": lk_t, "new_tables": [wide, unref],
            "description": (f"Lookup table {lk_t} was merged into {p}, giving {wide} "
                            f"(the {lk_t} columns {', '.join(lmap.values())} are stored next "
                            f"to {fcol}); {lk_t} rows not referenced by any {p} row are in "
                            f"{unref}.")}


def _op_subtype_merge(st: _State, table: str | None) -> dict:
    """Subtype merge: tables sharing the same PK domain become A_all(pk, type, ...).

    Precondition: at least two tables with a single-column PK of the same name and
    declared type and no outgoing FKs. All tables of the chosen group are merged; the
    composite key (pk, type) keeps rows from different tables apart even when their
    pk values overlap. Inbound FKs are dropped (no single-column key exists any more).
    """
    groups: dict[tuple, list] = {}
    for t, d in st.model.items():
        if len(d["pk"]) == 1 and not d["fks"] and len(d["cols"]) >= 2:
            pcol = next(c for c in d["cols"] if c["name"] == d["pk"][0])
            groups.setdefault((pcol["name"], pcol["type"].upper()), []).append(t)
    cands = [t for g in groups.values() if len(g) >= 2 for t in g]
    a = st.pick(cands, table, "subtype_merge")
    pkname = st.model[a]["pk"][0]
    members = next(g for g in groups.values() if a in g)
    # Target table first, then the others by name - deterministic column layout.
    members = [a] + sorted(m for m in members if m != a)
    allt = st.fresh(f"{a}_all")

    type_col = "type"
    all_col_names = {c.lower() for m in members for c in _cols(st.model[m])}
    while type_col.lower() in all_col_names:
        type_col = "sub" + type_col  # avoid clashing with a real column called 'type'
    pk_col = next(c for c in st.model[a]["cols"] if c["name"] == pkname)
    cols = [{**pk_col, "notnull": True}, {"name": type_col, "type": "TEXT", "notnull": True}]
    maps, taken = {}, {pkname.lower(), type_col.lower()}
    for m in members:
        maps[m] = {}
        for c in st.model[m]["cols"]:
            if c["name"] == pkname:
                continue
            n = c["name"] if c["name"].lower() not in taken else f"{m}_{c['name']}"
            taken.add(n.lower())
            maps[m][c["name"]] = n
            cols.append({**c, "name": n, "notnull": False})
    all_def = {"cols": cols, "pk": [pkname, type_col], "fks": []}
    old_defs = {m: st.model.pop(m) for m in members}
    st.model[allt] = all_def
    for m in members:
        st.retarget(m, None)
    st.con.execute(table_ddl(allt, all_def))
    for m in members:
        tgt = ", ".join([_q(pkname), _q(type_col)] + [_q(n) for n in maps[m].values()])
        src = ", ".join([_q(pkname), _lit(m)] + [_q(c) for c in maps[m]])
        st.con.execute(f"INSERT INTO {_q(allt)} ({tgt}) SELECT {src} FROM {_q(m)}")
        st.drop(m)
    for m in members:
        sel = ", ".join(_q(c) if c == pkname else f"{_q(maps[m][c])} AS {_q(c)}"
                        for c in _cols(old_defs[m]))
        st.replace(m, f"SELECT {sel}\nFROM {_q(allt)}\nWHERE {_q(type_col)} = {_lit(m)}")
    return {"op": "subtype_merge", "table": a, "new_tables": [allt],
            "description": (f"Tables {', '.join(members)} were merged into one table {allt} "
                            f"keyed by ({pkname}, {type_col}); the {type_col} column holds "
                            f"the original table name.")}


_OPS = {"rename": _op_rename, "vsplit": _op_vsplit, "junction": _op_junction,
        "lookup_merge": _op_lookup_merge, "subtype_merge": _op_subtype_merge}


# ======================================================================================
# Public API
# ======================================================================================
def build_variant(base_sqlite, ops, out_path, table=None) -> dict:
    """Copy ``base_sqlite`` to ``out_path``, apply ``ops`` in order and create the views.

    Args:
        base_sqlite: path of the original SQLite database (schema S).
        ops:         list of operator names from ``OPERATORS``, applied left to right.
        out_path:    path of the variant SQLite file to create (overwritten).
        table:       optional target table; used by every operator for which it is a
                     valid candidate at that point, otherwise the largest valid
                     candidate is chosen automatically.

    Returns the variant dict ``{"variant_id", "path", "ops", "changes", "views",
    "lossless_ok": None, "base_path", "orig_schema"}``. The same dict is saved next to
    the database as ``<out_path stem>.json`` (see ``load_variant``).

    Raises ValueError for an unknown operator or when an operator's precondition holds
    for no table; the half-built output file is removed in that case.
    """
    for op in ops:
        if op not in _OPS:
            raise ValueError(f"unknown operator {op!r}; expected one of {OPERATORS}")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    for stale in (out, out.with_suffix(".json")):
        if stale.exists():
            stale.unlink()
    shutil.copyfile(base_sqlite, out)

    con = sqlite3.connect(str(out), isolation_level=None)  # we manage the transaction
    try:
        # FK enforcement off while tables are moved around (SQLite's default anyway).
        con.execute("PRAGMA foreign_keys = OFF")
        con.execute("BEGIN")
        st = _State(con)
        for op in ops:
            st.changes.append(_OPS[op](st, table))
        views = st.finish()
        con.execute("COMMIT")
        con.execute("VACUUM")  # reclaim the space of the dropped tables
    except Exception:
        con.close()
        out.unlink(missing_ok=True)
        raise
    con.close()

    variant = {
        "variant_id": out.stem,
        "path": str(out),
        "ops": list(ops),
        "changes": st.changes,
        "views": views,
        "lossless_ok": None,
        "base_path": str(base_sqlite),
        "orig_schema": st.orig,  # used by prompts.py to render E (mode M2)
    }
    out.with_suffix(".json").write_text(json.dumps(variant, indent=2), encoding="utf-8")
    return variant


def load_variant(path) -> dict:
    """Load the variant dict saved by ``build_variant`` for the variant at ``path``."""
    return json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))


def change_note(variant) -> str:
    """Plain-English change note for prompt mode M1: one sentence per change."""
    return " ".join(c["description"] for c in variant["changes"])
