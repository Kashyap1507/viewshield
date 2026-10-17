"""Tests for karthick/ (loader, refactoring operators, losslessness checker).

Run from the repository root with ``pytest -q``. TPC-H is generated at sf=0.01 (a few
seconds); a tiny hand-made "superhero-like" database covers cases TPC-H lacks: NULL
foreign keys, unreferenced lookup rows, column names with spaces and tables that share
a primary-key domain (needed by subtype_merge).
"""

import sqlite3
import sys
from pathlib import Path

import pytest

# pytest puts this test's folder on sys.path, not the repo root; add the root so that
# `from karthick.refactor import ...` works without an __init__.py or conftest.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from karthick.checker import check_lossless  # noqa: E402
from karthick.loader import load_bird_questions, make_tpch  # noqa: E402
from karthick.refactor import (OPERATORS, abbreviate, build_variant,  # noqa: E402
                               change_note, load_variant)


@pytest.fixture(scope="module")
def tpch(tmp_path_factory):
    """TPC-H sf=0.01 in a temporary folder (SQLite + DuckDB)."""
    return make_tpch(sf=0.01, out_dir=str(tmp_path_factory.mktemp("tpch")))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A tiny superhero-like SQLite database with lookups, NULL FKs and odd names."""
    path = tmp_path_factory.mktemp("tiny") / "tiny.sqlite"
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE colour (id INTEGER PRIMARY KEY, colour TEXT);
        CREATE TABLE race (id INTEGER PRIMARY KEY, race TEXT);
        CREATE TABLE publisher (id INTEGER PRIMARY KEY, publisher_name TEXT);
        CREATE TABLE superhero (
            id INTEGER PRIMARY KEY,
            superhero_name TEXT,
            "Full Name" TEXT,
            eye_colour_id INTEGER REFERENCES colour(id),
            hair_colour_id INTEGER REFERENCES colour(id),
            race_id INTEGER REFERENCES race(id),
            publisher_id INTEGER REFERENCES publisher(id),
            height_cm REAL);
        CREATE TABLE hero_power (hero_id INTEGER REFERENCES superhero(id), power TEXT);
        INSERT INTO colour VALUES (1,'Blue'),(2,'Green'),(3,'Red');
        INSERT INTO race VALUES (1,'Human'),(2,'Mutant'),(3,'Alien');
        INSERT INTO publisher VALUES (1,'Marvel'),(2,'DC'),(3,'Unused Press');
        INSERT INTO superhero VALUES
            (1,'Hulk','Bruce Banner',2,2,1,1,244.0),
            (2,'Storm','Ororo Munroe',1,NULL,2,1,180.5),
            (3,'Superman',NULL,1,3,3,2,191.0),
            (4,'Nobody',NULL,NULL,NULL,NULL,NULL,NULL);
        INSERT INTO hero_power VALUES (1,'strength'),(2,'weather'),(3,'flight'),(3,'strength');
    """)
    con.commit()
    con.close()
    return str(path)


# Every single operator on TPC-H, plus the chained variant from config.yaml.
TPCH_CASES = [["vsplit"], ["rename"], ["junction"], ["lookup_merge"], ["vsplit", "junction"]]


@pytest.mark.parametrize("ops", TPCH_CASES, ids=lambda o: "+".join(o))
def test_tpch_variants_are_lossless(tpch, tmp_path, ops):
    """Each TPC-H variant reproduces every original table exactly through its views."""
    v = build_variant(tpch["sqlite"], ops, str(tmp_path / f"v_{'+'.join(ops)}.sqlite"))
    res = check_lossless(tpch["sqlite"], v["path"])
    assert res["all_ok"], res
    assert v["views"], "at least one view must be created"
    assert len(v["changes"]) == len(ops)
    # The first operator always targets an original table, which must now be a view
    # with the original name (later operators may target intermediate tables).
    assert v["changes"][0]["table"] in v["views"]


@pytest.mark.parametrize("op", OPERATORS)
def test_every_operator_on_tiny_db(tiny, tmp_path, op):
    """All five operators (including subtype_merge) are lossless on the tiny database."""
    v = build_variant(tiny, [op], str(tmp_path / f"{op}.sqlite"))
    res = check_lossless(tiny, v["path"])
    assert res["all_ok"], res
    # The change note has one sentence per change and is reloadable from disk.
    assert change_note(load_variant(v["path"])) == change_note(v)
    assert change_note(v).endswith(".")


def test_chained_tiny_variant(tiny, tmp_path):
    """Composed operators keep views correct (views reference replaced helper tables)."""
    v = build_variant(tiny, ["rename", "vsplit", "junction"], str(tmp_path / "chain.sqlite"))
    assert check_lossless(tiny, v["path"])["all_ok"]


def test_junction_keeps_nulls_out_of_junction_table(tiny, tmp_path):
    """The junction table only stores rows whose FK is non-NULL."""
    v = build_variant(tiny, ["junction"], str(tmp_path / "j.sqlite"), table="superhero")
    jt = v["changes"][0]["new_tables"][1]
    con = sqlite3.connect(v["path"])
    n_jt = con.execute(f'SELECT COUNT(*) FROM "{jt}"').fetchone()[0]
    con.close()
    assert n_jt == 3  # superhero 4 has NULL eye_colour_id


def test_checker_detects_a_lossy_variant(tiny, tmp_path):
    """Deleting a row behind a view is reported as missing."""
    v = build_variant(tiny, ["vsplit"], str(tmp_path / "lossy.sqlite"), table="superhero")
    con = sqlite3.connect(v["path"])
    con.execute(f'DELETE FROM "{v["changes"][0]["new_tables"][1]}" WHERE id = 1')
    con.commit()
    con.close()
    res = check_lossless(tiny, v["path"])
    assert not res["all_ok"]
    assert res["tables"]["superhero"]["missing"] == 1


def test_abbreviate_is_deterministic():
    """Rename's abbreviation is stable and changes the identifier."""
    assert abbreviate("lineitem") == abbreviate("lineitem") == "lntm"
    assert abbreviate("Free Meal Count (K-12)") == "fr_ml_cnt_k_12"


def test_load_bird_questions_sampling(tmp_path):
    """Question sampling is deterministic and respects per_db."""
    import json
    items = [{"question_id": i, "db_id": "a" if i % 2 else "b", "question": f"q{i}",
              "evidence": "", "SQL": "SELECT 1", "difficulty": "simple"} for i in range(30)]
    (tmp_path / "dev.json").write_text(json.dumps(items))
    q1 = load_bird_questions(str(tmp_path), ["a", "b"], per_db=5, seed=42)
    q2 = load_bird_questions(str(tmp_path), ["a", "b"], per_db=5, seed=42)
    assert q1 == q2 and len(q1) == 10
    assert set(q1[0]) == {"q_id", "db", "question", "evidence", "gold_sql", "difficulty"}
