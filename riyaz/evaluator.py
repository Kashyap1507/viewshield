"""Experiment driver and metrics (owner: Riyaz Mohammad).

``run_experiment`` evaluates every combination

    database x variant x question x model x mode

and writes exactly one row per combination into the ``run`` table of data/results.db.
For each combination:

1. the gold SQL is executed on the ORIGINAL database (schema S) -> gold rows;
2. the prompt for the mode is built from the VARIANT database (S', S'+note, or E);
3. the LLM's SQL is executed on the VARIANT database through the safe executor;
4. ``correct`` = 1 iff both result sets match under the BIRD rule.

Existing (variant, question, model, mode) rows are skipped, so an interrupted run
resumes where it stopped; in replay mode, combinations without a cached LLM answer are
skipped (not stored), so a later live run can still fill them in.
"""

from __future__ import annotations

import json
import sqlite3

import pandas as pd
import yaml

from karthick.refactor import load_variant
from riyaz.executor import run_sql
from riyaz.llm import generate_sql, is_cached, prompt_hash
from riyaz.prompts import build_prompt, schema_text


def _norm(value):
    """Normalise one cell for comparison: floats rounded to 6 decimals (BIRD rule)."""
    if isinstance(value, float):
        return round(value, 6)
    return value


def results_match(rows_a, rows_b) -> bool:
    """True if two result sets are equal as SETS of tuples (BIRD execution accuracy).

    Row order and duplicate rows are ignored; float cells are rounded to 6 decimals so
    that e.g. 0.1 + 0.2 equals 0.3. ``None`` (failed execution) never matches.
    """
    if rows_a is None or rows_b is None:
        return False
    norm = lambda rows: {tuple(_norm(v) for v in r) for r in rows}  # noqa: E731
    return norm(rows_a) == norm(rows_b)


def ask_question(variant, question, evidence, model, mode, replay=False, gold_sql=None,
                 base_db=None, timeout_s=30, cache_path="data/llm_cache.db",
                 gold_rows=None) -> dict:
    """Generate and execute SQL for one question on one variant in one mode.

    Used by ``run_experiment``, ``run.py ask`` and the dashboard so all three behave
    identically. If ``gold_rows`` (or ``gold_sql`` + ``base_db``) is given the answer is
    graded, otherwise ``correct`` is None.

    Returns ``{"prompt", "prompt_hash", "sql", "status", "rows", "ms", "error",
    "correct"}``. status is the executor status, or ``NO_SQL`` when the model produced
    no SELECT, or ``NOT_CACHED`` in replay mode on a cache miss.
    """
    prompt = build_prompt(question, evidence, schema_text(variant["path"], mode, variant))
    out = {"prompt": prompt, "prompt_hash": prompt_hash(model, prompt), "sql": None,
           "status": None, "rows": None, "ms": 0.0, "error": None, "correct": None}
    # In replay mode distinguish "never asked" from "asked, but no SQL in the answer".
    if replay and not is_cached(model, prompt, cache_path):
        out.update(status="NOT_CACHED", error="no cached answer (replay mode)")
        return out
    sql = generate_sql(model, prompt, replay=replay, cache_path=cache_path)
    out["sql"] = sql
    if sql is None:
        out.update(status="NO_SQL", error="the model answer contained no SELECT statement")
    else:
        res = run_sql(variant["path"], sql, "sqlite", timeout_s)
        out.update(status=res["status"], rows=res["rows"], ms=res["ms"], error=res["error"])
    if gold_rows is None and gold_sql and base_db:
        g = run_sql(base_db, gold_sql, "sqlite", timeout_s)
        gold_rows = g["rows"] if g["status"] == "OK" else None
    if gold_rows is not None:
        out["correct"] = int(out["status"] == "OK" and results_match(out["rows"], gold_rows))
    return out


def run_experiment(config_path="config.yaml") -> int:
    """Run the full Text-to-SQL experiment described by ``config_path``.

    Returns the number of NEW rows written to the ``run`` table.
    Raises RuntimeError with a hint if Ollama cannot be reached in live mode.
    """
    import requests

    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    results_db = cfg.get("results_db", "data/results.db")
    cache_path = cfg.get("llm_cache", "data/llm_cache.db")
    replay, timeout_s = bool(cfg.get("replay", False)), cfg.get("timeout_s", 30)
    wanted = {f"{db}__{'+'.join(ops)}" for db in cfg["databases"] for ops in cfg["operators"]}

    con = sqlite3.connect(results_db)
    with con:
        for m in cfg["models"]:
            con.execute("INSERT OR IGNORE INTO model(name) VALUES (?)", (m,))
    variants = [r for r in con.execute(
        "SELECT v.variant_id, v.db, v.path, d.sqlite_path FROM variant v "
        "JOIN database d ON d.name = v.db ORDER BY v.variant_id") if r[0] in wanted]

    written = 0
    gold_cache: dict[str, list | None] = {}
    for vid, db, path, base_path in variants:
        variant = load_variant(path)
        questions = con.execute("SELECT q_id, text, evidence, gold_sql FROM question "
                                "WHERE db = ? ORDER BY q_id", (db,)).fetchall()
        for q_id, text, evidence, gold_sql in questions:
            # Gold rows come from the ORIGINAL database and are computed once per question.
            if q_id not in gold_cache:
                g = run_sql(base_path, gold_sql, "sqlite", timeout_s)
                gold_cache[q_id] = g["rows"] if g["status"] == "OK" else None
                if gold_cache[q_id] is None:
                    print(f"WARNING: gold SQL of question {q_id} failed ({g['error']}); skipped")
            if gold_cache[q_id] is None:
                continue
            for model in cfg["models"]:
                for mode in cfg["modes"]:
                    done = con.execute("SELECT 1 FROM run WHERE variant_id=? AND q_id=? "
                                       "AND model=? AND mode=?", (vid, q_id, model, mode)).fetchone()
                    if done:
                        continue  # resume support
                    try:
                        res = ask_question(variant, text, evidence, model, mode, replay=replay,
                                           timeout_s=timeout_s, cache_path=cache_path,
                                           gold_rows=gold_cache[q_id])
                    except requests.RequestException as exc:
                        con.close()
                        raise RuntimeError(
                            f"Cannot reach Ollama ({exc}). Start it with `ollama serve` "
                            f"or set replay: true in {config_path}.") from exc
                    if res["status"] == "NOT_CACHED":
                        continue  # replay mode: leave the gap for a later live run
                    with con:
                        con.execute(
                            "INSERT INTO run (variant_id, q_id, model, mode, prompt_hash, "
                            "gen_sql, status, correct, latency_ms) VALUES (?,?,?,?,?,?,?,?,?)",
                            (vid, q_id, model, mode, res["prompt_hash"], res["sql"],
                             res["status"], res["correct"], res["ms"]))
                    written += 1
                    print(f"{vid} q{q_id} {model} {mode}: {res['status']} "
                          f"correct={res['correct']}")
    con.close()
    return written


def summary(results_db="data/results.db") -> pd.DataFrame:
    """Accuracy per (db, ops, model, mode) plus cross-variant agreement.

    Columns: db, ops, model, mode, n, accuracy, agreement.

    * accuracy  = mean of ``correct`` (execution accuracy).
    * agreement = for the same (db, model, mode): the share of questions whose
      correctness is identical across ALL variants of that database. 1.0 means the
      refactoring choice never changed the outcome - the stability ViewShield aims for.
      It is the same value on every ops row of a (db, model, mode) group.
    """
    con = sqlite3.connect(results_db)
    try:
        df = pd.read_sql_query(
            "SELECT v.db, v.ops, r.variant_id, r.q_id, r.model, r.mode, r.correct "
            "FROM run r JOIN variant v ON v.variant_id = r.variant_id", con)
    finally:
        con.close()
    cols = ["db", "ops", "model", "mode", "n", "accuracy", "agreement"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["correct"] = df["correct"].fillna(0).astype(int)
    # ops is stored as JSON text, e.g. ["vsplit", "junction"] -> "vsplit+junction".
    df["ops"] = df["ops"].map(lambda s: "+".join(json.loads(s)))
    acc = (df.groupby(["db", "ops", "model", "mode"])["correct"]
             .agg(n="size", accuracy="mean").reset_index())
    # Agreement: per question, did all variants get the same correctness outcome?
    per_q = (df.groupby(["db", "model", "mode", "q_id"])["correct"]
               .agg(lambda s: int(s.nunique() == 1)).rename("same").reset_index())
    agr = (per_q.groupby(["db", "model", "mode"])["same"].mean()
                .rename("agreement").reset_index())
    out = acc.merge(agr, on=["db", "model", "mode"], how="left")
    return out[cols].sort_values(["db", "ops", "model", "mode"]).reset_index(drop=True)
