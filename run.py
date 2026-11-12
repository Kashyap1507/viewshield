"""ViewShield command-line entry point (COMP 8157 Advanced Database Topics, Team 6).

Run every command from the repository root, in this order for a full pipeline:

    python run.py init       # create data/results.db from schema.sql
    python run.py load       # generate TPC-H, copy BIRD databases, sample questions
    python run.py refactor   # build every refactoring variant + its external views
    python run.py check      # verify each variant's views are lossless
    python run.py run        # Text-to-SQL experiment (needs Ollama unless replay: true)
    python run.py profile    # base-table vs. view execution cost on TPC-H
    python run.py report     # charts + CSV exports in results/
    python run.py ask --db superhero --ops vsplit --question "How many heroes are there?"

Each sub-command imports its module lazily, inside the handler, so that e.g.
`python run.py init` works even before the heavier dependencies are installed and so
that each team member's folder can be developed independently.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

# The repository root is the folder that contains this file. All relative paths in
# config.yaml are resolved against the current working directory, which must be the root.
ROOT = Path(__file__).resolve().parent


# --------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------
def load_config(path: str) -> dict:
    """Read the YAML configuration file and return it as a plain dict.

    Missing optional keys are filled with defaults so older config files keep working.
    """
    import yaml  # imported here so `--help` works without PyYAML installed

    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    # Defaults for the runtime-location keys (not all configs will list them).
    cfg.setdefault("data_dir", "data")
    cfg.setdefault("results_db", str(Path(cfg["data_dir"]) / "results.db"))
    cfg.setdefault("results_dir", "results")
    return cfg


def connect_results(cfg: dict) -> sqlite3.Connection:
    """Open (and if needed create) the results database described by schema.sql.

    Running the schema every time is cheap and idempotent because every statement in
    schema.sql uses CREATE TABLE IF NOT EXISTS.
    """
    Path(cfg["results_db"]).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(cfg["results_db"])
    con.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
    return con


def tpch_name(sf) -> str:
    """Return the database name used for a TPC-H scale factor, e.g. 1 -> 'tpch_sf1'."""
    # `:g` drops a trailing ".0" so sf=1 and sf=1.0 map to the same name.
    return f"tpch_sf{float(sf):g}"


def variant_id_for(db: str, ops: list[str]) -> str:
    """Build the canonical variant id, e.g. ('superhero', ['vsplit','junction'])."""
    return f"{db}__{'+'.join(ops)}"


def variant_is_fresh(out_path: str, base_path: str) -> bool:
    """True if a previously built variant can be reused instead of rebuilt.

    The variant's SQLite file and its JSON metadata (written last by build_variant)
    must both exist and be newer than the original database. build_variant deletes
    both files before it starts and removes the SQLite file on failure, so a
    half-built variant never passes this test.
    """
    db, meta, base = Path(out_path), Path(out_path).with_suffix(".json"), Path(base_path)
    if not (db.exists() and meta.exists() and base.exists()):
        return False
    return min(db.stat().st_mtime, meta.stat().st_mtime) >= base.stat().st_mtime


# --------------------------------------------------------------------------------------
# Sub-command handlers
# --------------------------------------------------------------------------------------
def cmd_init(args, cfg):
    """Create data/results.db with every table and register the configured models."""
    con = connect_results(cfg)
    with con:
        for m in cfg.get("models", []):
            con.execute("INSERT OR IGNORE INTO model(name) VALUES (?)", (m,))
    con.close()
    print(f"Initialised {cfg['results_db']}")


def cmd_load(args, cfg):
    """Generate TPC-H databases and copy the configured BIRD databases + questions."""
    from karthick.loader import load_bird_db, load_bird_questions, make_tpch

    con = connect_results(cfg)
    data_dir = cfg["data_dir"]

    # 1) TPC-H: one SQLite + one DuckDB file per scale factor (used for profiling).
    for sf in cfg.get("tpch_sf", []):
        paths = make_tpch(sf=sf, out_dir=data_dir)
        with con:
            con.execute(
                "INSERT OR REPLACE INTO database VALUES (?,?,?,?)",
                (tpch_name(sf), "tpch", paths["sqlite"], paths["duckdb"]),
            )
        print(f"TPC-H sf={sf}: {paths}")

    # 2) BIRD: only if the dev set has been downloaded (see README). Skipping it keeps
    #    the profiling half of the project runnable without the 1 GB BIRD download.
    bird_dir = Path(cfg["bird_dir"])
    if not (bird_dir / "dev.json").exists():
        print(f"WARNING: {bird_dir}/dev.json not found - skipping BIRD databases.")
        con.close()
        return
    loaded = []
    for name in cfg.get("databases", []):
        # Reuses existing copies unless --force (see load_bird_db).
        paths = load_bird_db(name, str(bird_dir), out_dir=data_dir, force=args.force)
        with con:
            con.execute(
                "INSERT OR REPLACE INTO database VALUES (?,?,?,?)",
                (name, "bird", paths["sqlite"], paths["duckdb"]),
            )
        loaded.append(name)
        print(f"BIRD {name}: {paths}")

    # 3) Deterministic question sample per database.
    qs = load_bird_questions(
        str(bird_dir), loaded, per_db=cfg.get("questions_per_db", 20), seed=cfg.get("seed", 42)
    )
    with con:
        con.executemany(
            "INSERT OR REPLACE INTO question VALUES (?,?,?,?,?,?)",
            [(q["q_id"], q["db"], q["question"], q["evidence"], q["gold_sql"], q["difficulty"])
             for q in qs],
        )
    print(f"Loaded {len(qs)} questions")
    con.close()


def cmd_refactor(args, cfg):
    """Build one refactored variant per (database, operator list) and store its views.

    Variants that are already built (same ops, files newer than the original database)
    are skipped, because rebuilding a 1.3 GB TPC-H copy is slow and would also force
    the profiler to rebuild its DuckDB copies. ``--force`` rebuilds everything.
    """
    from karthick.refactor import build_variant

    con = connect_results(cfg)
    dbs = con.execute("SELECT name, sqlite_path FROM database ORDER BY name").fetchall()
    if not dbs:
        print("No databases registered - run `python run.py load` first.")
    for db, base_path in dbs:
        for ops in cfg.get("operators", []):
            vid = variant_id_for(db, ops)
            out_path = str(Path(cfg["data_dir"]) / f"{vid}.sqlite")
            known = con.execute("SELECT ops FROM variant WHERE variant_id = ?",
                                (vid,)).fetchone()
            if (not args.force and known and json.loads(known[0]) == list(ops)
                    and variant_is_fresh(out_path, base_path)):
                print(f"SKIP {vid}: already built (use --force to rebuild)")
                continue
            try:
                variant = build_variant(base_path, ops, out_path)
            except ValueError as exc:
                # An operator's precondition can legitimately fail on some schemas
                # (e.g. no lookup table to merge); record nothing and move on.
                print(f"SKIP {vid}: {exc}")
                continue
            with con:
                con.execute("DELETE FROM view_def WHERE variant_id = ?", (vid,))
                # Timings measured on the old file are stale now; the profiler's resume
                # logic would otherwise keep them.
                con.execute("DELETE FROM cost_run WHERE variant_id = ?", (vid,))
                con.execute(
                    "INSERT OR REPLACE INTO variant VALUES (?,?,?,?,?,?)",
                    (vid, db, json.dumps(ops), variant["path"], None,
                     datetime.now(timezone.utc).isoformat(timespec="seconds")),
                )
                con.executemany(
                    "INSERT INTO view_def VALUES (?,?,?)",
                    [(vid, t, sql) for t, sql in variant["views"].items()],
                )
            print(f"Built {vid}: " + "; ".join(c["description"] for c in variant["changes"]))
    con.close()


def cmd_check(args, cfg):
    """Run the losslessness checker on every variant and store the verdict.

    Variants that already have a verdict are skipped (``refactor`` resets the verdict to
    NULL whenever it rebuilds a variant); ``--force`` re-checks all of them.
    """
    from karthick.checker import check_lossless

    con = connect_results(cfg)
    rows = con.execute(
        "SELECT v.variant_id, d.sqlite_path, v.path, v.lossless_ok FROM variant v "
        "JOIN database d ON d.name = v.db ORDER BY v.variant_id"
    ).fetchall()
    failures = 0
    for vid, base_path, var_path, verdict in rows:
        if verdict is not None and not args.force:
            # A stored failure still counts, so the exit code stays meaningful.
            failures += not verdict
            print(f"{'OK  ' if verdict else 'FAIL'} {vid} (already checked; --force to redo)")
            continue
        res = check_lossless(base_path, var_path)
        with con:
            con.execute("UPDATE variant SET lossless_ok = ? WHERE variant_id = ?",
                        (int(res["all_ok"]), vid))
        failures += not res["all_ok"]
        print(f"{'OK  ' if res['all_ok'] else 'FAIL'} {vid}")
        # Print the offending tables only, to keep the output readable.
        for t, r in res["tables"].items():
            if not r["ok"]:
                print(f"     {t}: missing={r['missing']} extra={r['extra']} "
                      f"rows_base={r['rows_base']} rows_view={r['rows_view']}")
    con.close()
    # A non-zero exit code lets scripts / CI notice a lossy variant.
    if failures:
        sys.exit(1)


def cmd_ask(args, cfg):
    """Answer one ad-hoc question on one variant in all three prompt modes."""
    from karthick.refactor import load_variant
    from riyaz.evaluator import ask_question

    con = connect_results(cfg)
    vid = variant_id_for(args.db, args.ops.split("+"))
    row = con.execute(
        "SELECT v.path, d.sqlite_path FROM variant v JOIN database d ON d.name = v.db "
        "WHERE v.variant_id = ?", (vid,)
    ).fetchone()
    con.close()
    if row is None:
        sys.exit(f"Unknown variant {vid} - run `python run.py refactor` first.")
    variant = load_variant(row[0])
    model = args.model or cfg["models"][0]
    for mode in cfg.get("modes", ["M0", "M1", "M2"]):
        res = ask_question(
            variant, args.question, args.evidence, model, mode,
            replay=args.replay or cfg.get("replay", False),
            gold_sql=args.gold, base_db=row[1], timeout_s=cfg.get("timeout_s", 30),
        )
        print(f"\n=== {mode} ===\n{res['sql']}\nstatus={res['status']} "
              f"correct={res['correct']} ms={res['ms']:.1f}")
        for r in (res["rows"] or [])[:10]:
            print("  ", r)


def cmd_run(args, cfg):
    """Run the full Text-to-SQL experiment (resumable)."""
    from riyaz.evaluator import run_experiment, summary

    n = run_experiment(args.config)
    print(f"Wrote {n} new run rows")
    print(summary(cfg["results_db"]).to_string(index=False))


def cmd_profile(args, cfg):
    """Profile all 22 TPC-H queries on base tables vs. views for every TPC-H variant."""
    from karthick.refactor import load_variant
    from kashyap.profiler import profile_variant, tpch_queries

    con = connect_results(cfg)
    rows = con.execute(
        "SELECT v.variant_id, v.path, d.sqlite_path, d.duckdb_path FROM variant v "
        "JOIN database d ON d.name = v.db WHERE d.source = 'tpch' ORDER BY v.variant_id"
    ).fetchall()
    con.close()
    queries = tpch_queries()
    for vid, var_path, base_sqlite, base_duck in rows:
        n = profile_variant(
            {"sqlite": base_sqlite, "duckdb": base_duck}, load_variant(var_path), queries,
            cfg.get("engines", ["sqlite", "duckdb"]),
            results_db=cfg["results_db"], timeout_s=cfg.get("timeout_s", 30),
            force=args.force,  # default: resume, only measure missing cost_run rows
        )
        print(f"Profiled {vid}: {n} cost_run rows")


def cmd_report(args, cfg):
    """Render charts and CSV exports from data/results.db."""
    from kashyap.report import make_report

    for f in make_report(cfg["results_db"], cfg["results_dir"]):
        print("wrote", f)


# --------------------------------------------------------------------------------------
# Argument parsing
# --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    """Create the argparse parser with one sub-command per pipeline stage."""
    p = argparse.ArgumentParser(description="ViewShield research prototype (Team 6)")
    p.add_argument("--config", default="config.yaml", help="path to config.yaml")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="create data/results.db").set_defaults(func=cmd_init)
    # These four stages skip work that is already done; --force redoes it.
    for name, helptext, func in (
            ("load", "generate TPC-H and copy BIRD", cmd_load),
            ("refactor", "build variants + views", cmd_refactor),
            ("check", "verify losslessness", cmd_check),
            ("profile", "profile view overhead", cmd_profile)):
        sp = sub.add_parser(name, help=helptext)
        sp.add_argument("--force", action="store_true",
                        help="redo the work even if results already exist")
        sp.set_defaults(func=func)
    sub.add_parser("run", help="run the LLM experiment").set_defaults(func=cmd_run)
    sub.add_parser("report", help="charts + CSV exports").set_defaults(func=cmd_report)

    ask = sub.add_parser("ask", help="ask one question in all three modes")
    ask.add_argument("--db", required=True, help="database name, e.g. superhero")
    ask.add_argument("--ops", default="vsplit", help="operators joined by '+', e.g. vsplit+junction")
    ask.add_argument("--question", required=True)
    ask.add_argument("--evidence", default="", help="optional BIRD-style hint")
    ask.add_argument("--gold", default=None, help="optional gold SQL to grade the answer")
    ask.add_argument("--model", default=None, help="defaults to the first model in config")
    ask.add_argument("--replay", action="store_true", help="use cached answers only")
    ask.set_defaults(func=cmd_ask)
    return p


def main(argv=None):
    """Parse the command line and dispatch to the chosen sub-command handler."""
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    args.func(args, cfg)


if __name__ == "__main__":
    main()
