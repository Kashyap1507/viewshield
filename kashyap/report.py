"""Charts and CSV exports from data/results.db (owner: Kashyap Rajivbhai Patel).

``make_report`` writes into ``results/``:

* ``accuracy_by_mode.png``  grouped bars: execution accuracy of M0 / M1 / M2 per
                            refactoring operator (averaged over databases and models).
* ``view_overhead.png``     t_view / t_base per TPC-H query, one panel per variant,
                            one marker style per engine (log scale, 1x reference line).
* ``accuracy_summary.csv``  ``riyaz.evaluator.summary`` (accuracy + agreement).
* ``view_overhead.csv``     the ratios behind the second chart.
* ``runs.csv``, ``cost_runs.csv``  raw exports of the run and cost_run tables.

Colours: the course brand colours #005596 (blue) and #FECE00 (gold), plus #C8553D for
the third mode. The palette was checked with a colour-vision-deficiency validator
(all adjacent pairs dE >= 18). Gold has low contrast on white, so gold marks always get
a dark outline and every bar carries a value label - identity is never colour-alone.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: works on servers and in tests
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, GOLD, RED = "#005596", "#FECE00", "#C8553D"
INK, MUTED, GRID = "#1F2328", "#57606A", "#D8DEE4"
GOLD_EDGE = "#7A6200"  # dark outline that gives the pale gold enough contrast
MODE_COLORS = {"M0": RED, "M1": GOLD, "M2": BLUE}
MODE_LABELS = {"M0": "M0  refactored tables", "M1": "M1  tables + change note",
               "M2": "M2  ViewShield views"}
ENGINE_STYLE = {"sqlite": dict(color=BLUE, marker="o", edgecolor="white"),
                "duckdb": dict(color=GOLD, marker="D", edgecolor=GOLD_EDGE)}


def _style(ax, title, ylabel):
    """Apply the shared recessive axis styling: light grid, no top/right spines."""
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def _placeholder(path, title, message):
    """Write a chart that states why there is no data yet (keeps the file list stable)."""
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis("off")
    ax.text(0, 0.7, title, fontsize=12, color=INK, transform=ax.transAxes)
    ax.text(0, 0.4, message, fontsize=10, color=MUTED, transform=ax.transAxes)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _read(con, sql) -> pd.DataFrame:
    """Run a query on the results database; an empty frame if the table is missing."""
    try:
        return pd.read_sql_query(sql, con)
    except Exception:
        return pd.DataFrame()


def accuracy_chart(runs: pd.DataFrame, path) -> None:
    """Grouped bars: accuracy of each mode for each operator list."""
    if runs.empty:
        _placeholder(path, "Execution accuracy by prompt mode",
                     "No experiment runs yet - run `python run.py run` first.")
        return
    acc = (runs.groupby(["ops", "mode"])["correct"].mean().unstack("mode")
               .reindex(columns=[m for m in ("M0", "M1", "M2") if m in set(runs["mode"])]))
    n_ops, modes = len(acc.index), list(acc.columns)
    width = 0.8 / max(len(modes), 1)
    fig, ax = plt.subplots(figsize=(max(7, 1.6 * n_ops + 2), 4.5))
    for i, m in enumerate(modes):
        xs = [k + (i - (len(modes) - 1) / 2) * width for k in range(n_ops)]
        vals = acc[m].fillna(0).values * 100
        bars = ax.bar(xs, vals, width=width * 0.92, color=MODE_COLORS[m],
                      edgecolor=GOLD_EDGE if m == "M1" else "white", linewidth=1,
                      label=MODE_LABELS[m])
        ax.bar_label(bars, labels=[f"{v:.0f}" for v in vals], padding=2, fontsize=8,
                     color=MUTED)
    ax.set_xticks(range(n_ops))
    ax.set_xticklabels(acc.index, color=INK)
    ax.set_ylim(0, 105)
    _style(ax, "Execution accuracy by prompt mode and refactoring", "accuracy (%)")
    ax.legend(frameon=False, ncol=len(modes), loc="upper left", bbox_to_anchor=(0, -0.08))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def overhead_table(cost: pd.DataFrame) -> pd.DataFrame:
    """Pivot cost_run into one row per (variant, engine, query) with t_view / t_base."""
    if cost.empty:
        return pd.DataFrame(columns=["variant_id", "engine", "query_id", "base_ms",
                                     "view_ms", "ratio", "base_joins", "view_joins"])
    p = cost.pivot_table(index=["variant_id", "engine", "query_id"], columns="path",
                         values=["median_ms", "join_count"], aggfunc="first")
    out = pd.DataFrame({
        "base_ms": p[("median_ms", "base")] if ("median_ms", "base") in p else None,
        "view_ms": p[("median_ms", "view")] if ("median_ms", "view") in p else None,
        "base_joins": p[("join_count", "base")] if ("join_count", "base") in p else None,
        "view_joins": p[("join_count", "view")] if ("join_count", "view") in p else None,
    }).reset_index()
    out["ratio"] = out["view_ms"] / out["base_ms"]
    return out[["variant_id", "engine", "query_id", "base_ms", "view_ms", "ratio",
                "base_joins", "view_joins"]]


def overhead_chart(ratios: pd.DataFrame, path) -> None:
    """Dot plot of t_view / t_base per TPC-H query, one panel per variant."""
    data = ratios.dropna(subset=["ratio"])
    if data.empty:
        _placeholder(path, "Cost of querying through views",
                     "No profiling data yet - run `python run.py profile` first.")
        return
    variants = sorted(data["variant_id"].unique())
    fig, axes = plt.subplots(len(variants), 1, figsize=(10, 2.6 * len(variants) + 0.6),
                             squeeze=False, sharex=True)
    lo = min(0.5, data["ratio"].min() / 1.3)
    hi = max(2.0, data["ratio"].max() * 1.3)
    for ax, vid in zip(axes[:, 0], variants):
        sub = data[data["variant_id"] == vid]
        ax.axhline(1.0, color=MUTED, linewidth=1, linestyle="--", zorder=1)
        for k, (engine, st) in enumerate(ENGINE_STYLE.items()):
            e = sub[sub["engine"] == engine]
            if e.empty:
                continue
            # Small horizontal offset per engine so overlapping markers stay visible.
            ax.scatter(e["query_id"] + (k - 0.5) * 0.24, e["ratio"], s=42, c=st["color"], marker=st["marker"],
                       edgecolors=st["edgecolor"], linewidths=1, zorder=3,
                       label=f"{engine} (median {e['ratio'].median():.2f}x)")
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ax.set_yticks([t for t in (0.5, 1, 2, 5, 10, 20, 50, 100) if lo <= t <= hi])
        ax.get_yaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:g}x"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        _style(ax, vid, "t_view / t_base")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    axes[-1, 0].set_xticks(range(1, 23))
    axes[-1, 0].set_xlabel("TPC-H query", color=MUTED)
    fig.suptitle("Cost of querying through views (below 1x = faster than base tables)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_report(results_db="data/results.db", out_dir="results") -> list:
    """Render both charts and the CSV exports; returns the list of written file paths."""
    from riyaz.evaluator import summary

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(results_db)
    try:
        runs = _read(con, "SELECT r.*, v.db, v.ops FROM run r "
                          "JOIN variant v ON v.variant_id = r.variant_id")
        cost = _read(con, "SELECT * FROM cost_run")
    finally:
        con.close()
    if not runs.empty:
        import json
        runs["ops"] = runs["ops"].map(lambda s: "+".join(json.loads(s)))
        runs["correct"] = runs["correct"].fillna(0).astype(int)

    files = []
    p = out / "accuracy_by_mode.png"
    accuracy_chart(runs, p)
    files.append(str(p))

    ratios = overhead_table(cost)
    p = out / "view_overhead.png"
    overhead_chart(ratios, p)
    files.append(str(p))

    for name, df in (("accuracy_summary.csv", summary(results_db)),
                     ("view_overhead.csv", ratios),
                     ("runs.csv", runs),
                     ("cost_runs.csv", cost.drop(columns=["plan_text"], errors="ignore"))):
        p = out / name
        df.to_csv(p, index=False)
        files.append(str(p))
    return files
