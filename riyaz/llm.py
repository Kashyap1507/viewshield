"""Local LLM client with a persistent response cache (owner: Riyaz Mohammad).

Text-to-SQL generation goes through Ollama's REST API. Determinism and repeatability
matter for a research prototype, so:

* decoding uses ``temperature=0`` and a fixed ``seed=42``;
* every raw response is stored in a SQLite cache keyed by ``sha256(model + prompt)``;
  the cache is always consulted first, so re-running an experiment never re-queries;
* ``replay=True`` answers ONLY from the cache (returns None on a miss) - this is what
  lets the dashboard and the report work with Ollama switched off.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import requests
import sqlglot

OLLAMA_URL = "http://localhost:11434/api/generate"
REQUEST_TIMEOUT_S = 600  # first call loads the model into memory, which can be slow


def prompt_hash(model: str, prompt: str) -> str:
    """Cache key: hex sha256 of the model tag concatenated with the full prompt."""
    return hashlib.sha256((model + prompt).encode("utf-8")).hexdigest()


def _cache(cache_path) -> sqlite3.Connection:
    """Open the cache database, creating the llm_cache table (same as schema.sql)."""
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(cache_path))
    con.execute("""CREATE TABLE IF NOT EXISTS llm_cache (
                       prompt_hash TEXT PRIMARY KEY, model TEXT NOT NULL,
                       response TEXT, created_at TEXT NOT NULL)""")
    return con


def is_cached(model, prompt, cache_path="data/llm_cache.db") -> bool:
    """True if an answer for (model, prompt) is already in the cache (no model call)."""
    con = _cache(cache_path)
    try:
        return con.execute("SELECT 1 FROM llm_cache WHERE prompt_hash = ?",
                           (prompt_hash(model, prompt),)).fetchone() is not None
    finally:
        con.close()


def _first_statement(text: str) -> str:
    """Cut ``text`` at the first semicolon that is not inside a quoted string."""
    quote = None
    for i, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = None
        elif ch in ("'", '"', "`"):
            quote = ch
        elif ch == ";":
            return text[:i]
    return text


def extract_sql(text) -> str | None:
    """Pull the first SQL statement out of a free-form LLM answer.

    1. If the answer contains a fenced code block (```sql ... ``` or ``` ... ```), use
       the first block's content; otherwise use the whole answer.
    2. Start at the first SELECT or WITH keyword (drops leading prose like "Here is").
    3. Stop at the first top-level semicolon.
    4. If no semicolon ended the statement, trailing prose may follow; drop trailing
       paragraphs until sqlglot can parse what is left (or one paragraph remains).
    Returns None when no SELECT/WITH is found.
    """
    if not text:
        return None
    fence = re.search(r"```[ \t]*(?:sql|sqlite|duckdb)?[ \t]*\n?(.*?)```", text, re.S | re.I)
    body = fence.group(1) if fence else text
    start = re.search(r"\b(WITH|SELECT)\b", body, re.I)
    if not start:
        return None
    body = body[start.start():]
    stmt = _first_statement(body)
    if stmt == body:  # no semicolon: maybe "SELECT ...\n\nThis query counts ..."
        paras = re.split(r"\n\s*\n", stmt)
        while len(paras) > 1:
            try:
                sqlglot.parse_one("\n\n".join(paras), read="sqlite")
                break
            except Exception:
                paras.pop()
        stmt = "\n\n".join(paras)
    stmt = stmt.strip()
    return stmt or None


def generate_sql(model, prompt, replay=False, cache_path="data/llm_cache.db") -> str | None:
    """Return the SQL that ``model`` generates for ``prompt`` (cached, deterministic).

    * Cache hit -> the stored response is parsed again (no model call).
    * Cache miss and ``replay`` -> None (the model is never contacted).
    * Cache miss otherwise -> POST to Ollama ``/api/generate`` with
      ``{"model", "prompt", "stream": false, "options": {"temperature": 0, "seed": 42}}``,
      store the raw response, and return the extracted SQL (None if there is none).

    Network errors (e.g. Ollama not running) propagate as ``requests`` exceptions so
    callers can decide whether to abort or report.
    """
    key = prompt_hash(model, prompt)
    con = _cache(cache_path)
    try:
        row = con.execute("SELECT response FROM llm_cache WHERE prompt_hash = ?",
                          (key,)).fetchone()
        if row is not None:
            return extract_sql(row[0])
        if replay:
            return None
        resp = requests.post(OLLAMA_URL, json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0, "seed": 42},
        }, timeout=REQUEST_TIMEOUT_S)
        resp.raise_for_status()
        text = resp.json().get("response", "")
        with con:
            con.execute("INSERT OR REPLACE INTO llm_cache VALUES (?,?,?,?)",
                        (key, model, text,
                         datetime.now(timezone.utc).isoformat(timespec="seconds")))
        return extract_sql(text)
    finally:
        con.close()
