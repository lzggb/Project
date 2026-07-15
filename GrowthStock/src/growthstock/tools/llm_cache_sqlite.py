"""SQLite-backed persistent LLM response cache.

Replaces the pickle blob cache for LLM responses with a real database:
  - Survives across sessions (file-based)
  - TTL support
  - Cost-tracking columns
  - Cheap upsert

Key shape: SHA-1 of (tier, system, user, schema_hint). Value: response text + meta.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from growthstock.config import DATA_DIR
from growthstock.utils.logger import logger


DEFAULT_DB = DATA_DIR / "llm_cache.db"


_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_cache (
  key TEXT PRIMARY KEY,
  tier TEXT NOT NULL,
  model TEXT,
  response TEXT NOT NULL,
  input_tokens INTEGER DEFAULT 0,
  output_tokens INTEGER DEFAULT 0,
  cost_usd REAL DEFAULT 0.0,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_llm_cache_created ON llm_cache(created_at);
CREATE INDEX IF NOT EXISTS idx_llm_cache_tier ON llm_cache(tier);
"""


@dataclass(frozen=True)
class CacheHit:
  response: str
  model: str
  input_tokens: int
  output_tokens: int
  cost_usd: float
  created_at: float


def make_key(tier: str, system: str, user: str, schema_hint: str | None = None) -> str:
  payload = "::".join([tier, system, user, schema_hint or ""])
  return hashlib.sha1(payload.encode()).hexdigest()


class SqliteLLMCache:
  """Synchronous SQLite cache. Lightweight; all ops are sub-ms locally."""

  def __init__(self, path: Path = DEFAULT_DB) -> None:
    self.path = path
    self.path.parent.mkdir(parents=True, exist_ok=True)
    self._init_schema()

  def _init_schema(self) -> None:
    with self._conn() as c:
      c.executescript(_SCHEMA)

  @contextmanager
  def _conn(self):
    conn = sqlite3.connect(str(self.path))
    conn.row_factory = sqlite3.Row
    try:
      yield conn
      conn.commit()
    finally:
      conn.close()

  def get(self, key: str, ttl_seconds: int = 86400) -> CacheHit | None:
    cutoff = time.time() - ttl_seconds
    with self._conn() as c:
      row = c.execute(
        "SELECT response, model, input_tokens, output_tokens, cost_usd, created_at "
        "FROM llm_cache WHERE key = ? AND created_at >= ?",
        (key, cutoff),
      ).fetchone()
    if row is None:
      return None
    return CacheHit(
      response=row["response"], model=row["model"] or "",
      input_tokens=int(row["input_tokens"] or 0),
      output_tokens=int(row["output_tokens"] or 0),
      cost_usd=float(row["cost_usd"] or 0.0),
      created_at=float(row["created_at"]),
    )

  def set(
    self, key: str, *, tier: str, model: str, response: str,
    input_tokens: int = 0, output_tokens: int = 0, cost_usd: float = 0.0,
  ) -> None:
    with self._conn() as c:
      c.execute(
        "INSERT OR REPLACE INTO llm_cache "
        "(key, tier, model, response, input_tokens, output_tokens, cost_usd, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (key, tier, model, response, input_tokens, output_tokens, cost_usd, time.time()),
      )

  def stats(self) -> dict:
    with self._conn() as c:
      total = c.execute("SELECT COUNT(*) AS n FROM llm_cache").fetchone()["n"]
      by_tier = {
        r["tier"]: {"n": r["n"], "tokens_in": r["ti"], "tokens_out": r["to"],
                    "cost_usd": float(r["c"] or 0.0)}
        for r in c.execute(
          "SELECT tier, COUNT(*) AS n, SUM(input_tokens) AS ti, "
          "SUM(output_tokens) AS 'to', SUM(cost_usd) AS c "
          "FROM llm_cache GROUP BY tier"
        )
      }
    return {"total_rows": total, "by_tier": by_tier}

  def purge_expired(self, ttl_seconds: int) -> int:
    cutoff = time.time() - ttl_seconds
    with self._conn() as c:
      cur = c.execute("DELETE FROM llm_cache WHERE created_at < ?", (cutoff,))
      return cur.rowcount


_singleton: SqliteLLMCache | None = None


def get_sqlite_llm_cache() -> SqliteLLMCache:
  global _singleton
  if _singleton is None:
    _singleton = SqliteLLMCache()
    logger.info(f"SQLite LLM cache initialized at {_singleton.path}")
  return _singleton
