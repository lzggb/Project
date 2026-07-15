"""SQLite-backed durable store for pipeline runs.

Persists:
  - run metadata (id, status, dates, error)
  - serialized run output (JSON)
  - streaming messages (one row per message)

Operations are sync (SQLite is fast for small volume); wrap in to_thread when
called from async handlers if hot.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from growthstock.config import DATA_DIR
from growthstock.utils.logger import logger


DEFAULT_DB = DATA_DIR / "runs.db"


_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY,
  status TEXT NOT NULL,
  as_of_date TEXT,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL,
  duration_seconds REAL,
  error TEXT,
  request_json TEXT,
  result_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at);

CREATE TABLE IF NOT EXISTS run_messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL,
  seq INTEGER NOT NULL,
  message TEXT NOT NULL,
  created_at REAL NOT NULL,
  FOREIGN KEY (run_id) REFERENCES runs(run_id)
);
CREATE INDEX IF NOT EXISTS idx_msg_run ON run_messages(run_id, seq);
"""


@dataclass
class RunRecord:
  run_id: str
  status: str
  as_of_date: str | None
  created_at: float
  updated_at: float
  duration_seconds: float | None
  error: str | None
  request: dict | None
  result: dict | None


def _now() -> float:
  return time.time()


def _iso(ts: float) -> str:
  return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


class RunStore:
  """Sync SQLite store. Suitable for the API + background worker pattern."""

  def __init__(self, path: Path = DEFAULT_DB) -> None:
    self.path = path
    self.path.parent.mkdir(parents=True, exist_ok=True)
    with self._conn() as c:
      c.executescript(_SCHEMA)
    logger.info(f"RunStore initialized at {self.path}")

  @contextmanager
  def _conn(self):
    conn = sqlite3.connect(str(self.path), isolation_level=None)        # autocommit
    conn.row_factory = sqlite3.Row
    try:
      yield conn
    finally:
      conn.close()

  # ── lifecycle ───────────────────────────────────────────────
  def create_run(self, request: dict) -> str:
    run_id = f"run-{uuid.uuid4().hex[:12]}"
    now = _now()
    with self._conn() as c:
      c.execute(
        "INSERT INTO runs (run_id, status, as_of_date, created_at, updated_at, request_json) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (run_id, "queued", request.get("as_of_date"), now, now,
         json.dumps(request, default=str)),
      )
    return run_id

  def mark_running(self, run_id: str) -> None:
    with self._conn() as c:
      c.execute("UPDATE runs SET status='running', updated_at=? WHERE run_id=?",
                (_now(), run_id))

  def mark_failed(self, run_id: str, error: str, duration: float | None = None) -> None:
    with self._conn() as c:
      c.execute(
        "UPDATE runs SET status='failed', error=?, updated_at=?, duration_seconds=? "
        "WHERE run_id=?",
        (error, _now(), duration, run_id),
      )

  def mark_succeeded(
    self, run_id: str, result: dict, duration: float,
  ) -> None:
    with self._conn() as c:
      c.execute(
        "UPDATE runs SET status='succeeded', result_json=?, "
        "updated_at=?, duration_seconds=? WHERE run_id=?",
        (json.dumps(result, default=str), _now(), duration, run_id),
      )

  def append_message(self, run_id: str, message: str) -> int:
    now = _now()
    with self._conn() as c:
      row = c.execute(
        "SELECT COALESCE(MAX(seq), 0) AS m FROM run_messages WHERE run_id=?",
        (run_id,),
      ).fetchone()
      next_seq = int(row["m"]) + 1
      c.execute(
        "INSERT INTO run_messages (run_id, seq, message, created_at) VALUES (?, ?, ?, ?)",
        (run_id, next_seq, message, now),
      )
    return next_seq

  # ── queries ─────────────────────────────────────────────────
  def get(self, run_id: str) -> RunRecord | None:
    with self._conn() as c:
      row = c.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
    if row is None:
      return None
    return self._row_to_record(row)

  def list_recent(self, limit: int = 50, status: str | None = None) -> list[RunRecord]:
    sql = "SELECT * FROM runs"
    params: list[Any] = []
    if status:
      sql += " WHERE status=?"
      params.append(status)
    sql += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)
    with self._conn() as c:
      rows = c.execute(sql, tuple(params)).fetchall()
    return [self._row_to_record(r) for r in rows]

  def delete(self, run_id: str) -> bool:
    """Remove a run and all its messages. Returns True if a row was deleted."""
    with self._conn() as c:
      c.execute("DELETE FROM run_messages WHERE run_id=?", (run_id,))
      cur = c.execute("DELETE FROM runs WHERE run_id=?", (run_id,))
      return cur.rowcount > 0

  def messages_since(self, run_id: str, since_seq: int = 0, limit: int = 500) -> list[dict]:
    with self._conn() as c:
      rows = c.execute(
        "SELECT seq, message, created_at FROM run_messages "
        "WHERE run_id=? AND seq>? ORDER BY seq LIMIT ?",
        (run_id, since_seq, limit),
      ).fetchall()
    return [{"seq": r["seq"], "message": r["message"],
             "ts": _iso(float(r["created_at"]))} for r in rows]

  def _row_to_record(self, r: sqlite3.Row) -> RunRecord:
    return RunRecord(
      run_id=r["run_id"], status=r["status"],
      as_of_date=r["as_of_date"],
      created_at=float(r["created_at"]),
      updated_at=float(r["updated_at"]),
      duration_seconds=float(r["duration_seconds"]) if r["duration_seconds"] else None,
      error=r["error"],
      request=json.loads(r["request_json"]) if r["request_json"] else None,
      result=json.loads(r["result_json"]) if r["result_json"] else None,
    )


_singleton: RunStore | None = None


def get_run_store() -> RunStore:
  global _singleton
  if _singleton is None:
    _singleton = RunStore()
  return _singleton
