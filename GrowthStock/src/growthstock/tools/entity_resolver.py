"""EntityResolver — map a raw company-name string → canonical (ts_code, name).

Layered resolution strategy (cheap → expensive):
  L1  exact short-name match
  L2  alias table (curated)
  L3  substring containment (京东方科技集团 → 京东方A)
  L4  difflib ratio similarity ≥ 0.85 (no embedding model needed for MVP)
  L5  LLM disambiguation (last resort)

Caches every resolved name to avoid repeating work.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import yaml

from growthstock.config import CONFIG_DIR
from growthstock.tools.market_data import get_market_service
from growthstock.utils.logger import logger


ALIAS_FILE = CONFIG_DIR / "aliases.yaml"
# Parquet cache used as a sync handoff for non-async readers (e.g. seed.py).
# Written whenever the EntityResolver master successfully loads.
_MASTER_PARQUET = Path("data/cache/stock_master.parquet")


def _persist_master_for_sync_readers(universe) -> None:
  try:
    _MASTER_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    universe.select(["ts_code", "name"]).write_parquet(_MASTER_PARQUET)
  except Exception as exc:                          # pragma: no cover
    logger.debug(f"master parquet persist skipped: {exc}")


def load_master_sync() -> dict[str, str]:
  """Sync entry point for callers that can't await (kg seed loader).

  Returns a fresh ts_code → name map from the cached parquet. Empty dict if
  the cache hasn't been populated yet (first-ever run).
  """
  if not _MASTER_PARQUET.exists():
    return {}
  try:
    import polars as pl
    df = pl.read_parquet(_MASTER_PARQUET)
    return dict(zip(df["ts_code"].to_list(), df["name"].to_list(), strict=False))
  except Exception as exc:                          # pragma: no cover
    logger.debug(f"master parquet load failed: {exc}")
    return {}


@dataclass(frozen=True)
class Company:
  ts_code: str
  name: str
  short_name: str | None = None
  industry: str | None = None


class EntityResolver:
  """Resolve raw company names → canonical Company records."""

  def __init__(self) -> None:
    self._master: dict[str, Company] = {}             # ts_code → Company
    self._by_name: dict[str, Company] = {}            # short_name → Company
    self._aliases: dict[str, str] = {}                # alias → ts_code
    self._resolve_cache: dict[str, Optional[Company]] = {}
    self._loaded = False

  async def ensure_loaded(self) -> None:
    if self._loaded:
      return
    await self._load_master()
    self._load_aliases()
    self._loaded = True

  async def _load_master(self) -> None:
    """Pull stock_basic via MarketDataService (uses Tushare if available)."""
    svc = get_market_service()
    try:
      snapshot = await svc.fetch_universe_snapshot(
        as_of="2026-06-15", lookback_days=10, universe_size_cap=None,
      )
      for row in snapshot.universe.iter_rows(named=True):
        c = Company(
          ts_code=row["ts_code"],
          name=row["name"],
          short_name=row["name"],
          industry=row.get("sw_l2"),
        )
        self._master[c.ts_code] = c
        self._by_name.setdefault(c.name, c)
      logger.info(f"EntityResolver master loaded: {len(self._master)} companies")
      _persist_master_for_sync_readers(snapshot.universe)
    except Exception as exc:
      logger.warning(f"EntityResolver master load failed: {exc}")

  def _load_aliases(self) -> None:
    if not ALIAS_FILE.exists():
      return
    with ALIAS_FILE.open("r", encoding="utf-8") as f:
      data = yaml.safe_load(f) or {}
    for alias, ts_code in data.items():
      self._aliases[alias] = ts_code
    logger.info(f"EntityResolver aliases loaded: {len(self._aliases)} entries")

  # ── Resolution ──────────────────────────────────────────────
  async def resolve(self, raw_name: str) -> Optional[Company]:
    raw = (raw_name or "").strip()
    if not raw:
      return None
    if raw in self._resolve_cache:
      return self._resolve_cache[raw]

    await self.ensure_loaded()

    # L1 — exact short-name
    if raw in self._by_name:
      return self._cache(raw, self._by_name[raw])

    # L2 — alias table
    ts_code = self._aliases.get(raw)
    if ts_code and ts_code in self._master:
      return self._cache(raw, self._master[ts_code])

    # L3 — substring containment (both directions)
    contains_hits = [
      c for c in self._master.values()
      if (c.name and (c.name in raw or raw in c.name))
    ]
    if len(contains_hits) == 1:
      return self._cache(raw, contains_hits[0])
    elif len(contains_hits) > 1:
      # tighter: pick the shortest containing name
      contains_hits.sort(key=lambda c: len(c.name or ""))
      return self._cache(raw, contains_hits[0])

    # L4 — difflib similarity
    names = list(self._by_name.keys())
    matches = difflib.get_close_matches(raw, names, n=1, cutoff=0.85)
    if matches:
      return self._cache(raw, self._by_name[matches[0]])

    # L5 — LLM disambiguation (skipped here; called externally to keep this sync-safe)
    return self._cache(raw, None)

  def _cache(self, key: str, value: Optional[Company]) -> Optional[Company]:
    self._resolve_cache[key] = value
    return value

  # ── Helpers ─────────────────────────────────────────────────
  def get(self, ts_code: str) -> Optional[Company]:
    return self._master.get(ts_code)

  def all_listed(self) -> list[Company]:
    return list(self._master.values())

  def __len__(self) -> int:
    return len(self._master)


_singleton: EntityResolver | None = None


def get_entity_resolver() -> EntityResolver:
  global _singleton
  if _singleton is None:
    _singleton = EntityResolver()
  return _singleton


@lru_cache(maxsize=1024)
def cheap_normalize(name: str) -> str:
  """Strip common suffixes for prefix/substring matching."""
  return (name or "").replace("股份", "").replace("有限公司", "").replace("集团", "").strip()
