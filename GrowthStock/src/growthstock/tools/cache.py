"""Multi-tier cache: in-process LRU+TTL + disk Parquet/Pickle.

Strategy:
  - Time-series and dataframe results → disk Parquet (durable, sharable).
  - Small structured results (LLM JSON, config snapshots) → Pickle on disk.
  - Hot keys → in-process OrderedDict with LRU eviction and per-entry TTL.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import pickle
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import polars as pl

from growthstock.config import DATA_DIR
from growthstock.utils.logger import logger


CACHE_ROOT = DATA_DIR / "cache"

# Memory cache hard cap (entries). Beyond this we evict LRU. Tune via
# GROWTHSTOCK_MEM_CACHE_MAX env var if working memory is constrained.
DEFAULT_MEM_MAX = int(os.environ.get("GROWTHSTOCK_MEM_CACHE_MAX", "2048"))


def _hash_key(namespace: str, key: dict[str, Any] | str) -> str:
  """blake2b(16) → ~64-bit collision resistance, ~2x faster than sha1.

  Dict keys are JSON-canonicalized (sorted keys, ``default=str``) so two dicts
  with identical content but different insertion order hash to the same key.
  """
  if isinstance(key, dict):
    payload = json.dumps(key, sort_keys=True, default=str)
  else:
    payload = str(key)
  digest = hashlib.blake2b(
    f"{namespace}::{payload}".encode(), digest_size=8
  ).hexdigest()
  return f"{namespace}_{digest}"


class DiskCache:
  """Two-tier cache: LRU+TTL in-memory hot layer + Parquet/Pickle cold layer."""

  def __init__(
    self,
    root: Path = CACHE_ROOT,
    max_entries: int = DEFAULT_MEM_MAX,
  ) -> None:
    self._root = root
    self._root.mkdir(parents=True, exist_ok=True)
    self._mem: OrderedDict[str, tuple[float, Any]] = OrderedDict()
    self._max_entries = max(64, int(max_entries))
    self._lock = asyncio.Lock()
    self._hits = 0
    self._misses = 0
    self._evictions = 0

  def _path_for(self, key: str, suffix: str) -> Path:
    return self._root / f"{key}{suffix}"

  # ---- internal LRU helpers (caller holds _lock) ----------------------------

  def _recall(self, k: str, ttl: int) -> Any | None:
    """Return cached value if fresh; promote to MRU. None on miss/expired."""
    hit = self._mem.get(k)
    if hit is None:
      return None
    ts, value = hit
    if (time.time() - ts) >= ttl:
      # Expired — drop and treat as miss so cold layer is consulted.
      self._mem.pop(k, None)
      return None
    self._mem.move_to_end(k)
    return value

  def _remember(self, k: str, value: Any) -> None:
    self._mem[k] = (time.time(), value)
    self._mem.move_to_end(k)
    while len(self._mem) > self._max_entries:
      self._mem.popitem(last=False)
      self._evictions += 1

  # ---- DataFrame API --------------------------------------------------------

  async def get_df(
    self, namespace: str, key: dict | str, ttl: int = 3600
  ) -> pl.DataFrame | None:
    """Get a Polars DataFrame from cache; None on miss/expired."""
    k = _hash_key(namespace, key)
    async with self._lock:
      cached = self._recall(k, ttl)
      if cached is not None:
        self._hits += 1
        return cached
      path = self._path_for(k, ".parquet")
      if not path.exists() or (time.time() - path.stat().st_mtime) > ttl:
        self._misses += 1
        return None
      try:
        df = pl.read_parquet(path)
        self._remember(k, df)
        self._hits += 1
        return df
      except Exception as exc:
        logger.warning(f"cache read failed {path}: {exc}")
        self._misses += 1
        return None

  async def set_df(self, namespace: str, key: dict | str, df: pl.DataFrame) -> None:
    k = _hash_key(namespace, key)
    async with self._lock:
      self._remember(k, df)
      path = self._path_for(k, ".parquet")
      try:
        df.write_parquet(path)
      except Exception as exc:
        logger.warning(f"cache write failed {path}: {exc}")

  # ---- Object API -----------------------------------------------------------

  async def get_obj(
    self, namespace: str, key: dict | str, ttl: int = 3600
  ) -> Any | None:
    k = _hash_key(namespace, key)
    async with self._lock:
      cached = self._recall(k, ttl)
      if cached is not None:
        self._hits += 1
        return cached
      path = self._path_for(k, ".pkl")
      if not path.exists() or (time.time() - path.stat().st_mtime) > ttl:
        self._misses += 1
        return None
      try:
        obj = pickle.loads(path.read_bytes())  # noqa: S301 — local-only cache
        self._remember(k, obj)
        self._hits += 1
        return obj
      except Exception as exc:
        logger.warning(f"obj cache read failed {path}: {exc}")
        self._misses += 1
        return None

  async def set_obj(self, namespace: str, key: dict | str, obj: Any) -> None:
    k = _hash_key(namespace, key)
    async with self._lock:
      self._remember(k, obj)
      path = self._path_for(k, ".pkl")
      try:
        path.write_bytes(pickle.dumps(obj))
      except Exception as exc:
        logger.warning(f"obj cache write failed {path}: {exc}")

  # ---- Introspection --------------------------------------------------------

  def stats(self) -> dict[str, int | float]:
    total = self._hits + self._misses
    hit_rate = (self._hits / total) if total else 0.0
    return {
      "entries": len(self._mem),
      "max_entries": self._max_entries,
      "hits": self._hits,
      "misses": self._misses,
      "hit_rate": round(hit_rate, 4),
      "evictions": self._evictions,
    }

  async def clear(self) -> None:
    """Drop the in-memory tier. Cold files are left intact."""
    async with self._lock:
      self._mem.clear()


_singleton: DiskCache | None = None


def get_cache() -> DiskCache:
  global _singleton
  if _singleton is None:
    _singleton = DiskCache()
  return _singleton
