"""Async-friendly Tushare Pro wrapper.

Features:
  - Token rotation (multiple keys to dodge per-minute rate caps)
  - Sleep-on-rate-limit retry
  - Polars-first output
  - Date-range slicing helpers
  - Singleton — share quota across modules
"""

from __future__ import annotations

import asyncio
import itertools
import os
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import polars as pl

from growthstock.config import get_settings
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


def _load_tokens() -> list[str]:
  """Return ordered tokens. Prefer TUSHARE_TOKENS (comma-separated) over TUSHARE_TOKEN."""
  settings = get_settings()
  primary = settings.tushare_token or os.environ.get("TUSHARE_TOKEN", "")
  multi = os.environ.get("TUSHARE_TOKENS", "")
  if multi:
    parts = [p.strip() for p in multi.split(",") if p.strip()]
    if parts:
      return parts
  return [primary] if primary else []


_TUSHARE_ENDPOINT_PATCHED = False


def _patch_tushare_endpoint() -> None:
  """Redirect Tushare SDK from the legacy ``api.waditu.com`` (unresolvable in
  most current DNS) to ``api.tushare.pro``. Idempotent — safe to call multiple
  times. Override via ``TUSHARE_API_URL`` env var when needed.
  """
  global _TUSHARE_ENDPOINT_PATCHED
  if _TUSHARE_ENDPOINT_PATCHED:
    return
  target = os.environ.get("TUSHARE_API_URL", "http://api.tushare.pro/dataapi").rstrip("/")
  try:
    from tushare.pro import client as _pro_client
    # Private attribute with name-mangling: ``__http_url`` → ``_DataApi__http_url``.
    setattr(_pro_client.DataApi, "_DataApi__http_url", target)
    _TUSHARE_ENDPOINT_PATCHED = True
    logger.info(f"TUSHARE: SDK endpoint patched to {target}")
  except Exception as exc:
    logger.warning(f"TUSHARE: endpoint patch failed ({exc}); using SDK default")


DEFAULT_MAX_CONCURRENT = 8


def _load_max_concurrent() -> int:
  raw = os.environ.get("TUSHARE_MAX_CONCURRENT", "").strip()
  if not raw:
    return DEFAULT_MAX_CONCURRENT
  try:
    n = int(raw)
    return max(1, min(64, n))
  except ValueError:
    return DEFAULT_MAX_CONCURRENT


@dataclass
class TushareClient:
  tokens: list[str] = field(default_factory=list)
  _pro_clients: dict[str, Any] = field(default_factory=dict)
  _round_robin: Any = None
  _last_call: float = 0.0
  _min_interval: float = 0.05                       # 50ms between calls
  _max_concurrent: int = field(default_factory=_load_max_concurrent)
  _semaphore: asyncio.Semaphore | None = None
  _rate_lock: asyncio.Lock | None = None
  _sem_loop: Any = None                             # loop that owns _semaphore/_rate_lock

  def __post_init__(self) -> None:
    self.tokens = self.tokens or _load_tokens()
    if not self.tokens:
      logger.warning("TUSHARE: no tokens configured")
      return
    try:
      _patch_tushare_endpoint()                     # redirect from api.waditu.com
      import tushare as ts

      for tk in self.tokens:
        ts.set_token(tk)
        self._pro_clients[tk] = ts.pro_api(token=tk)
      self._round_robin = itertools.cycle(self.tokens)
      logger.info(
        f"TUSHARE: initialized with {len(self.tokens)} token(s), "
        f"max concurrent={self._max_concurrent}"
      )
    except Exception as exc:                        # pragma: no cover
      logger.warning(f"tushare init failed: {exc}")

  def is_ready(self) -> bool:
    return bool(self._pro_clients)

  def _next_pro(self):
    if not self._round_robin:
      return None
    key = next(self._round_robin)
    return self._pro_clients[key]

  def _ensure_sync_primitives(self) -> None:
    """Lazy-create Semaphore/Lock bound to the CURRENT event loop.

    Recreates them if the loop has changed since last call (e.g. test suites
    that spin up a fresh loop per test, or uvicorn --reload workers).
    """
    loop = asyncio.get_event_loop()
    if self._semaphore is None or self._sem_loop is not loop:
      self._semaphore = asyncio.Semaphore(self._max_concurrent)
      self._rate_lock = asyncio.Lock()
      self._sem_loop = loop

  async def call(
    self, api_name: str, retries: int = 3, **params: Any,
  ) -> pl.DataFrame:
    """Async wrapper around a Tushare API call. Returns Polars DF (empty on failure).

    Enforces:
      1. Global concurrency limit via asyncio.Semaphore (prevents connection storms)
      2. Rate-limited spacing via asyncio.Lock-protected _last_call check
    """
    if not self.is_ready():
      return pl.DataFrame()

    self._ensure_sync_primitives()
    loop = asyncio.get_event_loop()

    async with self._semaphore:                    # cap simultaneous in-flight calls
      for attempt in range(1, retries + 1):
        # concurrency-safe rate limit spacing
        async with self._rate_lock:
          delta = time.monotonic() - self._last_call
          if delta < self._min_interval:
            await asyncio.sleep(self._min_interval - delta)
          self._last_call = time.monotonic()

        pro = self._next_pro()
        try:
          df = await loop.run_in_executor(None, lambda: getattr(pro, api_name)(**params))
          if df is None or len(df) == 0:
            return pl.DataFrame()
          return pl.from_pandas(df)
        except Exception as exc:
          msg = str(exc)
          if "抽取" in msg or "limit" in msg.lower() or "频率" in msg:
            # rate limited — back off and try another token
            wait = min(20, attempt * 3)
            logger.debug(f"tushare {api_name} rate-limited, sleep {wait}s: {msg[:80]}")
            await asyncio.sleep(wait)
            continue
          if attempt == retries:
            logger.warning(f"tushare {api_name} failed after {retries}: {exc}")
            return pl.DataFrame()
          await asyncio.sleep(1.5 ** attempt)
      return pl.DataFrame()


_singleton: TushareClient | None = None


def get_tushare_client() -> TushareClient:
  global _singleton
  if _singleton is None:
    _singleton = TushareClient()
  return _singleton


# ── small date helpers ─────────────────────────────────────────
def date_to_str(d: str | date) -> str:
  return to_date(d).strftime("%Y%m%d")


def years_before(d: str | date, n: int) -> str:
  base = to_date(d)
  return date(base.year - n, base.month, base.day).strftime("%Y%m%d")


def quarter_starts(d: str | date, n_quarters: int) -> list[str]:
  """Return last N quarter end-dates as yyyymmdd strings."""
  base = to_date(d)
  out: list[str] = []
  y, m = base.year, base.month
  for _ in range(n_quarters):
    # snap to quarter-end of current period
    if m >= 10:
      qe = date(y, 12, 31)
    elif m >= 7:
      qe = date(y, 9, 30)
    elif m >= 4:
      qe = date(y, 6, 30)
    else:
      qe = date(y, 3, 31)
    out.append(qe.strftime("%Y%m%d"))
    # step back ~3 months
    if qe.month == 3:
      y -= 1; m = 12
    else:
      m -= 3
  return out
