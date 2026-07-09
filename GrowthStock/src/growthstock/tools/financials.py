"""Real financial data layer — Tushare Pro backed, cached, schema-stable.

Maps Tushare fields to internal RiskBundle/CompanyFinancials shapes used by
Stage 3/4. Falls back to synthetic data when Tushare unavailable so the pipeline
remains runnable offline.

P1 (2026-07): all statement fetchers now enforce point-in-time discipline by
filtering on Tushare's disclosure date (f_ann_date / ann_date) rather than the
report period (end_date). Removes ~2-4 weeks of look-ahead bias in backtests
around quarterly report seasons (April, August, October).
"""

from __future__ import annotations

import asyncio
from datetime import date, timedelta
from typing import Any

import polars as pl

from growthstock.tools.cache import get_cache
from growthstock.tools.tushare_client import (
  date_to_str,
  get_tushare_client,
  years_before,
)
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


# ── point-in-time helpers ───────────────────────────────────────
# Statement fetchers used to pass end_date=as_of to Tushare, which filters
# report_end_date. That is NOT the disclosure date, so a report with
# end_date=2026-03-31 and f_ann_date=2026-04-25 would leak into an as_of=
# 2026-04-15 query — 10 days of look-ahead. We now:
#   1. Request end_date = as_of + DISCLOSURE_LAG_DAYS so all historically
#      disclosed reports are pulled (covers the ~45d Tushare disclosure lag).
#   2. Client-side filter rows to disclosure_col ≤ as_of, falling back to
#      report_end_date + FALLBACK_LAG_DAYS when the disclosure column is null.
DISCLOSURE_LAG_DAYS = 100
FALLBACK_LAG_DAYS = 45


def _as_of_plus_lag(as_of: str | date, days: int = DISCLOSURE_LAG_DAYS) -> str:
  return (to_date(as_of) + timedelta(days=days)).strftime("%Y%m%d")


def _filter_by_disclosure(
  df: pl.DataFrame, as_of: str | date, *, primary: str = "f_ann_date",
  fallback: str = "end_date",
) -> pl.DataFrame:
  """Keep rows disclosed on/before as_of.

  Primary key is the disclosure date column (`f_ann_date` for statements,
  `ann_date` for indicators/pledge). When null (older records, rare), fall
  back to `end_date + FALLBACK_LAG_DAYS` — a conservative estimate of when
  the report would have been public.
  """
  if df.is_empty():
    return df
  as_of_str = date_to_str(as_of)
  if primary not in df.columns:
    # No disclosure column at all — assume Tushare's end_date is the best
    # we have (already conservative because Tushare returns report_end_date).
    if fallback in df.columns:
      cutoff = _as_of_plus_lag(as_of, -FALLBACK_LAG_DAYS)              # as_of - 45d
      return df.filter(pl.col(fallback).cast(pl.Utf8) <= cutoff)
    return df
  primary_str = pl.col(primary).cast(pl.Utf8)
  if fallback in df.columns:
    fb_cutoff = _as_of_plus_lag(as_of, -FALLBACK_LAG_DAYS)
    fallback_str = pl.col(fallback).cast(pl.Utf8)
    keep = (
      (primary_str.is_not_null() & (primary_str <= as_of_str))
      | (primary_str.is_null() & fallback_str.is_not_null() & (fallback_str <= fb_cutoff))
    )
  else:
    keep = primary_str.is_not_null() & (primary_str <= as_of_str)
  return df.filter(keep)


async def fetch_fina_indicator(
  ts_code: str, as_of: str | date, *, lookback_years: int = 3,
) -> pl.DataFrame:
  """Quarterly financial indicators via ProviderChain (Tushare → AkShare).

  Point-in-time: pulls end_date up to as_of + 100d then filters by ann_date.
  """
  from growthstock.tools.providers import get_provider_chain

  cache = get_cache()
  key = {"api": "fina_indicator", "ts_code": ts_code,
         "as_of": str(as_of), "years": lookback_years}
  cached = await cache.get_df("provider", key, ttl=24 * 3600)
  if cached is not None:
    return cached

  df = await get_provider_chain().fina_indicator(
    ts_code,
    years_before(as_of, lookback_years),
    _as_of_plus_lag(as_of),
  )
  df = _filter_by_disclosure(df, as_of, primary="ann_date")
  if not df.is_empty() and "end_date" in df.columns:
    df = df.sort("end_date", descending=True)
  if not df.is_empty():
    await cache.set_df("provider", key, df)
  return df


async def fetch_balancesheet(ts_code: str, as_of: str | date) -> pl.DataFrame:
  cache = get_cache()
  key = {"api": "balancesheet", "ts_code": ts_code, "as_of": str(as_of)}
  cached = await cache.get_df("tushare", key, ttl=7 * 24 * 3600)
  if cached is not None:
    return cached
  df = await get_tushare_client().call(
    "balancesheet", ts_code=ts_code,
    start_date=years_before(as_of, 2), end_date=_as_of_plus_lag(as_of),
  )
  df = _filter_by_disclosure(df, as_of, primary="f_ann_date")
  if not df.is_empty():
    df = df.sort("end_date", descending=True)
    await cache.set_df("tushare", key, df)
  return df


async def fetch_income(ts_code: str, as_of: str | date) -> pl.DataFrame:
  cache = get_cache()
  key = {"api": "income", "ts_code": ts_code, "as_of": str(as_of)}
  cached = await cache.get_df("tushare", key, ttl=7 * 24 * 3600)
  if cached is not None:
    return cached
  df = await get_tushare_client().call(
    "income", ts_code=ts_code,
    start_date=years_before(as_of, 2), end_date=_as_of_plus_lag(as_of),
  )
  df = _filter_by_disclosure(df, as_of, primary="f_ann_date")
  if not df.is_empty():
    df = df.sort("end_date", descending=True)
    await cache.set_df("tushare", key, df)
  return df


async def fetch_cashflow(ts_code: str, as_of: str | date) -> pl.DataFrame:
  cache = get_cache()
  key = {"api": "cashflow", "ts_code": ts_code, "as_of": str(as_of)}
  cached = await cache.get_df("tushare", key, ttl=7 * 24 * 3600)
  if cached is not None:
    return cached
  df = await get_tushare_client().call(
    "cashflow", ts_code=ts_code,
    start_date=years_before(as_of, 2), end_date=_as_of_plus_lag(as_of),
  )
  df = _filter_by_disclosure(df, as_of, primary="f_ann_date")
  if not df.is_empty():
    df = df.sort("end_date", descending=True)
    await cache.set_df("tushare", key, df)
  return df


async def fetch_daily_basic(
  ts_code: str, as_of: str | date, *, lookback_years: int = 5,
) -> pl.DataFrame:
  """PE/PB/PS history + market cap from daily_basic."""
  cache = get_cache()
  key = {"api": "daily_basic", "ts_code": ts_code,
         "as_of": str(as_of), "years": lookback_years}
  cached = await cache.get_df("tushare", key, ttl=24 * 3600)
  if cached is not None:
    return cached
  df = await get_tushare_client().call(
    "daily_basic", ts_code=ts_code,
    start_date=years_before(as_of, lookback_years), end_date=date_to_str(as_of),
  )
  if not df.is_empty():
    df = df.sort("trade_date", descending=True)
    await cache.set_df("tushare", key, df)
  return df


async def fetch_daily_prices(
  ts_code: str, as_of: str | date, *, lookback_days: int = 400,
) -> pl.DataFrame:
  cache = get_cache()
  key = {"api": "daily", "ts_code": ts_code,
         "as_of": str(as_of), "days": lookback_days}
  cached = await cache.get_df("tushare", key, ttl=24 * 3600)
  if cached is not None:
    return cached
  from datetime import timedelta
  start = (to_date(as_of) - timedelta(days=int(lookback_days * 1.7))).strftime("%Y%m%d")
  df = await get_tushare_client().call(
    "daily", ts_code=ts_code, start_date=start, end_date=date_to_str(as_of),
  )
  if not df.is_empty():
    df = df.sort("trade_date", descending=True)
    await cache.set_df("tushare", key, df)
  return df


async def fetch_benchmark_prices(
  ts_code: str, as_of: str | date, *, lookback_days: int = 400,
) -> pl.DataFrame:
  cache = get_cache()
  key = {"api": "index_daily", "ts_code": ts_code,
         "as_of": str(as_of), "days": lookback_days}
  cached = await cache.get_df("tushare", key, ttl=24 * 3600)
  if cached is not None:
    return cached
  from datetime import timedelta
  start = (to_date(as_of) - timedelta(days=int(lookback_days * 1.7))).strftime("%Y%m%d")
  df = await get_tushare_client().call(
    "index_daily", ts_code=ts_code, start_date=start, end_date=date_to_str(as_of),
  )
  if not df.is_empty():
    df = df.sort("trade_date", descending=True)
    await cache.set_df("tushare", key, df)
  return df


async def fetch_audit(ts_code: str, as_of: str | date) -> str:
  """Latest audit opinion disclosed on/before as_of. Defaults to '标准'."""
  cache = get_cache()
  key = {"api": "fina_audit", "ts_code": ts_code, "as_of": str(as_of)}
  cached = await cache.get_obj("tushare", key, ttl=30 * 24 * 3600)
  if cached is not None:
    return cached
  df = await get_tushare_client().call(
    "fina_audit", ts_code=ts_code,
    start_date=years_before(as_of, 2), end_date=_as_of_plus_lag(as_of),
  )
  df = _filter_by_disclosure(df, as_of, primary="ann_date")
  result = "标准"
  if not df.is_empty():
    df = df.sort("end_date", descending=True)
    row = df.row(0, named=True)
    result = str(row.get("audit_result", "标准") or "标准")
  await cache.set_obj("tushare", key, result)
  return result


async def fetch_pledge_ratio(ts_code: str, as_of: str | date) -> float:
  """Latest pledge ratio at/before as_of.

  Point-in-time: pledge_stat has an `end_date` column (report snapshot date)
  and no explicit disclosure column, so we filter by `end_date <= as_of`
  and take the newest row. Previous version returned the absolute-latest
  row regardless of as_of — a look-ahead in backtests.
  """
  cache = get_cache()
  key = {"api": "pledge_stat", "ts_code": ts_code, "as_of": str(as_of)}
  cached = await cache.get_obj("tushare", key, ttl=7 * 24 * 3600)
  if cached is not None:
    return cached
  df = await get_tushare_client().call(
    "pledge_stat", ts_code=ts_code,
  )
  ratio = 0.0
  if not df.is_empty() and "end_date" in df.columns:
    as_of_str = date_to_str(as_of)
    df = df.filter(pl.col("end_date").cast(pl.Utf8) <= as_of_str)
    if not df.is_empty():
      df = df.sort("end_date", descending=True)
      row = df.row(0, named=True)
      raw = row.get("pledge_ratio")                       # in %
      if raw is not None:
        try:
          ratio = float(raw) / 100.0
        except Exception:
          ratio = 0.0
  await cache.set_obj("tushare", key, ratio)
  return ratio


# ── high-level helpers ─────────────────────────────────────────
def _first(df: pl.DataFrame, col: str, default: Any = None) -> Any:
  if df.is_empty() or col not in df.columns:
    return default
  v = df[col].drop_nulls()
  return v[0] if len(v) > 0 else default


def percentile_rank(series: list[float] | pl.Series, value: float) -> float:
  arr = list(series)
  arr = [x for x in arr if x is not None and x == x]            # drop NaN
  if not arr:
    return 0.5
  return float(sum(1 for x in arr if x <= value) / len(arr))


async def batch_call(coros: list[Any], concurrency: int = 6) -> list[Any]:
  """Cap concurrent Tushare calls (per-token quota friendly)."""
  sem = asyncio.Semaphore(concurrency)

  async def _wrap(c):
    async with sem:
      return await c

  return await asyncio.gather(*[_wrap(c) for c in coros], return_exceptions=True)
