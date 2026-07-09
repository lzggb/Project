"""Real industry-level quarterly signal — for Stage 3 elasticity regression.

We take the SW peer pool of a KG industry (via tools.sw_membership) and
compute the cross-sectional mean of `or_yoy` (营收同比) for the last N
quarters. This produces a real time series that downstream company revenue
should track if the company is a genuine supplier — Huber regression β > 0
implies real demand linkage.

Caching:
  - 8 quarters × N tickers fina_indicator calls — first hit slow, then 24h
    parquet cache makes it free per industry.
"""

from __future__ import annotations

import hashlib
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import polars as pl

from growthstock.config import DATA_DIR, get_settings
from growthstock.tools.sw_membership import members_for_kg
from growthstock.utils.logger import logger


_CACHE_DIR = DATA_DIR / "cache"
_CACHE_TTL = 24 * 3600
_MAX_PEERS_PER_INDUSTRY = 30          # cap so we don't burn fina_indicator quota
_LOOKBACK_QUARTERS = 12
# Per-industry inner concurrency. External callers (Stage 3) already fan out
# across ~20 industries in parallel, so keep this small to bound total sockets
# to (industries_in_flight × _PEER_FETCH_WORKERS). See tushare_client global
# semaphore for defense-in-depth; this cap is the primary throttle for this
# module because it bypasses tushare_client and uses tushare.pro_api directly.
_PEER_FETCH_WORKERS = 4


def _cache_path(industry: str, as_of: date) -> Path:
  k = hashlib.sha1(f"sig::{industry}::{as_of}".encode()).hexdigest()[:16]
  return _CACHE_DIR / f"isig_{k}.parquet"


def _pull_quarterly_yoy(pro, ts_code: str, start_date: str, end_date: str) -> list[tuple[date, float]]:
  try:
    df = pro.fina_indicator(
      ts_code=ts_code, start_date=start_date, end_date=end_date,
      fields="ts_code,end_date,or_yoy,tr_yoy",
    )
    if df is None or df.empty:
      return []
    rows: list[tuple[date, float]] = []
    for r in df.to_dict(orient="records"):
      yoy = r.get("or_yoy") if r.get("or_yoy") is not None else r.get("tr_yoy")
      if yoy is None:
        continue
      ed = str(r["end_date"])
      try:
        d = date(int(ed[:4]), int(ed[4:6]), int(ed[6:8]))
      except Exception:
        continue
      rows.append((d, float(yoy)))
    return rows
  except Exception as exc:
    logger.debug(f"industry_signal fina_indicator fail {ts_code}: {exc}")
    return []


def fetch_industry_signal(industry: str, as_of: date | str) -> list[tuple[date, float]]:
  """Mean revenue YoY across SW peer pool, by quarter.

  Returns [(end_date, mean_yoy), ...] sorted ascending. Empty list if the
  industry has no SW mapping or no peer financials available.
  """
  if isinstance(as_of, str):
    as_of = date.fromisoformat(as_of)
  cache = _cache_path(industry, as_of)
  if cache.exists() and (time.time() - cache.stat().st_mtime) < _CACHE_TTL:
    try:
      cached = pl.read_parquet(cache)
      if not cached.is_empty():
        return [
          (date.fromisoformat(row["end_date"]), float(row["mean_yoy"]))
          for row in cached.iter_rows(named=True)
        ]
    except Exception as exc:
      logger.debug(f"industry_signal cache read fail: {exc}")

  members = members_for_kg(industry)
  if members.is_empty():
    return []
  ts_codes = members["ts_code"].to_list()[:_MAX_PEERS_PER_INDUSTRY]

  import tushare as ts
  ts.set_token(get_settings().tushare_token)
  pro = ts.pro_api()

  start = f"{as_of.year - 4}0101"
  end = as_of.strftime("%Y%m%d")

  per_quarter: dict[date, list[float]] = defaultdict(list)
  with ThreadPoolExecutor(max_workers=_PEER_FETCH_WORKERS) as pool:
    for rows in pool.map(lambda t: _pull_quarterly_yoy(pro, t, start, end), ts_codes):
      for d, v in rows:
        per_quarter[d].append(v)

  if not per_quarter:
    return []
  ordered = sorted(per_quarter.keys())
  series: list[tuple[date, float]] = []
  for d in ordered[-_LOOKBACK_QUARTERS:]:
    vals = [x for x in per_quarter[d] if abs(x) < 200.0]   # drop outliers > 200% YoY
    if not vals:
      continue
    series.append((d, float(sum(vals) / len(vals))))

  if series:
    try:
      cache.parent.mkdir(parents=True, exist_ok=True)
      pl.DataFrame({
        "end_date": [d.isoformat() for d, _ in series],
        "mean_yoy": [v for _, v in series],
      }).write_parquet(cache)
    except Exception as exc:
      logger.debug(f"industry_signal cache write fail: {exc}")

  logger.info(
    f"industry_signal {industry}: {len(series)} quarters from "
    f"{len(ts_codes)} peers"
  )
  return series
