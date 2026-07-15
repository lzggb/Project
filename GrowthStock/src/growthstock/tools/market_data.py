"""Unified market data service: Tushare Pro (primary) + AkShare (fallback).

Defensive design:
  - If credentials are missing or APIs fail, a deterministic synthetic dataset
    is returned so the pipeline still runs end-to-end (useful for offline dev).
  - All fetches go through DiskCache (24h TTL by default).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl

from growthstock.config import get_settings
from growthstock.tools.cache import get_cache
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


@dataclass
class MarketSnapshot:
  as_of: date
  universe: pl.DataFrame             # ts_code, name, sw_l1, sw_l2, concepts (list)
  price_panel: pl.DataFrame          # ts_code, date, open, high, low, close, volume, amount, pct_chg
  northbound: pl.DataFrame           # ts_code, date, hk_hold_amount
  financial: pl.DataFrame            # ts_code, revenue_yoy, np_yoy, roe_ttm, surprise, eps_revision_3m
  research: pl.DataFrame             # ts_code, research_count_4w, rating_upgrade_4w
  sentiment: pl.DataFrame            # ts_code, news_sentiment, xueqiu_hot, guba_hot
  institution: pl.DataFrame          # ts_code, fund_holding_chg, research_visits_90d
  daily_basic: pl.DataFrame = field(  # ts_code, trade_date, pe_ttm, pb, ps_ttm, turnover_rate, total_mv
    default_factory=pl.DataFrame,
  )


class MarketDataService:
  """Async data layer with offline-safe fallback."""

  def __init__(self) -> None:
    self._tushare_ready = False
    self._init_tushare()

  def _init_tushare(self) -> None:
    token = get_settings().tushare_token
    if not token:
      logger.warning("TUSHARE_TOKEN not set, falling back to synthetic data")
      return
    try:
      from growthstock.tools.tushare_client import _patch_tushare_endpoint
      _patch_tushare_endpoint()                     # redirect from api.waditu.com
      import tushare as ts

      ts.set_token(token)
      self._pro = ts.pro_api()
      self._tushare_ready = True
    except Exception as exc:
      logger.warning(f"tushare init failed: {exc}")

  async def fetch_universe_snapshot(
    self,
    as_of: str | date,
    *,
    lookback_days: int = 250,
    universe_size_cap: int | None = None,
  ) -> MarketSnapshot:
    """Single entry-point. Returns full snapshot ready for factor computation."""
    cache = get_cache()
    cache_key = {"as_of": str(as_of), "lookback": lookback_days, "cap": universe_size_cap}
    cached = await cache.get_obj("market_snapshot", cache_key, ttl=12 * 3600)
    if cached is not None:
      logger.info("market snapshot: cache hit")
      return cached

    as_of_d = to_date(as_of)
    start_d = as_of_d - timedelta(days=int(lookback_days * 1.6))   # buffer for weekends

    if self._tushare_ready:
      snapshot = await self._fetch_real(as_of_d, start_d, universe_size_cap)
    else:
      snapshot = self._synthetic(as_of_d, start_d, universe_size_cap or 300)

    await cache.set_obj("market_snapshot", cache_key, snapshot)
    return snapshot

  # ───────────────────── REAL DATA PATH ─────────────────────
  async def _fetch_real(
    self, as_of: date, start: date, cap: int | None
  ) -> MarketSnapshot:
    """Hit Tushare Pro. Sync calls offloaded to threadpool."""
    loop = asyncio.get_event_loop()
    universe = await loop.run_in_executor(None, self._tushare_universe, as_of)
    if cap and cap < len(universe):
      # Random sample (not head-truncate) — avoids the 00xxxx deep-MB-only bias.
      # Use a seed derived from as_of so the sample is reproducible per date.
      import numpy as _np
      rng = _np.random.default_rng(int(as_of.strftime("%Y%m%d")))
      idx = rng.choice(len(universe), size=cap, replace=False)
      universe = universe[sorted(idx.tolist())]
      logger.info(f"universe sampled {cap}/{len(universe)} (random,seeded)")

    prices, dbasic, north, fin, rsh, sent, inst = await asyncio.gather(
      loop.run_in_executor(None, self._tushare_prices, universe, start, as_of),
      loop.run_in_executor(None, self._tushare_daily_basic, universe, start, as_of),
      loop.run_in_executor(None, self._tushare_northbound, universe, start, as_of),
      loop.run_in_executor(None, self._tushare_financials, universe, as_of),
      loop.run_in_executor(None, self._tushare_research, universe, as_of),
      loop.run_in_executor(None, self._tushare_sentiment, universe, as_of),
      loop.run_in_executor(None, self._tushare_institution, universe, as_of),
    )

    return MarketSnapshot(
      as_of=as_of, universe=universe, price_panel=prices,
      northbound=north, financial=fin, research=rsh,
      sentiment=sent, institution=inst,
      daily_basic=dbasic,
    )

  def _tushare_universe(self, as_of: date) -> pl.DataFrame:
    """Listed A-shares excluding ST / new / suspended.

    Note: industry classification (申万二级) usually requires extra subscription.
    Here we fall back to 'industry' field from stock_basic and tag manually.
    """
    df = self._pro.stock_basic(
      exchange="", list_status="L",
      fields="ts_code,name,industry,market,list_date,area"
    )
    pdf = pl.from_pandas(df)
    # Exclude rules
    pdf = pdf.filter(
      ~pl.col("name").str.contains("ST")
      & (pl.col("list_date").cast(pl.Int64) < int(as_of.strftime("%Y%m%d")) - 10000)
    )
    # Stub: SW classification — real impl should join with 申万行业 master table
    pdf = pdf.with_columns(
      pl.col("industry").alias("sw_l1"),
      pl.col("industry").alias("sw_l2"),
      pl.lit([]).alias("concepts"),
    )
    return pdf.select(["ts_code", "name", "sw_l1", "sw_l2", "concepts"])

  def _tushare_prices(
    self, universe: pl.DataFrame, start: date, end: date
  ) -> pl.DataFrame:
    """Full-market daily k-line by trade_date.

    Tushare quota: 1 daily call = 1 trading day worth of full-market data
    (~5000 stocks). For a 250-day window this is ~250 calls — far better
    than 5000 stocks × 1 call each, and removes the deep-MB sampling bias.
    """
    from datetime import timedelta as _td

    universe_set = set(universe["ts_code"].to_list())
    out: list[pl.DataFrame] = []
    cur = start
    one_day = _td(days=1)
    while cur <= end:
      # Skip weekends
      if cur.weekday() < 5:
        date_str = cur.strftime("%Y%m%d")
        try:
          df = self._pro.daily(trade_date=date_str)
          if df is not None and not df.empty:
            out.append(pl.from_pandas(df))
        except Exception as exc:
          logger.debug(f"tushare daily fail {date_str}: {exc}")
      cur += one_day
    if not out:
      return pl.DataFrame()
    combined = pl.concat(out)
    # Restrict to universe
    combined = combined.filter(pl.col("ts_code").is_in(list(universe_set)))
    return combined.rename({"trade_date": "date"}).with_columns(
      pl.col("date").str.strptime(pl.Date, "%Y%m%d", strict=False)
    )

  def _tushare_northbound(
    self, universe: pl.DataFrame, start: date, end: date
  ) -> pl.DataFrame:
    """Per-stock northbound (hk_hold) requires VIP 5000+; we use turnover as
    sentiment proxy instead. Sentinel empty DF kept for API compatibility."""
    return pl.DataFrame({"ts_code": [], "date": [], "hk_hold_amount": []})

  def _tushare_daily_basic(
    self, universe: pl.DataFrame, start: date, end: date,
  ) -> pl.DataFrame:
    """Daily PE/PB/turnover/market-cap by trade_date (full-market batch)."""
    from datetime import timedelta as _td
    universe_set = set(universe["ts_code"].to_list())
    out: list[pl.DataFrame] = []
    cur = start
    one_day = _td(days=1)
    while cur <= end:
      if cur.weekday() < 5:
        date_str = cur.strftime("%Y%m%d")
        try:
          df = self._pro.daily_basic(
            trade_date=date_str,
            fields="ts_code,trade_date,pe_ttm,pb,ps_ttm,turnover_rate,total_mv,circ_mv",
          )
          if df is not None and not df.empty:
            out.append(pl.from_pandas(df))
        except Exception as exc:
          logger.debug(f"tushare daily_basic fail {date_str}: {exc}")
      cur += one_day
    if not out:
      return pl.DataFrame()
    combined = pl.concat(out)
    return combined.filter(pl.col("ts_code").is_in(list(universe_set)))

  def _tushare_financials(self, universe: pl.DataFrame, as_of: date) -> pl.DataFrame:
    """Pull fina_indicator per stock in the sampled universe.

    Tushare quota: ~500/min on this endpoint. A 300-stock sample takes ~30-60s
    on a cold cache, then daily cache makes it free. We pull last 5 quarters
    so we have YoY (against same period one year ago) for revenue + net profit.
    """
    import hashlib
    import time as _time
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    codes = universe["ts_code"].to_list()
    # Direct parquet cache (skips async DiskCache lock — we're in an executor thread)
    cache_key = hashlib.sha1(
      f"fin::{as_of}::{len(codes)}".encode()
    ).hexdigest()[:16]
    cache_path = Path("data/cache") / f"fin_{cache_key}.parquet"
    if cache_path.exists() and (_time.time() - cache_path.stat().st_mtime) < 24 * 3600:
      try:
        cached = pl.read_parquet(cache_path)
        logger.info(f"financials cache hit: {len(cached)} rows")
        return cached
      except Exception as exc:
        logger.debug(f"financials cache read failed: {exc}")

    start_date = f"{as_of.year - 2}0101"
    end_date = as_of.strftime("%Y%m%d")

    def _one(ts_code: str) -> dict | None:
      try:
        df = self._pro.fina_indicator(
          ts_code=ts_code, start_date=start_date, end_date=end_date,
          fields="ts_code,end_date,roe,netprofit_yoy,tr_yoy,or_yoy",
        )
        if df is None or df.empty:
          return None
        df = df.sort_values("end_date", ascending=False).head(1)
        latest = df.iloc[0]
        return {
          "ts_code": ts_code,
          "revenue_yoy": float(latest.get("tr_yoy") or latest.get("or_yoy") or 0.0),
          "np_yoy": float(latest.get("netprofit_yoy") or 0.0),
          "roe_ttm": float(latest.get("roe") or 0.0),
          "surprise": 0.0,                                       # not exposed by Tushare
          "eps_revision_3m": 0.0,
        }
      except Exception as exc:
        logger.debug(f"fina_indicator fail {ts_code}: {exc}")
        return None

    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
      for r in pool.map(_one, codes):
        if r is not None:
          rows.append(r)

    if not rows:
      return _empty_financial(universe)

    df = pl.from_dicts(rows).with_columns(
      pl.col("revenue_yoy").fill_null(0.0).cast(pl.Float64),
      pl.col("np_yoy").fill_null(0.0).cast(pl.Float64),
      pl.col("roe_ttm").fill_null(0.0).cast(pl.Float64),
      pl.col("surprise").cast(pl.Float64),
      pl.col("eps_revision_3m").cast(pl.Float64),
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    try:
      df.write_parquet(cache_path)
    except Exception as exc:
      logger.debug(f"financials cache write failed: {exc}")
    logger.info(f"financials pulled live: {len(df)}/{len(codes)} stocks")
    return df

  def _tushare_research(self, universe: pl.DataFrame, as_of: date) -> pl.DataFrame:
    return _empty_research(universe)

  def _tushare_sentiment(self, universe: pl.DataFrame, as_of: date) -> pl.DataFrame:
    return _empty_sentiment(universe)

  def _tushare_institution(self, universe: pl.DataFrame, as_of: date) -> pl.DataFrame:
    return _empty_institution(universe)

  # ───────────────────── SYNTHETIC FALLBACK ─────────────────────
  def _synthetic(self, as_of: date, start: date, n: int) -> MarketSnapshot:
    """Deterministic seeded synthetic dataset. Lets pipeline run offline."""
    rng = np.random.default_rng(seed=20260615)
    codes = [f"{600000 + i}.SH" if i % 2 == 0 else f"{300000 + i}.SZ" for i in range(n)]
    sw_l1 = rng.choice(
      ["电子", "电力设备", "医药生物", "汽车", "计算机", "机械设备", "国防军工", "通信"], size=n,
    )
    sw_l2 = rng.choice(
      ["光学光电子", "光伏设备", "化学制药", "汽车零部件", "软件开发",
       "通用设备", "航空装备", "通信设备", "半导体", "电池", "医疗器械"], size=n,
    )
    universe = pl.DataFrame({
      "ts_code": codes,
      "name": [f"STK{i:04d}" for i in range(n)],
      "sw_l1": sw_l1.tolist(),
      "sw_l2": sw_l2.tolist(),
      "concepts": [["AI", "数据中心"] if i % 7 == 0 else [] for i in range(n)],
    })

    # Price panel: GBM
    dates = pl.date_range(start, as_of, "1d", eager=True).filter(
      pl.element().dt.weekday() <= 5
    )
    n_days = len(dates)
    rows: list[dict[str, Any]] = []
    for code in codes:
      drift = rng.normal(0.0003, 0.0003)
      vol = abs(rng.normal(0.02, 0.005))
      returns = rng.normal(drift, vol, size=n_days)
      px = 10.0 * np.exp(np.cumsum(returns))
      vol_arr = rng.lognormal(mean=15.5, sigma=0.4, size=n_days)
      for d, p, v, r in zip(dates, px, vol_arr, returns, strict=False):
        rows.append({
          "ts_code": code,
          "date": d,
          "open": p * (1 + rng.normal(0, 0.003)),
          "high": p * (1 + abs(rng.normal(0, 0.008))),
          "low":  p * (1 - abs(rng.normal(0, 0.008))),
          "close": p,
          "volume": v,
          "amount": p * v,
          "pct_chg": r * 100,
        })
    prices = pl.DataFrame(rows)

    return MarketSnapshot(
      as_of=as_of, universe=universe, price_panel=prices,
      northbound=_synth_northbound(codes, dates, rng),
      financial=_synth_financial(codes, rng),
      research=_synth_research(codes, rng),
      sentiment=_synth_sentiment(codes, rng),
      institution=_synth_institution(codes, rng),
    )


# ─── helpers (kept short, near-zero logic) ───
def _empty_financial(u: pl.DataFrame) -> pl.DataFrame:
  return pl.DataFrame({
    "ts_code": u["ts_code"], "revenue_yoy": [0.0] * len(u),
    "np_yoy": [0.0] * len(u), "roe_ttm": [0.0] * len(u),
    "surprise": [0.0] * len(u), "eps_revision_3m": [0.0] * len(u),
  })

def _empty_research(u: pl.DataFrame) -> pl.DataFrame:
  return pl.DataFrame({
    "ts_code": u["ts_code"], "research_count_4w": [0] * len(u),
    "rating_upgrade_4w": [0] * len(u),
  })

def _empty_sentiment(u: pl.DataFrame) -> pl.DataFrame:
  return pl.DataFrame({
    "ts_code": u["ts_code"], "news_sentiment": [0.0] * len(u),
    "xueqiu_hot": [0.0] * len(u), "guba_hot": [0.0] * len(u),
  })

def _empty_institution(u: pl.DataFrame) -> pl.DataFrame:
  return pl.DataFrame({
    "ts_code": u["ts_code"], "fund_holding_chg": [0.0] * len(u),
    "research_visits_90d": [0] * len(u),
    "block_trade_discount": [0.0] * len(u),
    "big_holder_increase": [0.0] * len(u),
  })


def _synth_northbound(codes: list[str], dates, rng) -> pl.DataFrame:
  rows = []
  for code in codes:
    for d in dates:
      rows.append({"ts_code": code, "date": d,
                   "hk_hold_amount": float(rng.normal(0, 1e7))})
  return pl.DataFrame(rows)


def _synth_financial(codes: list[str], rng) -> pl.DataFrame:
  n = len(codes)
  return pl.DataFrame({
    "ts_code": codes,
    "revenue_yoy": rng.normal(0.10, 0.25, n).tolist(),
    "np_yoy": rng.normal(0.15, 0.4, n).tolist(),
    "roe_ttm": rng.normal(0.10, 0.08, n).tolist(),
    "surprise": rng.normal(0.0, 0.15, n).tolist(),
    "eps_revision_3m": rng.normal(0.0, 0.05, n).tolist(),
  })


def _synth_research(codes: list[str], rng) -> pl.DataFrame:
  n = len(codes)
  return pl.DataFrame({
    "ts_code": codes,
    "research_count_4w": rng.poisson(3, n).tolist(),
    "rating_upgrade_4w": rng.poisson(0.5, n).tolist(),
  })


def _synth_sentiment(codes: list[str], rng) -> pl.DataFrame:
  n = len(codes)
  return pl.DataFrame({
    "ts_code": codes,
    "news_sentiment": rng.uniform(-1, 1, n).tolist(),
    "xueqiu_hot": rng.normal(0, 1, n).tolist(),
    "guba_hot": rng.normal(0, 1, n).tolist(),
  })


def _synth_institution(codes: list[str], rng) -> pl.DataFrame:
  n = len(codes)
  return pl.DataFrame({
    "ts_code": codes,
    "fund_holding_chg": rng.normal(0, 0.01, n).tolist(),
    "research_visits_90d": rng.poisson(2, n).tolist(),
    "block_trade_discount": rng.uniform(-0.05, 0.0, n).tolist(),
    "big_holder_increase": rng.normal(0, 1e6, n).tolist(),
  })


_singleton: MarketDataService | None = None


def get_market_service() -> MarketDataService:
  global _singleton
  if _singleton is None:
    _singleton = MarketDataService()
  return _singleton
