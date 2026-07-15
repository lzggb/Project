"""Industry prosperity nowcasting — P2 forward indicator layer.

Stage 3 elasticity X variable currently uses SW peer mean revenue YoY from
historical quarters. That's *backward-looking* — by the time Q3 results land,
Q4 has begun. This module produces a *forward-looking* nowcast by combining
30-day-window high-frequency indicators:

  - capital_inflow:   change in SW peer pool's mean turnover_rate (vs 60d baseline)
  - tender_activity:  count of large public tenders matching the industry in 60d
  - price_momentum:   SW peer pool's mean price return z-score (60d window)
  - signal_resonance: Stage 0 signal count from past 30 days for this industry

Output: a single nowcast_growth ∈ [-0.5, +1.0] representing the next-quarter
mean revenue YoY surprise vs trend. Fused into IndustryProsperity at
data_prep_node time.

Persisted to data/cache/industry_nowcast.parquet (24h TTL).
"""

from __future__ import annotations

import hashlib
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from growthstock.config import DATA_DIR
from growthstock.tools.market_data import get_market_service
from growthstock.tools.sw_membership import members_for_kg
from growthstock.utils.logger import logger


_CACHE_DIR = DATA_DIR / "cache"
_TTL = 24 * 3600
_MAX_PEERS = 25


def _cache_path(industry: str, as_of: date) -> Path:
  k = hashlib.sha1(f"nowcast::{industry}::{as_of}".encode()).hexdigest()[:16]
  return _CACHE_DIR / f"nowcast_{k}.parquet"


async def nowcast_industry(
  industry: str,
  as_of: date,
  *,
  raw_signals: list | None = None,
) -> dict[str, float]:
  """Compute a forward 30-90 day prosperity nowcast for one industry.

  Returns {"nowcast_growth": float, "capital_inflow": float,
            "tender_activity": float, "price_momentum": float,
            "signal_resonance": float, "confidence": float}.
  Best-effort — degrades to neutral 0.0 nowcast when data missing.
  """
  cache = _cache_path(industry, as_of)
  if cache.exists() and (time.time() - cache.stat().st_mtime) < _TTL:
    try:
      df = pl.read_parquet(cache)
      if not df.is_empty():
        row = df.row(0, named=True)
        return {k: float(v) for k, v in row.items()}
    except Exception as exc:
      logger.debug(f"nowcast cache fail: {exc}")

  members = members_for_kg(industry)
  if members.is_empty():
    return _neutral()
  peers = members["ts_code"].to_list()[:_MAX_PEERS]

  svc = get_market_service()
  try:
    snapshot = await svc.fetch_universe_snapshot(
      str(as_of), lookback_days=120, universe_size_cap=None,
    )
  except Exception as exc:
    logger.debug(f"nowcast snapshot fail: {exc}")
    return _neutral()

  px = snapshot.price_panel
  basic = getattr(snapshot, "daily_basic", pl.DataFrame())
  if px.is_empty():
    return _neutral()

  px_peers = px.filter(pl.col("ts_code").is_in(peers))
  capital_inflow = _capital_inflow_signal(basic, peers) if not basic.is_empty() else 0.0
  price_momentum = _price_momentum_signal(px_peers)
  tender_activity = _tender_count(raw_signals or [], industry)
  signal_resonance = _resonance_count(raw_signals or [], industry)

  # Combine into a single nowcast: weighted z-score → ratio
  raw_score = (
    0.35 * capital_inflow
    + 0.30 * price_momentum
    + 0.20 * tender_activity
    + 0.15 * signal_resonance
  )
  # Map to growth_yoy_surprise (-0.5 = -50% vs trend, +1.0 = +100% vs trend)
  nowcast_growth = float(np.clip(raw_score * 0.5, -0.5, 1.0))

  confidence = min(
    1.0,
    0.5
    + (0.2 if not basic.is_empty() else 0.0)
    + (0.1 if not px_peers.is_empty() else 0.0)
    + (0.1 if (raw_signals or []) else 0.0)
    + (0.1 if len(peers) >= 5 else 0.0),
  )

  out = {
    "nowcast_growth": nowcast_growth,
    "capital_inflow": float(capital_inflow),
    "price_momentum": float(price_momentum),
    "tender_activity": float(tender_activity),
    "signal_resonance": float(signal_resonance),
    "confidence": float(confidence),
  }
  try:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pl.DataFrame([out]).write_parquet(cache)
  except Exception as exc:
    logger.debug(f"nowcast cache write fail: {exc}")
  return out


def _neutral() -> dict[str, float]:
  return {
    "nowcast_growth": 0.0, "capital_inflow": 0.0,
    "price_momentum": 0.0, "tender_activity": 0.0,
    "signal_resonance": 0.0, "confidence": 0.0,
  }


def _capital_inflow_signal(basic: pl.DataFrame, peers: list[str]) -> float:
  """30-day mean turnover_rate vs 90-day baseline, z-scored."""
  if basic.is_empty() or "turnover_rate" not in basic.columns:
    return 0.0
  sub = basic.filter(pl.col("ts_code").is_in(peers))
  if sub.is_empty():
    return 0.0
  sorted_basic = sub.sort(["ts_code", "trade_date"], descending=[False, True])
  recent = (
    sorted_basic.group_by("ts_code", maintain_order=True).head(30)
    .group_by("ts_code").agg(pl.col("turnover_rate").mean().alias("recent"))
  )
  baseline = (
    sorted_basic.group_by("ts_code", maintain_order=True).head(90)
    .group_by("ts_code").agg(pl.col("turnover_rate").mean().alias("baseline"))
  )
  merged = recent.join(baseline, on="ts_code", how="inner")
  ratios = merged.with_columns(
    ((pl.col("recent") / (pl.col("baseline") + 1e-6)) - 1.0).alias("ratio"),
  )["ratio"].to_list()
  if not ratios:
    return 0.0
  mean = float(np.mean(ratios))
  # Cap to [-1, +1] before mapping into nowcast
  return float(np.clip(mean * 2.0, -1.0, 1.0))


def _price_momentum_signal(px: pl.DataFrame) -> float:
  """60-day mean log-return z-score across peer pool."""
  if px.is_empty():
    return 0.0
  px_sorted = px.sort(["ts_code", "date"], descending=[False, True])
  recent = (
    px_sorted.group_by("ts_code", maintain_order=True).head(60)
    .group_by("ts_code").agg(pl.col("pct_chg").mean().alias("avg_ret"))
  )
  vals = recent["avg_ret"].drop_nulls().to_list()
  if not vals:
    return 0.0
  mean = float(np.mean(vals)) / 100.0                # pct to ratio
  # Scale: +2%/day → +1.0 signal; -2%/day → -1.0
  return float(np.clip(mean * 50.0, -1.0, 1.0))


def _tender_count(raw_signals: list, industry: str) -> float:
  """Score from tender signals mentioning this industry; cap at 3 hits → 1.0."""
  if not raw_signals:
    return 0.0
  matches = 0
  for s in raw_signals:
    if getattr(getattr(s, "source", None), "value", "") != "tender":
      continue
    text = (
      getattr(s, "title", "") + " " + getattr(s, "content", "")
      + " " + str(getattr(s, "raw_metrics", {}))
    )
    if industry in text or industry.split("/")[0].strip() in text:
      matches += 1
  return float(min(1.0, matches / 3.0))


def _resonance_count(raw_signals: list, industry: str) -> float:
  """Count of any Stage 0 signals mentioning this industry; cap at 5 → 1.0."""
  if not raw_signals:
    return 0.0
  matches = 0
  for s in raw_signals:
    text = (
      getattr(s, "title", "") + " " + getattr(s, "content", "")
    )
    if industry in text or industry.split("/")[0].strip() in text:
      matches += 1
  return float(min(1.0, matches / 5.0))
