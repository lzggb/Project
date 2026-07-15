"""Technical factor: soft MA alignment + breakout proximity + RSI sweet spot.

Previously this was a binary indicator (only ~14% of universe non-zero) and
got auto-dropped by the stub detector. The new design is continuous so most
stocks get a non-trivial score and the factor actually contributes signal.

Components:
  - MA stack score  : how far above MA20/60/120 the price sits (winsorized)
  - Breakout proximity: distance to 60-day high (0=at high, 1=20% below)
  - RSI sweet spot  : peak at RSI 55-70 (momentum without being overbought)
"""

from __future__ import annotations

import polars as pl

from growthstock.stages.stage1_hotspot.factors._common import (
  latest_n_per_code,
  normalize,
)
from growthstock.tools.market_data import MarketSnapshot


def _rsi(closes: list[float], period: int = 14) -> float:
  """Wilder RSI on a daily close series. Returns 50 on too-short input."""
  if len(closes) < period + 1:
    return 50.0
  gains: list[float] = []
  losses: list[float] = []
  for i in range(1, len(closes)):
    diff = closes[i] - closes[i - 1]
    if diff >= 0:
      gains.append(diff)
      losses.append(0.0)
    else:
      gains.append(0.0)
      losses.append(-diff)
  # Initial smoothed average
  avg_gain = sum(gains[:period]) / period
  avg_loss = sum(losses[:period]) / period
  for g, l in zip(gains[period:], losses[period:], strict=False):
    avg_gain = (avg_gain * (period - 1) + g) / period
    avg_loss = (avg_loss * (period - 1) + l) / period
  if avg_loss < 1e-9:
    return 100.0
  rs = avg_gain / avg_loss
  return 100.0 - 100.0 / (1.0 + rs)


def _rsi_zone_score(rsi: float) -> float:
  """Triangular reward centered on RSI 55-70 (momentum but not overbought).

  - RSI ≤ 30 → 0 (oversold, no buy signal)
  - RSI 30-55 → linear ramp 0 → 1.0
  - RSI 55-70 → 1.0 (sweet spot)
  - RSI 70-85 → linear decay 1.0 → 0.3 (overbought)
  - RSI ≥ 85 → 0.2 (extreme, fade)
  """
  if rsi <= 30:
    return 0.0
  if rsi <= 55:
    return (rsi - 30) / 25
  if rsi <= 70:
    return 1.0
  if rsi <= 85:
    return 1.0 - (rsi - 70) / 15 * 0.7
  return 0.2


def compute_technical(snapshot: MarketSnapshot) -> pl.DataFrame:
  px = snapshot.price_panel
  if px.is_empty():
    return pl.DataFrame({"ts_code": [], "technical": []})

  recent = latest_n_per_code(px, 120).sort(["ts_code", "date"])

  agg = (
    recent.group_by("ts_code")
          .agg([
            pl.col("close").last().alias("last"),
            pl.col("close").tail(20).mean().alias("ma20"),
            pl.col("close").tail(60).mean().alias("ma60"),
            pl.col("close").tail(120).mean().alias("ma120"),
            pl.col("close").tail(60).max().alias("hi_60"),
            pl.col("close").tail(20).alias("closes_20"),
          ])
  )

  # Soft MA stack: weighted distance over the stack (not binary alignment)
  agg = agg.with_columns(
    ((pl.col("last") / pl.col("ma20") - 1.0).clip(-0.3, 0.3)).alias("d20"),
    ((pl.col("ma20") / pl.col("ma60") - 1.0).clip(-0.3, 0.3)).alias("d60"),
    ((pl.col("ma60") / pl.col("ma120") - 1.0).clip(-0.3, 0.3)).alias("d120"),
    ((pl.col("hi_60") - pl.col("last")) / pl.col("hi_60")).clip(0.0, 0.5)
      .alias("dist_to_high"),
  )

  # Breakout proximity: 1.0 at 60-day high, 0.0 at ≥20% below
  agg = agg.with_columns(
    (1.0 - pl.col("dist_to_high") / 0.20).clip(0.0, 1.0).alias("breakout_score"),
  )

  # MA stack score: sum of pairwise gaps, normalized
  agg = agg.with_columns(
    (
      (pl.col("d20") + pl.col("d60") + pl.col("d120")) / 0.9 + 0.5
    ).clip(0.0, 1.0).alias("ma_stack_score"),
  )

  # RSI computed in pure Python because Polars rolling window edge cases
  # interact badly with Wilder smoothing. Vectorized via apply.
  rsi_zones: list[float] = []
  for closes in agg["closes_20"].to_list():
    rsi_val = _rsi([float(c) for c in closes], period=14)
    rsi_zones.append(_rsi_zone_score(rsi_val))
  agg = agg.with_columns(pl.Series("rsi_zone", rsi_zones))

  agg = agg.with_columns(
    (
      0.40 * pl.col("ma_stack_score")
      + 0.35 * pl.col("breakout_score")
      + 0.25 * pl.col("rsi_zone")
    ).alias("technical_raw"),
  )

  # Normalize across the universe so technical contributes a comparable
  # 0-1 scale to other factors (winsorized z-score → minmax).
  agg = agg.with_columns(normalize(pl.col("technical_raw")).alias("technical"))
  return agg.select(["ts_code", "technical"])
