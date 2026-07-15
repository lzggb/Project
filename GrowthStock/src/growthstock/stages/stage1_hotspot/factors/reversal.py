"""Reversal factor — oversold-bounce signal, only active on extreme drawdowns.

Pairs with the momentum factor:
  - momentum captures trends 3M/6M skip-1M (no recent-month chase).
  - reversal captures the *opposite* — names down in the bottom quintile over
    1M that have started bouncing in the last 5d.

Designed with a *low default weight* (0.05) so it doesn't dominate hot_score;
its job is to keep a few oversold-bounce names eligible without polluting the
trend signal. Outside the extreme-drawdown regime the factor outputs 0.
"""

from __future__ import annotations

import polars as pl

from growthstock.stages.stage1_hotspot.factors._common import (
  normalize,
  return_n_days,
)
from growthstock.tools.market_data import MarketSnapshot


# Threshold quantile for "extreme drawdown". 0.20 = bottom quintile of 1M ret.
DRAWDOWN_QUANTILE = 0.20


def compute_reversal(snapshot: MarketSnapshot) -> pl.DataFrame:
  """Return DF: ts_code, reversal (z-scored oversold-bounce score)."""
  px = snapshot.price_panel
  if px.is_empty():
    return pl.DataFrame({"ts_code": [], "reversal": []})

  ret_1m = return_n_days(px, 20)
  ret_5d = return_n_days(px, 5)

  df = (
    ret_1m.join(ret_5d, on="ts_code", how="outer_coalesce")
          .fill_null(0.0)
  )

  # Bottom-quintile drawdown threshold (cross-sectional, single snapshot).
  q = df["ret_20d"].quantile(DRAWDOWN_QUANTILE)
  if q is None:
    return pl.DataFrame({"ts_code": df["ts_code"], "reversal": [0.0] * len(df)})

  # Raw score: strength of 5d bounce, but ONLY for names in the extreme
  # drawdown bucket AND currently bouncing positive. Everything else → 0.
  df = df.with_columns(
    pl.when((pl.col("ret_20d") <= q) & (pl.col("ret_5d") > 0))
      .then(pl.col("ret_5d"))
      .otherwise(0.0)
      .alias("reversal_raw")
  )
  df = df.with_columns(normalize(pl.col("reversal_raw")).alias("reversal"))
  return df.select(["ts_code", "reversal"])
