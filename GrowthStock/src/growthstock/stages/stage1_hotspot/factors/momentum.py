"""Momentum factor — persistence-only, no reversal contamination.

Reversal (oversold-bounce) is handled by :mod:`factors.reversal` as a separate
factor with its own (low) weight. Splitting them keeps the momentum signal
clean: 3M/6M-skip-1M aligned moves with risk-adjusted strength, *without* the
1M return component that historically caused 顶部追涨 → 急速回调 traps.
"""

from __future__ import annotations

import polars as pl

from growthstock.stages.stage1_hotspot.factors._common import (
  latest_n_per_code,
  normalize,
  return_n_days,
)
from growthstock.tools.market_data import MarketSnapshot


def compute_momentum(snapshot: MarketSnapshot) -> pl.DataFrame:
  """Return DF: ts_code, momentum (z-scored persistence composite)."""
  px = snapshot.price_panel
  if px.is_empty():
    return pl.DataFrame({"ts_code": [], "momentum": []})

  ret_1m = return_n_days(px, 20)               # only to derive 6M-excl-1M
  ret_3m = return_n_days(px, 60)
  ret_6m = return_n_days(px, 120)

  # Risk-adjusted: 3M return / 60d vol of daily returns
  vol_60 = (
    latest_n_per_code(px, 60)
    .group_by("ts_code")
    .agg(pl.col("pct_chg").std().alias("vol_60d"))
  )

  df = (
    ret_1m.join(ret_3m, on="ts_code", how="outer_coalesce")
          .join(ret_6m, on="ts_code", how="outer_coalesce")
          .join(vol_60, on="ts_code", how="outer_coalesce")
  )
  df = df.with_columns(
    # Classic CRSP momentum: 6M minus most recent 1M (skips reversal zone).
    (pl.col("ret_120d") - pl.col("ret_20d")).alias("ret_6m_excl_1m"),
    (pl.col("ret_60d") / (pl.col("vol_60d") + 1e-6)).alias("risk_adj"),
  )

  # Persistence composite — drops the raw ret_20d term so a stock that ran up
  # over the last month doesn't automatically score high.
  df = df.with_columns(
    (
      0.35 * normalize(pl.col("ret_60d"))
      + 0.30 * normalize(pl.col("ret_6m_excl_1m"))
      + 0.35 * normalize(pl.col("risk_adj"))
    ).alias("momentum")
  )
  return df.select(["ts_code", "momentum"])
