"""Vol-Price factor: amount surge + Amihud illiquidity (inverse) + low vol bonus."""

from __future__ import annotations

import polars as pl

from growthstock.stages.stage1_hotspot.factors._common import latest_n_per_code, normalize
from growthstock.tools.market_data import MarketSnapshot


def compute_volprice(snapshot: MarketSnapshot) -> pl.DataFrame:
  px = snapshot.price_panel
  if px.is_empty():
    return pl.DataFrame({"ts_code": [], "volprice": []})

  recent = (
    latest_n_per_code(px, 20)
    .group_by("ts_code")
    .agg([
      pl.col("amount").sum().alias("amt_20d"),
      pl.col("pct_chg").std().alias("vol_20d"),
      (pl.col("pct_chg").abs() / (pl.col("amount") + 1.0)).mean().alias("amihud_raw"),
    ])
  )
  base = (
    latest_n_per_code(px, 60)
    .group_by("ts_code")
    .agg(pl.col("amount").sum().alias("amt_60d"))
  )
  df = recent.join(base, on="ts_code", how="left").with_columns(
    (pl.col("amt_20d") * 3 / (pl.col("amt_60d") + 1.0)).alias("vol_surge"),
    (-pl.col("amihud_raw").log()).alias("amihud_inverse"),
  )
  df = df.with_columns(
    (
      0.40 * normalize(pl.col("vol_surge"))
      + 0.30 * normalize(pl.col("amihud_inverse"))
      + 0.30 * normalize(-pl.col("vol_20d"))   # lower vol → bonus
    ).alias("volprice")
  )
  return df.select(["ts_code", "volprice"])
