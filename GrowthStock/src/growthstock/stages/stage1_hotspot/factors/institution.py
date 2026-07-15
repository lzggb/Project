"""Institution factor: fund holding change + research visits + block trade + insider."""

from __future__ import annotations

import polars as pl

from growthstock.stages.stage1_hotspot.factors._common import normalize
from growthstock.tools.market_data import MarketSnapshot


def compute_institution(snapshot: MarketSnapshot) -> pl.DataFrame:
  inst = snapshot.institution
  if inst.is_empty():
    return pl.DataFrame({"ts_code": [], "institution": []})

  df = inst.with_columns(
    (
      0.35 * normalize(pl.col("fund_holding_chg"))
      + 0.25 * normalize(pl.col("research_visits_90d").cast(pl.Float64))
      + 0.20 * normalize(-pl.col("block_trade_discount"))   # less negative = better
      + 0.20 * normalize(pl.col("big_holder_increase"))
    ).alias("institution")
  )
  return df.select(["ts_code", "institution"])
