"""Earnings driver factor: revenue YoY + np YoY + earnings surprise + EPS revision."""

from __future__ import annotations

import polars as pl

from growthstock.stages.stage1_hotspot.factors._common import normalize
from growthstock.tools.market_data import MarketSnapshot


def compute_earnings(snapshot: MarketSnapshot) -> pl.DataFrame:
  fin = snapshot.financial
  if fin.is_empty():
    return pl.DataFrame({"ts_code": [], "earnings": []})

  df = fin.with_columns(
    (
      0.25 * normalize(pl.col("revenue_yoy"))
      + 0.25 * normalize(pl.col("np_yoy"))
      + 0.20 * normalize(pl.col("surprise"))
      + 0.20 * normalize(pl.col("eps_revision_3m"))
      + 0.10 * normalize(pl.col("roe_ttm"))
    ).alias("earnings")
  )
  return df.select(["ts_code", "earnings"])
