"""Sentiment factor: research count + rating upgrades + news/social heat."""

from __future__ import annotations

import polars as pl

from growthstock.stages.stage1_hotspot.factors._common import normalize
from growthstock.tools.market_data import MarketSnapshot


def compute_sentiment(snapshot: MarketSnapshot) -> pl.DataFrame:
  rsh, sent = snapshot.research, snapshot.sentiment
  if rsh.is_empty() or sent.is_empty():
    return pl.DataFrame({"ts_code": [], "sentiment": []})

  df = rsh.join(sent, on="ts_code", how="inner").with_columns(
    (
      0.30 * normalize(pl.col("research_count_4w").cast(pl.Float64))
      + 0.25 * normalize(pl.col("rating_upgrade_4w").cast(pl.Float64))
      + 0.20 * normalize(pl.col("news_sentiment"))
      + 0.15 * normalize(pl.col("xueqiu_hot"))
      + 0.10 * normalize(pl.col("guba_hot"))
    ).alias("sentiment")
  )
  return df.select(["ts_code", "sentiment"])
