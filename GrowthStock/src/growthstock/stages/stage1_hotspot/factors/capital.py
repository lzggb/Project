"""Capital flow factor: amount surge + turnover surge + northbound (HK-connect) buy.

Northbound (陆股通) net buy is the highest-quality flow signal we have access to
when Tushare VIP is provisioned. When the per-stock hk_hold panel is empty
(common: requires 5000+ VIP), the factor degrades to amount + turnover only and
redistributes the weight via :func:`factor_synthesis.synthesize_hot_score`'s
stub-detection.
"""

from __future__ import annotations

import polars as pl

from growthstock.stages.stage1_hotspot.factors._common import latest_n_per_code, normalize
from growthstock.tools.market_data import MarketSnapshot


def compute_capital(snapshot: MarketSnapshot) -> pl.DataFrame:
  """Capital flow composite. Falls back gracefully if sources are missing."""
  px = snapshot.price_panel
  if px.is_empty():
    return pl.DataFrame({"ts_code": [], "capital": []})

  recent_volume = (
    latest_n_per_code(px, 5)
    .group_by("ts_code")
    .agg(pl.col("amount").sum().alias("amt_5d"))
  )
  baseline_volume = (
    latest_n_per_code(px, 60)
    .group_by("ts_code")
    .agg(pl.col("amount").sum().alias("amt_60d"))
  )

  df = recent_volume.join(baseline_volume, on="ts_code", how="left").with_columns(
    (pl.col("amt_5d") / (pl.col("amt_60d") / 12 + 1.0)).alias("amt_surge"),
  )

  # Turnover surge from daily_basic (real Tushare data).
  basic = getattr(snapshot, "daily_basic", pl.DataFrame())
  if not basic.is_empty() and "turnover_rate" in basic.columns:
    sorted_basic = basic.sort(["ts_code", "trade_date"], descending=[False, True])
    turnover_5d = (
      sorted_basic.group_by("ts_code", maintain_order=True).head(5)
      .group_by("ts_code").agg(pl.col("turnover_rate").mean().alias("turn_5d"))
    )
    turnover_60d = (
      sorted_basic.group_by("ts_code", maintain_order=True).head(60)
      .group_by("ts_code").agg(pl.col("turnover_rate").mean().alias("turn_60d"))
    )
    df = (
      df.join(turnover_5d, on="ts_code", how="left")
        .join(turnover_60d, on="ts_code", how="left")
        .with_columns(
          (pl.col("turn_5d") / (pl.col("turn_60d") + 1e-6)).fill_null(0.0)
          .alias("turnover_surge"),
        )
    )
  else:
    df = df.with_columns(pl.lit(0.0).alias("turnover_surge"))

  # Northbound (陆股通) net-buy surge — institutional / overseas flow signal.
  # Series shape: ts_code, date, hk_hold_amount (CNY held by 陆股通).
  # 5d change vs the 60d magnitude baseline keeps the ratio scale-invariant
  # across mega-cap (high baseline) vs small-cap (low baseline) names.
  nb = getattr(snapshot, "northbound", pl.DataFrame())
  if not nb.is_empty() and "hk_hold_amount" in nb.columns:
    nb_sorted = nb.sort(["ts_code", "date"], descending=[False, True])
    nb_last5 = (
      nb_sorted.group_by("ts_code", maintain_order=True).head(5)
      .group_by("ts_code").agg([
        pl.col("hk_hold_amount").first().alias("hk_last"),
        pl.col("hk_hold_amount").last().alias("hk_5d_ago"),
      ])
      .with_columns(
        (pl.col("hk_last") - pl.col("hk_5d_ago")).alias("nb_5d_change")
      )
    )
    nb_last60 = (
      nb_sorted.group_by("ts_code", maintain_order=True).head(60)
      .group_by("ts_code").agg(
        pl.col("hk_hold_amount").abs().mean().alias("nb_60d_mag")
      )
    )
    df = (
      df.join(nb_last5.select(["ts_code", "nb_5d_change"]), on="ts_code", how="left")
        .join(nb_last60, on="ts_code", how="left")
        .with_columns(
          (
            pl.col("nb_5d_change").fill_null(0.0)
            / (pl.col("nb_60d_mag").fill_null(0.0) + 1.0)
          ).alias("northbound_flow")
        )
    )
  else:
    df = df.with_columns(pl.lit(0.0).alias("northbound_flow"))

  df = df.with_columns(
    (
      0.40 * normalize(pl.col("amt_surge"))
      + 0.35 * normalize(pl.col("turnover_surge"))
      + 0.25 * normalize(pl.col("northbound_flow"))
    ).alias("capital")
  )
  return df.select(["ts_code", "capital"])
