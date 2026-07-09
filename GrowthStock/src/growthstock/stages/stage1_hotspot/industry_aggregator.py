"""Industry aggregator: from per-stock hot_score → industry ranking + concept boost."""

from __future__ import annotations

import polars as pl

from growthstock.config import get_stage_config
from growthstock.schemas import HotStock
from growthstock.stages.stage1_hotspot.persistence import (
  compute_persistence_multipliers,
  record_top_n,
)
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


def _apply_partial(base: dict, target: dict, strength: float) -> dict:
  """Recursively apply ``target`` overrides on top of ``base`` with weight
  ``strength`` (0..1). At strength=0 the result equals base; at strength=1
  numeric keys are fully replaced. Discrete (str/bool) keys flip at
  ``strength >= 0.5``.
  """
  result = dict(base)
  for k, v in target.items():
    bv = base.get(k)
    if isinstance(v, dict) and isinstance(bv, dict):
      result[k] = _apply_partial(bv, v, strength)
    elif isinstance(v, (int, float)) and isinstance(bv, (int, float)):
      result[k] = (1.0 - strength) * bv + strength * v
    else:
      result[k] = v if strength >= 0.5 else bv
  return result


def _apply_regime_overrides(
  cfg: dict, regime_label: str, regime_score: float | None = None,
) -> dict:
  """Smoothly merge regime overrides onto the base industry config.

  When ``regime_score`` is provided, the bull/bear override blocks are blended
  with the base via :func:`_apply_partial`:
    score 0.0 → full bear_overrides
    score 0.5 → base unchanged (neutral)
    score 1.0 → full bull_overrides

  Falls back to label-based overrides when ``regime_score`` is missing (so
  callers without the smoothed score still get the legacy behavior).
  """
  ra_cfg = cfg.get("regime_aware", {}) or {}
  if not ra_cfg.get("enabled", False):
    return cfg

  if regime_score is None:
    key = f"{regime_label}_overrides"
    overrides = ra_cfg.get(key) or {}
    if not overrides:
      return cfg
    return _apply_partial(cfg, overrides, 1.0)

  # Saturate so confident regimes get full override; mirrors factor weights.
  raw = max(0.0, min(1.0, float(regime_score)))
  low, high = 0.15, 0.85
  if raw <= low:
    s = 0.0
  elif raw >= high:
    s = 1.0
  else:
    s = (raw - low) / (high - low)
  if s <= 0.5:
    target = ra_cfg.get("bear_overrides") or {}
    strength = (0.5 - s) * 2.0           # 0..1 from neutral toward bear
  else:
    target = ra_cfg.get("bull_overrides") or {}
    strength = (s - 0.5) * 2.0           # 0..1 from neutral toward bull
  if not target or strength <= 0.0:
    return cfg
  return _apply_partial(cfg, target, strength)


def aggregate_to_industry(
  scored_df: pl.DataFrame,
  earnings_df: pl.DataFrame,
  top_n: int,
  excluded: list[str] | None = None,
  as_of_date: str | None = None,
  regime_label: str = "neutral",
  regime_score: float | None = None,
) -> list[str]:
  """Score SW level-2 industries.

  Formula:  ``industry_score = w_top * top10_mean
                              + w_breadth * breadth_pct
                              + w_concept * concept_avg``
  where ``breadth_pct`` is the % of stocks in the industry with hot_score above
  a breadth threshold. Breadth guards against the "single-leader manipulation"
  failure mode where 1-2 龙头 monopolize the top-10 mean while the rest of the
  industry languishes — a stale or rotation-prone signal.
  """
  cfg = _apply_regime_overrides(
    get_stage_config("stage1")["industry"], regime_label, regime_score=regime_score,
  )
  if regime_score is not None:
    logger.info(
      f"industry filter regime={regime_label} score={regime_score:.2f} "
      f"(continuous blend)"
    )
  elif regime_label != "neutral":
    logger.info(f"industry filter regime={regime_label} overrides applied")
  excluded = set(excluded or [])

  joined = scored_df.join(earnings_df, on="ts_code", how="left").fill_null(0.0)

  # Quality gate uses hot_score threshold (not the Tushare-stub `surprise`).
  # Industries need ≥3 stocks with hot_score > 60 to pass.
  per_industry = (
    joined.sort(["sw_l2", "hot_score"], descending=[False, True])
          .group_by("sw_l2", maintain_order=True)
          .head(10)
          .group_by("sw_l2")
          .agg([
            pl.col("hot_score").mean().alias("top10_mean"),
            (pl.col("hot_score") > 60).sum().alias("quality_stocks"),
            pl.len().alias("n_stocks"),
          ])
  )

  # Breadth — % of stocks in each industry above `breadth_threshold`.
  # Computed on the FULL stock universe per industry, not just top-10.
  breadth_thr = float(cfg.get("breadth_threshold", 55.0))
  breadth_df = (
    joined.group_by("sw_l2")
          .agg([
            (pl.col("hot_score") > breadth_thr).sum().alias("hot_count"),
            pl.len().alias("total_count"),
          ])
          .with_columns(
            (
              pl.col("hot_count").cast(pl.Float64)
              / pl.col("total_count").cast(pl.Float64).clip(lower_bound=1.0)
              * 100.0
            ).alias("breadth_pct")
          )
          .select(["sw_l2", "breadth_pct"])
  )
  per_industry = per_industry.join(breadth_df, on="sw_l2", how="left").with_columns(
    pl.col("breadth_pct").fill_null(0.0)
  )

  if cfg.get("concept_boost", True):
    # Boost industries with hot concepts
    concept_boost = (
      joined.filter(pl.col("concepts").list.len() > 0)
            .group_by("sw_l2")
            .agg(pl.col("hot_score").mean().alias("concept_avg"))
    )
    per_industry = per_industry.join(concept_boost, on="sw_l2", how="left").with_columns(
      pl.col("concept_avg").fill_null(0.0)
    )
  else:
    per_industry = per_industry.with_columns(pl.lit(0.0).alias("concept_avg"))

  # Weighted composite. Weights normally sum to ~1.0 but we don't enforce it —
  # operators can over-emphasize breadth by tuning the YAML.
  w_top = float(cfg.get("top10_weight", 0.7))
  w_breadth = float(cfg.get("breadth_weight", 0.2))
  w_concept = float(cfg.get("concept_weight", 0.1))
  per_industry = per_industry.with_columns(
    (
      w_top * pl.col("top10_mean")
      + w_breadth * pl.col("breadth_pct")
      + w_concept * pl.col("concept_avg")
    ).alias("industry_score")
  )

  # Quality gates: ≥N high-hot stocks AND a floor on top10_mean AND a breadth
  # floor. Each catches a different failure mode (weak mass vs strong龙头-only
  # vs lots-of-mediocre-stocks). Hard floors are the lever to drop "non-hot"
  # industries entirely.
  min_q = int(cfg.get("min_quality_stocks", 0))
  min_top10 = float(cfg.get("min_top10_mean", 0.0))
  min_breadth_pct = float(cfg.get("min_breadth", 0.0)) * 100.0
  filtered = per_industry.filter(
    (pl.col("quality_stocks") >= min_q)
    & (pl.col("top10_mean") >= min_top10)
    & (pl.col("breadth_pct") >= min_breadth_pct)
  )
  if filtered.is_empty():
    logger.warning(
      f"industry quality gate produced 0 industries "
      f"(min_quality_stocks={min_q}, min_top10_mean={min_top10}, "
      f"min_breadth={min_breadth_pct / 100.0:.2f}); "
      f"falling back to top10_mean-only filter"
    )
    filtered = per_industry.filter(pl.col("top10_mean") >= min_top10)
    if filtered.is_empty():
      logger.warning("hard floor still empty — returning full unfiltered set")
      filtered = per_industry

  # KG-aware boost: industries with real supply-chain data (KG edges) get a
  # strong score lift. This avoids selecting "水运/塑料/超市连锁" generic
  # SW-L2 baskets that have no upstream data downstream.
  kg_industries_count = _get_kg_industries_count()
  edge_min = int(cfg.get("kg_min_edges", 3))
  if kg_industries_count and cfg.get("kg_membership_boost", True):
    bonus_per_edge = float(cfg.get("kg_bonus_per_edge", 1.5))
    bonus_cap = float(cfg.get("kg_bonus_cap", 50.0))

    def _industry_bonus(name: str) -> float:
      edges = kg_industries_count.get(name, 0)
      if edges < edge_min:
        return 0.0
      return min(bonus_cap, edges * bonus_per_edge)

    filtered = filtered.with_columns(
      pl.col("sw_l2").map_elements(_industry_bonus, return_dtype=pl.Float64)
        .alias("kg_bonus")
    ).with_columns(
      (pl.col("industry_score") + pl.col("kg_bonus")).alias("industry_score"),
    )
    # Also apply the bonus to the raw per_industry set so kg_floor back-fill
    # (which may pull from names dropped by the quality gate) has a comparable
    # score column.
    per_industry = per_industry.with_columns(
      pl.col("sw_l2").map_elements(_industry_bonus, return_dtype=pl.Float64)
        .alias("kg_bonus")
    ).with_columns(
      (pl.col("industry_score") + pl.col("kg_bonus")).alias("industry_score"),
    )

  # Persistence multiplier — reward stable / improving industries, mildly
  # penalize one-day wonders. Applied AFTER KG bonus so it modulates the final
  # score, not just the raw stock-quality score.
  pers_cfg = cfg.get("persistence", {}) or {}
  if pers_cfg.get("enabled", True) and as_of_date:
    candidate_names = filtered["sw_l2"].to_list()
    multipliers = compute_persistence_multipliers(
      candidate_names,
      as_of=to_date(as_of_date),
      lookback_days=int(pers_cfg.get("lookback_days", 10)),
      new_entry_penalty=float(pers_cfg.get("new_entry_penalty", 0.8)),
      trend_boost=float(pers_cfg.get("trend_boost", 1.2)),
      min_appearances_for_stable=int(pers_cfg.get("min_appearances_for_stable", 2)),
    )
    filtered = filtered.with_columns(
      pl.col("sw_l2").map_elements(
        lambda n: multipliers.get(n, 1.0), return_dtype=pl.Float64,
      ).alias("persistence_mult")
    ).with_columns(
      (pl.col("industry_score") * pl.col("persistence_mult")).alias("industry_score")
    )

  ranked_full = (
    filtered.sort("industry_score", descending=True)
            .filter(~pl.col("sw_l2").is_in(list(excluded)))
  )
  industries = ranked_full.head(top_n)["sw_l2"].to_list()

  # KG-floor guarantee: when Stage 1 factors are noisy (e.g. missing
  # sentiment/institution data on early as_of dates) the ranker can select
  # SW-L2 industries that have no KG supply-chain coverage — Stage 2 then
  # returns zero candidates and the whole rebalance produces 0 picks. Ensure
  # top-N contains at least `kg_floor_min` industries with ≥`kg_min_edges` KG
  # edges by back-filling from per_industry (pre-quality-gate). This way even
  # when the quality gate drops all tech names, we can still fall back to them.
  kg_floor_min = int(cfg.get("kg_floor_min", 0))
  if kg_floor_min > 0 and kg_industries_count:
    kg_covered = {n for n, c in kg_industries_count.items() if c >= edge_min}
    n_covered_in_top = sum(1 for n in industries if n in kg_covered)
    needed = kg_floor_min - n_covered_in_top
    if needed > 0:
      # Pull the highest-scoring KG-covered industries not yet included.
      # Source is per_industry (pre-quality-gate) so we can still recover tech
      # names even when the gate produced 0 industries.
      backfill_pool = (
        per_industry.filter(pl.col("sw_l2").is_in(list(kg_covered)))
                    .filter(~pl.col("sw_l2").is_in(industries))
                    .filter(~pl.col("sw_l2").is_in(list(excluded)))
                    .sort("industry_score", descending=True)["sw_l2"]
                    .to_list()
      )
      backfill = backfill_pool[:needed]
      if backfill:
        # Replace the lowest-ranked non-KG picks with the KG back-fills.
        non_kg = [n for n in industries if n not in kg_covered]
        drop = non_kg[-len(backfill):] if non_kg else []
        industries = [n for n in industries if n not in drop] + backfill
        logger.info(
          f"kg-floor: back-filled {len(backfill)} KG-covered industries "
          f"({backfill}); dropped {drop}"
        )

  logger.info(f"industry ranker selected: {industries}")

  # Persist the final top-N so future runs can compute persistence multipliers.
  if pers_cfg.get("enabled", True) and as_of_date and industries:
    record_top_n(industries, as_of_date)
  return industries


def _get_kg_industries_count() -> dict[str, int]:
  """Snapshot the current KG industry → edge-count map. Safe / non-throwing."""
  try:
    from growthstock.kg import get_kg_store
    kg = get_kg_store()
    counts: dict[str, int] = {}
    edges = getattr(kg, "_edges", {})           # noqa: SLF001
    for e in edges.values():
      counts[e.downstream_industry] = counts.get(e.downstream_industry, 0) + 1
    return counts
  except Exception as exc:
    logger.debug(f"kg industry count unavailable: {exc}")
    return {}


def materialize_hot_stocks(
  scored_df: pl.DataFrame,
  factor_dfs: dict[str, pl.DataFrame],
  top_n: int = 50,
) -> list[HotStock]:
  """Convert ranked DF to list[HotStock] objects."""
  # Attach individual factor values
  out_df = scored_df.sort("hot_score", descending=True).head(top_n)
  for f, df in factor_dfs.items():
    if df.is_empty():
      continue                                # avoid null-type join failure
    out_df = out_df.join(df, on="ts_code", how="left", suffix=f"_{f}")
    if f in out_df.columns and f"{f}_right" in out_df.columns:
      out_df = out_df.drop(f"{f}_right")

  from growthstock.explain import hot_stock_rationale
  from growthstock.schemas import FactorBreakdown

  hot_stocks: list[HotStock] = []
  for row in out_df.iter_rows(named=True):
    breakdown_data = {
      f: float(row.get(f) or 0.0) for f in factor_dfs.keys()
    }
    hs = HotStock(
      ts_code=row["ts_code"],
      name=row.get("name") or row["ts_code"],
      industry_l1=row.get("sw_l1") or "",
      industry_l2=row.get("sw_l2") or "",
      concept_tags=row.get("concepts") or [],
      hot_score=float(row["hot_score"]),
      quant_score=float(row["hot_score"]),
      factor_breakdown=FactorBreakdown(**breakdown_data),
    )
    text, drivers = hot_stock_rationale(hs)
    hs.rationale = text
    hs.rationale_drivers = drivers
    hot_stocks.append(hs)
  return hot_stocks
