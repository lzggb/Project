"""Factor synthesis: dynamic IC-based weighting + cold-start static fallback.

Also implements cross-sectional rank correlation de-duplication: when two
factors emit ranks with |Spearman ρ| above a threshold (default 0.5), the
lower-weighted one is halved to avoid double-counting the same underlying
signal (e.g., momentum vs technical MA-alignment).
"""

from __future__ import annotations

from functools import reduce

import polars as pl

from growthstock.config import get_stage_config
from growthstock.utils.logger import logger


def softmax_positive(scores: dict[str, float]) -> dict[str, float]:
  """Negative scores → 0; positive scores → normalized to sum to 1."""
  pos = {k: max(0.0, v) for k, v in scores.items()}
  total = sum(pos.values())
  if total <= 0:
    return {k: 1.0 / len(scores) for k in scores}
  return {k: v / total for k, v in pos.items()}


def _saturate(score: float, low: float = 0.15, high: float = 0.85) -> float:
  """Clamp score into [0, 1] with saturation outside [low, high].

  Below ``low`` → 0 (fully bear). Above ``high`` → 1 (fully bull). Linear
  inside. This prevents the continuous blend from "wasting" alpha when the
  market is unambiguously in one regime: a score of 0.87 should mean full
  bull, not "74% bull mixed with 26% neutral".
  """
  if score <= low:
    return 0.0
  if score >= high:
    return 1.0
  return (score - low) / (high - low)


def _blend_three_point(
  factor: str,
  bear_w: dict[str, float],
  neutral_w: dict[str, float],
  bull_w: dict[str, float],
  score: float,
) -> float:
  """Piece-wise linear interpolation through three anchor weight sets, with
  saturation in the extreme zones so confident regimes get full commitment.

  Anchors (post-saturation):
    score ≤ low   → 100% bear_w
    score = 0.5   → 100% neutral_w
    score ≥ high  → 100% bull_w
  """
  bw = float(bear_w.get(factor, neutral_w.get(factor, 0.0)))
  nw = float(neutral_w.get(factor, 0.0))
  uw = float(bull_w.get(factor, neutral_w.get(factor, 0.0)))
  s = _saturate(score)
  if s <= 0.5:
    t = s * 2.0                          # 0..1 across [0, 0.5]
    return (1.0 - t) * bw + t * nw
  t = (s - 0.5) * 2.0                    # 0..1 across [0.5, 1.0]
  return (1.0 - t) * nw + t * uw


def select_regime_weights(
  static_weights: dict[str, float],
  enabled_factors: list[str],
  regime_score: float | None = None,
) -> tuple[dict[str, float], str]:
  """Continuously blend factor weights across bear/neutral/bull anchors.

  ``static_weights`` is the neutral anchor; ``weights_by_regime.bull|bear`` are
  the extreme anchors. Returns ``(weights, label)`` where ``label`` is a
  *descriptive* tag (bull/neutral/bear) derived from the configured thresholds,
  for logging only — the actual weights are a smooth function of the score.
  """
  cfg = get_stage_config("stage1")["factors"]
  ra_cfg = cfg.get("regime_aware", {}) or {}
  if not ra_cfg.get("enabled", False) or regime_score is None:
    return {f: static_weights.get(f, 0.0) for f in enabled_factors}, "neutral"

  bull_th = float(ra_cfg.get("bull_threshold", 0.75))
  bear_th = float(ra_cfg.get("bear_threshold", 0.25))
  by_regime = cfg.get("weights_by_regime", {}) or {}
  bull_w = by_regime.get("bull") or static_weights
  bear_w = by_regime.get("bear") or static_weights

  blended = {
    f: _blend_three_point(f, bear_w, static_weights, bull_w, float(regime_score))
    for f in enabled_factors
  }

  # Renormalize so weights still sum to 1.0 — the anchor sets themselves are
  # already normalized, but linear blends of them can drift by float noise.
  total = sum(blended.values()) or 1.0
  blended = {k: v / total for k, v in blended.items()}

  if regime_score >= bull_th:
    label = "bull"
  elif regime_score <= bear_th:
    label = "bear"
  else:
    label = "neutral"
  return blended, label


def compute_dynamic_weights(
  ic_history: dict[str, list[float]] | None,
  enabled_factors: list[str],
  static_weights: dict[str, float],
) -> dict[str, float]:
  """If sufficient IC history exists, use IC-weighted softmax; else static."""
  cfg = get_stage_config("stage1")["factors"]["dynamic"]
  if not cfg.get("enabled", True) or not ic_history:
    return {f: static_weights.get(f, 1.0 / len(enabled_factors)) for f in enabled_factors}

  min_ic = cfg.get("min_ic_threshold", 0.02)
  smoothing = cfg.get("weight_smoothing", 0.7)

  recent_ics = {f: (sum(ic_history.get(f, [])) / max(1, len(ic_history.get(f, []))))
                for f in enabled_factors}
  recent_ics = {f: ic if ic >= min_ic else 0.0 for f, ic in recent_ics.items()}

  dyn = softmax_positive(recent_ics)
  static_w = {f: static_weights.get(f, 1.0 / len(enabled_factors)) for f in enabled_factors}
  blended = {
    f: smoothing * dyn.get(f, 0.0) + (1 - smoothing) * static_w[f]
    for f in enabled_factors
  }
  total = sum(blended.values()) or 1.0
  return {f: w / total for f, w in blended.items()}


def _dedupe_by_correlation(
  joined: pl.DataFrame,
  weights: dict[str, float],
  threshold: float,
  penalty: float,
) -> dict[str, float]:
  """Halve (×penalty) the lower-weighted factor in any high-ρ pair.

  Operates on the *current snapshot's* cross-sectional ranks — that's a proxy
  for IC correlation when no IC history exists. With history available a more
  principled approach (rolling rank-IC matrix) would replace this; for now
  this is the cheapest signal we can compute online.
  """
  factors = list(weights.keys())
  if len(factors) < 2:
    return dict(weights)

  # Spearman ρ from rank columns; ties get average ranks.
  ranks = joined.select([
    pl.col(f).rank(method="average").alias(f) for f in factors
  ])
  arr = ranks.to_numpy()
  n = len(factors)
  if arr.shape[0] < 5:
    return dict(weights)
  import numpy as np
  corr = np.corrcoef(arr, rowvar=False)
  if corr.ndim == 0:
    return dict(weights)

  adjusted = dict(weights)
  for i in range(n):
    for j in range(i + 1, n):
      rho = float(corr[i, j])
      if abs(rho) < threshold:
        continue
      a, b = factors[i], factors[j]
      loser = b if adjusted[a] >= adjusted[b] else a
      new_w = adjusted[loser] * penalty
      logger.info(
        f"factor correlation ρ({a},{b})={rho:+.2f} ≥ {threshold} → "
        f"penalize {loser} weight {adjusted[loser]:.2f} → {new_w:.2f}"
      )
      adjusted[loser] = new_w
  return adjusted


def synthesize_hot_score(
  factor_dfs: dict[str, pl.DataFrame],
  weights: dict[str, float],
  universe: pl.DataFrame,
) -> pl.DataFrame:
  """Join all factor DFs on ts_code, weighted sum, normalize to 0-100.

  Drops factors with ≥70% of rows being zero (stub data) — their weight is
  redistributed across the remaining factors so a meaningful signal still
  comes through even when, say, 4/7 factors are placeholders.

  When ``factors.correlation_dedup`` is enabled (default on), the surviving
  factors' weights are further adjusted by :func:`_dedupe_by_correlation`.
  """
  if not factor_dfs:
    return universe.with_columns(pl.lit(0.0).alias("hot_score"))

  # Detect stub factors (mostly zero) and zero their weight; renormalize.
  effective_weights: dict[str, float] = {}
  for f, df in factor_dfs.items():
    base_w = float(weights.get(f, 0.0))
    if df.is_empty() or f not in df.columns:
      continue
    col = df[f].drop_nulls()
    if len(col) == 0:
      continue
    nonzero = float((col.abs() > 1e-9).sum()) / max(1, len(col))
    if nonzero < 0.30:
      logger.warning(f"factor[{f}] only {nonzero:.0%} non-zero — DROPPED from synthesis")
      continue
    effective_weights[f] = base_w
  total_w = sum(effective_weights.values()) or 1.0
  effective_weights = {k: v / total_w for k, v in effective_weights.items()}
  used_factors = list(effective_weights.keys())
  if not used_factors:
    logger.warning("all factors stub — hot_score will be uniform 50")
    return universe.with_columns(pl.lit(50.0).alias("hot_score"))

  dfs = [factor_dfs[f] for f in used_factors]
  joined = reduce(lambda a, b: a.join(b, on="ts_code", how="outer_coalesce"), dfs)
  joined = joined.fill_null(0.0)

  dedup_cfg = (
    get_stage_config("stage1")["factors"].get("correlation_dedup", {}) or {}
  )
  if dedup_cfg.get("enabled", True):
    threshold = float(dedup_cfg.get("threshold", 0.5))
    penalty = float(dedup_cfg.get("penalty", 0.5))
    effective_weights = _dedupe_by_correlation(
      joined.select(used_factors), effective_weights, threshold, penalty,
    )
    # Renormalize after penalties so weights still sum to 1.0.
    total_w = sum(effective_weights.values()) or 1.0
    effective_weights = {k: v / total_w for k, v in effective_weights.items()}

  exprs = [
    (effective_weights[f] * pl.col(f)).alias(f"_w_{f}")
    for f in used_factors
  ]
  joined = joined.with_columns(exprs)
  joined = joined.with_columns(
    pl.sum_horizontal([f"_w_{f}" for f in used_factors]).alias("composite_raw"),
  )

  # Min-max to 0..100
  lo, hi = joined["composite_raw"].min(), joined["composite_raw"].max()
  if hi is None or lo is None or hi == lo:
    joined = joined.with_columns(pl.lit(50.0).alias("hot_score"))
  else:
    joined = joined.with_columns(
      ((pl.col("composite_raw") - lo) / (hi - lo) * 100).alias("hot_score")
    )

  result = universe.join(joined, on="ts_code", how="left").with_columns(
    pl.col("hot_score").fill_null(0.0)
  )
  logger.info(
    f"synthesized hot_score for {len(result)} stocks; "
    f"effective weights ({len(used_factors)}/{len(factor_dfs)}): "
    f"{ {k: round(v, 2) for k, v in effective_weights.items()} }"
  )
  return result
