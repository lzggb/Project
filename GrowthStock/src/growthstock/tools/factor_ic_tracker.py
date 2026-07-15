"""Factor IC (Information Coefficient) tracker — P1.2/P2 prerequisite.

Each completed backtest produces a record per (rebalance_date, factor) of:
  - Spearman rank IC between factor score and forward 30/60/90-day return
  - n_companies, hit_rate, mean_excess_return of top-quintile picks

Records persist to data/cache/factor_ic_history.parquet (append-only).
Stage 3 weight_profiles consult this table to:
  - Down-weight factors whose 90-day IC has decayed below 0.05
  - Up-weight factors whose recent 30-day IC > 0.15
  - Bayesian update keeps history mass so a single bad month doesn't flip weights
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable

import numpy as np
import polars as pl

from growthstock.config import DATA_DIR
from growthstock.utils.logger import logger


_IC_PATH = DATA_DIR / "cache" / "factor_ic_history.parquet"
_FACTORS = ("exposure", "elasticity", "moat", "growth")
_HORIZONS = (30, 60, 90)


@dataclass(frozen=True)
class ICRecord:
  rebalance_date: date
  factor: str
  horizon_days: int
  ic_rank: float                              # Spearman rank IC [-1, 1]
  n_companies: int
  top_quintile_excess: float                  # top-20% vs bottom-20% return diff
  industry: str = "ALL"                       # cross-industry by default


def _spearman_rank_ic(x: np.ndarray, y: np.ndarray) -> float:
  """Rank-based correlation. Tolerant to ties via average-rank."""
  if len(x) < 5 or len(y) < 5 or len(x) != len(y):
    return 0.0
  rx = _rank_with_ties(x)
  ry = _rank_with_ties(y)
  rx -= rx.mean()
  ry -= ry.mean()
  denom = float(np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))
  if denom < 1e-9:
    return 0.0
  return float((rx * ry).sum() / denom)


def _rank_with_ties(a: np.ndarray) -> np.ndarray:
  order = np.argsort(a, kind="mergesort")
  ranks = np.empty_like(order, dtype=float)
  ranks[order] = np.arange(len(a))
  # average rank within tied runs
  i = 0
  n = len(a)
  while i < n:
    j = i
    while j + 1 < n and a[order[j + 1]] == a[order[i]]:
      j += 1
    if j > i:
      avg = (i + j) / 2
      for k in range(i, j + 1):
        ranks[order[k]] = avg
    i = j + 1
  return ranks


def compute_ic_records(
  rebalance_date: date,
  factor_scores: dict[str, dict[str, float]],
  forward_returns: dict[int, dict[str, float]],
) -> list[ICRecord]:
  """Build IC records for one rebalance date.

  Args:
    rebalance_date: T0 of the period
    factor_scores: {factor_name: {ts_code: score_at_T0}}
    forward_returns: {horizon_days: {ts_code: ret_T0_to_T0+h}}
  """
  records: list[ICRecord] = []
  for fname in _FACTORS:
    scores_map = factor_scores.get(fname) or {}
    for h in _HORIZONS:
      ret_map = forward_returns.get(h) or {}
      common = sorted(set(scores_map.keys()) & set(ret_map.keys()))
      if len(common) < 5:
        continue
      xs = np.array([scores_map[t] for t in common], dtype=float)
      ys = np.array([ret_map[t] for t in common], dtype=float)
      ic = _spearman_rank_ic(xs, ys)
      # Top-quintile excess: rank by score, top 20% mean vs bottom 20% mean
      n = len(xs)
      q = max(1, n // 5)
      order = np.argsort(-xs)                  # high → low
      top_mean = float(ys[order[:q]].mean())
      bot_mean = float(ys[order[-q:]].mean())
      records.append(ICRecord(
        rebalance_date=rebalance_date, factor=fname, horizon_days=h,
        ic_rank=ic, n_companies=n, top_quintile_excess=top_mean - bot_mean,
      ))
  return records


def append_ic_records(records: Iterable[ICRecord]) -> None:
  """Append to the persistent parquet, creating the file on first write."""
  rows = [
    {
      "rebalance_date": r.rebalance_date.isoformat(),
      "factor": r.factor, "horizon_days": r.horizon_days,
      "ic_rank": r.ic_rank, "n_companies": r.n_companies,
      "top_quintile_excess": r.top_quintile_excess, "industry": r.industry,
    }
    for r in records
  ]
  if not rows:
    return
  new_df = pl.DataFrame(rows)
  _IC_PATH.parent.mkdir(parents=True, exist_ok=True)
  if _IC_PATH.exists():
    try:
      existing = pl.read_parquet(_IC_PATH)
      combined = pl.concat([existing, new_df], how="diagonal_relaxed")
      combined.write_parquet(_IC_PATH)
    except Exception as exc:
      logger.warning(f"IC parquet read failed, overwriting: {exc}")
      new_df.write_parquet(_IC_PATH)
  else:
    new_df.write_parquet(_IC_PATH)
  logger.info(f"factor_ic_tracker: appended {len(rows)} records → {_IC_PATH}")


def load_recent_ic_summary(
  lookback_periods: int = 6, horizon_days: int = 90,
) -> dict[str, dict]:
  """Read history → return per-factor stats over the most recent N periods.

  Returns {factor: {mean_ic, decay_ic (vs prior period), n_samples}}.
  """
  if not _IC_PATH.exists():
    return {}
  try:
    df = pl.read_parquet(_IC_PATH).filter(pl.col("horizon_days") == horizon_days)
  except Exception:
    return {}
  if df.is_empty():
    return {}
  # Sort and take the most recent N per factor
  out: dict[str, dict] = {}
  for fname in _FACTORS:
    sub = df.filter(pl.col("factor") == fname).sort(
      "rebalance_date", descending=True,
    ).head(lookback_periods)
    if sub.is_empty():
      continue
    ic_vals = sub["ic_rank"].to_list()
    mean_ic = float(np.mean(ic_vals))
    decay_ic = float(ic_vals[0] - ic_vals[-1]) if len(ic_vals) >= 2 else 0.0
    out[fname] = {
      "mean_ic": mean_ic,
      "decay_ic": decay_ic,
      "n_samples": len(ic_vals),
      "latest_ic": float(ic_vals[0]),
    }
  return out


def bayesian_weight_update(
  baseline_weights: dict[str, float],
  ic_summary: dict[str, dict],
  *,
  prior_weight: float = 0.65,
  ic_scale: float = 4.0,
) -> dict[str, float]:
  """Blend baseline (yaml prior) with IC-driven posterior.

  posterior_weight ∝ exp(IC * scale). Combined with prior → sums to 1.0.
  prior_weight = 0.65 means baseline keeps 65% of the influence,
  IC reshuffle owns 35%.
  """
  if not ic_summary:
    return dict(baseline_weights)

  factors = list(baseline_weights.keys())
  # Posterior — exp(ic * scale) so high IC factor gets more weight
  posterior_raw: dict[str, float] = {}
  for f in factors:
    ic = ic_summary.get(f, {}).get("mean_ic", 0.0)
    posterior_raw[f] = math.exp(ic * ic_scale)
  total = sum(posterior_raw.values()) or 1.0
  posterior = {f: posterior_raw[f] / total for f in factors}

  # Blend prior + posterior
  blended = {
    f: prior_weight * baseline_weights[f] + (1 - prior_weight) * posterior[f]
    for f in factors
  }
  total_b = sum(blended.values()) or 1.0
  return {f: blended[f] / total_b for f in factors}
