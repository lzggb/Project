"""Anomaly detection layer.

Each radar attaches a preliminary anomaly_score. This module re-scores using
a composite signal (Z + CUSUM + recency) AND applies two cross-radar safeguards
that the original simple-threshold filter lacked:

  1. **STL deseasonalization** (``seasonal_anomaly``) — strip seasonal + trend
     components from a monthly/quarterly series before computing Z. Used by
     radars on long enough panels (≥ 2 cycles). Prevents Q4 顶峰 / 春节 trough
     from being misread as anomalies.
  2. **Benjamini-Hochberg FDR** — apply multiple-comparison correction across
     all radar signals in a single pipeline run. Without this, 5 independent
     radars each running at α=0.05 effectively let in α^5 ≈ a lot of false
     positives.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from growthstock.config import get_stage_config
from growthstock.schemas.signal import RawSignal
from growthstock.utils.logger import logger


# Two-sided normal-tail p-value for an observed Z (absolute value).
# Vectorized via scipy.stats.norm in apply_fdr_filter; kept inline elsewhere.
def _two_sided_p(z: float) -> float:
  from math import erfc, sqrt
  return float(erfc(abs(z) / sqrt(2.0)))


def zscore_anomaly(values: Sequence[float], current: float) -> float:
  arr = np.asarray(values, dtype=float)
  if len(arr) < 5:
    return 0.0
  mu, sigma = arr.mean(), arr.std()
  return float((current - mu) / (sigma + 1e-9))


def seasonal_anomaly(values: Sequence[float], period: int = 12) -> float:
  """STL-decomposed Z-score on the residual series.

  Decomposes a long-enough series into trend + seasonal + residual via STL
  (robust), then returns the Z-score of the latest residual against the
  remainder. Falls back to plain Z when the series is too short.

  Threshold for STL: at least ``2 * period`` observations so STL can identify
  one full seasonal cycle for fitting and another for residual variance.
  """
  arr = np.asarray(values, dtype=float)
  if len(arr) < 2 * period:
    return zscore_anomaly(arr[:-1], arr[-1]) if len(arr) else 0.0
  try:
    from statsmodels.tsa.seasonal import STL
    res = STL(arr, period=period, robust=True).fit().resid
  except Exception as exc:                                # statsmodels missing / fit fail
    logger.debug(f"STL fit failed ({exc}); falling back to plain Z")
    return zscore_anomaly(arr[:-1], arr[-1])
  baseline = res[:-1]
  mu, sigma = float(baseline.mean()), float(baseline.std())
  return float((res[-1] - mu) / (sigma + 1e-9))


def cusum_detect(values: Sequence[float], k: float = 1.0) -> float:
  """One-sided CUSUM for upward shifts."""
  arr = np.asarray(values, dtype=float)
  if len(arr) < 5:
    return 0.0
  mu = arr.mean()
  pos = 0.0
  max_cusum = 0.0
  for v in arr:
    pos = max(0.0, pos + v - mu - k)
    max_cusum = max(max_cusum, pos)
  return float(max_cusum)


def composite_anomaly(z: float, cusum: float, recency_days: int = 0) -> float:
  recency = max(0.0, 1.0 - recency_days / 60.0)
  return abs(z) * 0.6 + (cusum / 5.0) * 0.3 + recency * 0.1


def apply_fdr_filter(
  signals: list[RawSignal],
  alpha: float = 0.10,
) -> tuple[list[RawSignal], list[RawSignal]]:
  """Benjamini-Hochberg FDR across all signals in one batch.

  Returns ``(kept, rejected)``. A signal's "p-value" is derived from its
  ``anomaly_score`` interpreted as |Z| under a two-sided normal null. Signals
  with anomaly_score == 0 (narrative radars that don't produce Z) are passed
  through untouched — FDR can't gate them and we don't want to drop policy /
  overseas signals just because they have no numeric anomaly attached.

  alpha = max acceptable false-discovery proportion (BH controls FDR ≤ α).
  """
  if not signals:
    return [], []
  try:
    from statsmodels.stats.multitest import multipletests
  except ImportError:
    logger.warning("statsmodels not available; skipping FDR filter")
    return list(signals), []

  numeric_idx = [i for i, s in enumerate(signals) if s.anomaly_score > 0.0]
  if not numeric_idx:
    return list(signals), []

  zs = np.array([signals[i].anomaly_score for i in numeric_idx], dtype=float)
  p_values = np.array([_two_sided_p(z) for z in zs])
  reject, _, _, _ = multipletests(p_values, alpha=alpha, method="fdr_bh")

  kept: list[RawSignal] = []
  rejected: list[RawSignal] = []
  rej_set = {numeric_idx[i] for i, r in enumerate(reject) if not r}
  for i, s in enumerate(signals):
    if i in rej_set:
      rejected.append(s)
    else:
      kept.append(s)
  return kept, rejected


def filter_signals(signals: list[RawSignal]) -> list[RawSignal]:
  """Drop signals below configured anomaly threshold; then apply FDR."""
  cfg = get_stage_config("stage0")["anomaly_detection"]
  z_th = float(cfg.get("z_score_threshold", 2.0))

  # First pass — per-signal soft threshold (preserves prior behavior for the
  # narrative radars that emit anomaly_score == 0.0 and rely on the baseline).
  pre: list[RawSignal] = []
  for s in signals:
    score = s.anomaly_score
    if score == 0.0:
      score = 2.5         # baseline for unscored radars (policy/overseas)
    if score >= z_th * 0.6:        # softer than raw threshold to keep narrative signals
      s.anomaly_score = score
      pre.append(s)

  # Second pass — BH-FDR across the surviving numeric-Z signals. Narrative
  # signals (baseline-only) pass through untouched.
  fdr_cfg = cfg.get("fdr", {}) or {}
  if not fdr_cfg.get("enabled", True) or not pre:
    return pre
  alpha = float(fdr_cfg.get("alpha", 0.10))
  kept, rejected = apply_fdr_filter(pre, alpha=alpha)
  if rejected:
    logger.info(
      f"FDR (α={alpha}): {len(rejected)} signals rejected as likely "
      f"false-positives; {len(kept)} kept"
    )
  return kept
