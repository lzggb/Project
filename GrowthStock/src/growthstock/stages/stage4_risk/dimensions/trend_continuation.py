"""TrendContinuation dimension — sector leader continuation signal.

Counter-balance to rotation_opportunity. While rotation chases laggards,
continuation rewards sector leaders that:
  1. Are in a hot sector (sector_heat ≥ floor)
  2. Have led the sector in 60d returns (ret_60d > sector_median + buffer)
  3. Have above-median Stage 3 fundamentals (avoid frothy junk leaders)
  4. Are NOT also high rotation_score (mutual exclusion — leaders can't
     simultaneously be "laggard catch-up")

The 2024H2 backtest showed laggard cohorts averaged +3.6% fwd while
leaders averaged +7.4% — the system was missing the leader-continuation
trade. This dimension closes that gap without changing how rotation
itself is computed.

Like rotation, NOT in DIMENSION_REGISTRY — it's an opportunity signal,
not a safety dimension. Composed directly via composite_ranker as a
parallel bonus term.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ContinuationContext:
  """Per-(industry, period) context needed to evaluate a leader."""

  sector_heat: float
  sector_median_ret_60d: float | None
  peer_count: int


def compute_trend_continuation(
  *,
  ret_60d: float | None,
  ret_20d: float | None,
  stage3_score: float | None,
  stage3_median: float | None,
  rotation_score: float,
  ctx: ContinuationContext,
  cfg: dict,
) -> tuple[float, dict[str, float]]:
  """Compose 0-1 continuation_score with mutual-exclusion gate.

  Mutual exclusion: rotation_score ≥ rotation_max disqualifies — a name
  flagged as a rotation candidate cannot simultaneously claim continuation
  credit (that would be double-counting).
  """
  rotation_max = float(cfg.get("rotation_max", 0.45))
  sector_heat_min = float(cfg.get("sector_heat_min", 0.60))
  momentum_lead_min = float(cfg.get("momentum_lead_min", 0.10))
  stage3_min_ratio = float(cfg.get("stage3_min_ratio", 1.00))
  min_peers = int(cfg.get("min_peers", 3))

  reasons: dict[str, float] = {}

  if rotation_score >= rotation_max:
    return 0.0, {"reason_rotation_candidate": rotation_score}
  if ctx.peer_count < min_peers:
    return 0.0, {"reason_insufficient_peers": float(ctx.peer_count)}
  if ctx.sector_heat < sector_heat_min:
    return 0.0, {"reason_cold_sector": ctx.sector_heat}
  if ret_60d is None or ctx.sector_median_ret_60d is None:
    return 0.0, {"reason_missing_momentum": 1.0}
  if stage3_score is None or stage3_median is None or stage3_median <= 0:
    return 0.0, {"reason_missing_stage3": 1.0}

  momentum_lead = float(ret_60d) - float(ctx.sector_median_ret_60d)
  stage3_ratio = float(stage3_score) / float(stage3_median)

  if momentum_lead < momentum_lead_min:
    return 0.0, {"reason_weak_momentum_lead": momentum_lead}
  if stage3_ratio < stage3_min_ratio:
    return 0.0, {"reason_weak_fundamentals": stage3_ratio}

  # Sub-scores
  # Momentum lead: +10pp → 0.40, +25pp → 0.80, +40pp+ → 1.0
  if momentum_lead >= 0.40:
    mom_score = 1.0
  elif momentum_lead >= 0.25:
    mom_score = 0.80 + (momentum_lead - 0.25) * 1.333
  else:
    mom_score = 0.40 + (momentum_lead - 0.10) * 2.667

  # Stage3 strength: 1.0 → 0.55, 1.15 → 0.95
  if stage3_ratio >= 1.20:
    s3_score = 1.0
  elif stage3_ratio >= 1.05:
    s3_score = 0.65 + (stage3_ratio - 1.05) * 2.333
  else:
    s3_score = 0.40 + (stage3_ratio - 1.00) * 5.0

  # 20d confirmation: leader should still be rising (avoid topping)
  if ret_20d is None:
    short_conf = 0.50
  elif ret_20d >= 0.05:
    short_conf = 1.0
  elif ret_20d >= 0:
    short_conf = 0.50 + ret_20d * 10.0                  # 0→0.50, 0.05→1.0
  elif ret_20d >= -0.05:
    short_conf = max(0.0, 0.50 + ret_20d * 10.0)        # -0.05→0.0
  else:
    short_conf = 0.0                                    # leader rolling over

  # Heat amplifier (multiplier ≤ 1.2)
  heat_amp = float(np.clip(0.7 + ctx.sector_heat * 0.5, 0.7, 1.2))

  raw = (
    0.40 * mom_score
    + 0.30 * s3_score
    + 0.30 * short_conf
  )
  score = float(np.clip(raw * heat_amp, 0.0, 1.0))

  return score, {
    "momentum_lead_score": float(np.clip(mom_score, 0.0, 1.0)),
    "stage3_strength_score": float(np.clip(s3_score, 0.0, 1.0)),
    "short_confirm_score": float(np.clip(short_conf, 0.0, 1.0)),
    "heat_amplifier": heat_amp,
    "raw_momentum_lead": momentum_lead,
    "raw_stage3_ratio": stage3_ratio,
    "raw_sector_heat": ctx.sector_heat,
    "raw_ret_20d": float(ret_20d) if ret_20d is not None else -1.0,
  }
