"""Exposure factor: relation_strength × business_exposure_pct × downstream_growth.

Returns 0-1 score + breakdown.
"""

from __future__ import annotations

import math

from growthstock.config import get_stage_config
from growthstock.schemas import FactorScoreDetail, UpstreamCandidate
from growthstock.stages.stage3_scoring.data_prep import (
  CompanyFinancials,
  IndustryProsperity,
)


def _segment_revenue_share(
  candidate: UpstreamCandidate, fin: CompanyFinancials,
) -> float:
  """Business exposure to the candidate's primary segment.

  Priority:
    1. candidate.business_exposure_pct (Stage 2 LLM-extracted from research)
    2. fin.segment_revenue_pct matching candidate's segment names
    3. Largest segment in fin.segment_revenue_pct as fallback
  """
  if candidate.business_exposure_pct is not None:
    return float(min(1.0, max(0.0, candidate.business_exposure_pct)))
  if not fin.segment_revenue_pct:
    return 0.0
  # Match candidate.segments against fin keys (case-insensitive substring)
  cand_seg_names = {s.segment_name for s in candidate.upstream_segments}
  matched = [
    pct for name, pct in fin.segment_revenue_pct.items()
    if any(cs in name or name in cs for cs in cand_seg_names)
  ]
  if matched:
    return float(sum(matched))
  return float(max(fin.segment_revenue_pct.values()))


def _recent_industry_growth(prosperity: IndustryProsperity, n_quarters: int = 4) -> float:
  """Average of the most recent N quarterly mean YoY values from the real
  historical signal. Falls back to composite_growth when no real data."""
  sig = getattr(prosperity, "historical_signal", None) or []
  if not sig:
    return prosperity.composite_growth
  recent = sig[-n_quarters:]
  if not recent:
    return prosperity.composite_growth
  return float(sum(v for _, v in recent) / len(recent) / 100.0)   # % → ratio


def compute_exposure(
  candidate: UpstreamCandidate,
  fin: CompanyFinancials,
  prosperity: IndustryProsperity,
) -> FactorScoreDetail:
  cfg = get_stage_config("stage3")["factors"]["exposure"]
  clip_lo, clip_hi = cfg["downstream_growth_clip"]

  biz_pct = _segment_revenue_share(candidate, fin)
  # P0.3 — prefer recent N-quarter real industry mean revenue YoY over
  # the single-point composite_growth (which is often a synthetic estimate).
  growth_raw = _recent_industry_growth(prosperity, n_quarters=4)
  growth = max(clip_lo, min(clip_hi, growth_raw))

  raw = candidate.relation_strength * biz_pct * (1.0 + growth)
  # squash to 0-1 via logistic
  score = 1.0 / (1.0 + math.exp(-4.0 * (raw - 0.4)))

  uses_real_signal = bool(getattr(prosperity, "historical_signal", None))
  completeness = min(
    1.0,
    (1.0 if candidate.relation_strength > 0 else 0.5)
    * (1.0 if biz_pct > 0 else 0.5)
    * (1.0 if uses_real_signal else prosperity.data_completeness),
  )

  return FactorScoreDetail(
    score=score,
    breakdown={
      "relation_strength": float(candidate.relation_strength),
      "business_exposure_pct": float(biz_pct),
      "downstream_growth": float(growth),
      "growth_signal_source": 1.0 if uses_real_signal else 0.0,
      "raw": float(raw),
    },
    data_completeness=float(completeness),
  )
