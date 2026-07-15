"""Fusion of Stage 0 (emerging) + Stage 1 (hot) industries.

Strategy:
  - Overlap (hot ∩ emerging) preserved as DOUBLE_CONFIRMED (always kept).
  - hot top-N kept as VALIDATED (or DOUBLE_CONFIRMED if overlapped).
  - emerging top-N kept as EMERGING (or DOUBLE_CONFIRMED if overlapped).
  - Final cap: ≤ max_total industries, sorted by composite_score desc.
"""

from __future__ import annotations

from growthstock.schemas import EmergingIndustry, IndustryMeta
from growthstock.schemas.industry import IndustryType
from growthstock.utils.logger import logger


def fuse_industries(
  hot: list[str],
  emerging: list[EmergingIndustry],
  *,
  top_per_side: int = 5,
  max_total: int = 10,
) -> list[IndustryMeta]:
  """Fuse hot + emerging with per-side cap and global cap.

  Overlapping industries are kept first (highest score) regardless of cap,
  then non-overlap Stage 1 hot (top_per_side) and non-overlap Stage 0
  emerging (top_per_side) fill the remaining slots, sorted by composite_score.
  """
  hot_ordered = list(hot)
  emerging_ordered = list(emerging)
  hot_set = set(hot_ordered)
  emerging_by_name = {ei.industry: ei for ei in emerging_ordered}
  overlap = [ind for ind in hot_ordered if ind in emerging_by_name]
  overlap_set = set(overlap)

  hot_only = [ind for ind in hot_ordered if ind not in overlap_set][:top_per_side]
  emerging_only = [ei for ei in emerging_ordered if ei.industry not in overlap_set][:top_per_side]

  out: list[IndustryMeta] = []
  for ind in overlap:
    ei = emerging_by_name[ind]
    out.append(IndustryMeta(
      industry=ind,
      type=IndustryType.DOUBLE_CONFIRMED,
      composite_score=80.0 + min(20.0, ei.resonance_score),
      max_weight=0.20,
      priority="high",
      thesis=ei.thesis,
      signal_evidence=[s.summary for s in ei.near_term_signals + ei.mid_term_signals],
    ))

  for ind in hot_only:
    out.append(IndustryMeta(
      industry=ind,
      type=IndustryType.VALIDATED,
      composite_score=70.0,
      max_weight=0.15,
      priority="high",
    ))

  for ei in emerging_only:
    out.append(IndustryMeta(
      industry=ei.industry,
      type=IndustryType.EMERGING,
      composite_score=40.0 + min(40.0, ei.resonance_score * 2),
      max_weight=0.08,
      priority="exploratory",
      thesis=ei.thesis,
      signal_evidence=[s.summary for s in ei.near_term_signals + ei.mid_term_signals],
    ))

  out.sort(key=lambda x: -x.composite_score)
  capped = out[:max_total]
  logger.info(
    f"fusion: {len(hot_ordered)} hot + {len(emerging_ordered)} emerging "
    f"→ overlap={len(overlap)} + hot_only={len(hot_only)} + "
    f"emerging_only={len(emerging_only)} → kept {len(capped)}/{len(out)}"
  )
  return capped
