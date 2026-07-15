"""Moat factor: HHI rank + GM percentile + R&D ratio + patents + customer concentration.

Customer concentration uses a "middle-band optimal" curve: too low = no
relationship leverage, too high = client-dependency risk.
"""

from __future__ import annotations

import math

import numpy as np

from growthstock.config import get_stage_config
from growthstock.schemas import FactorScoreDetail
from growthstock.stages.stage3_scoring.data_prep import CompanyFinancials


def _hhi_rank_score(market_share: float, hhi: float) -> float:
  """High share in concentrated segment → high moat."""
  share_score = min(1.0, market_share * 3.0)
  hhi_score = min(1.0, hhi * 2.5)
  return float(0.6 * share_score + 0.4 * hhi_score)


def _rd_score(rd_ratio: float) -> float:
  """Saturating curve: 5% R&D → ~0.7, 10%+ → ~0.95."""
  return float(1.0 - math.exp(-rd_ratio * 25.0))


def _patent_score(n: int) -> float:
  """Log-scale: 10 patents → 0.4, 100 → 0.78, 1000 → 0.95."""
  return float(min(1.0, math.log10(max(1, n)) / 3.0))


def _customer_concentration_score(top5_pct: float, optimal: list[float]) -> float:
  """Tent function: peak inside optimal band, declines outside."""
  lo, hi = optimal
  if lo <= top5_pct <= hi:
    return 1.0
  if top5_pct < lo:
    return max(0.0, top5_pct / lo)
  return max(0.0, 1.0 - (top5_pct - hi) / (1.0 - hi + 1e-6))


def _domestic_replacement_score(dr: float | None) -> float:
  """国产替代等级 → moat boost. high 0.85 → 0.90 score, low 0.25 → 0.30."""
  if dr is None:
    return 0.5                                # neutral when no data
  return float(np.clip(dr, 0.0, 1.0))


def compute_moat(fin: CompanyFinancials, *, candidate=None) -> FactorScoreDetail:
  cfg = get_stage_config("stage3")["factors"]["moat"]
  ws = cfg["weights_sub"]
  optimal = cfg["optimal_customer_concentration"]

  # P0.1 — pull domestic_replacement from the candidate (M2 research extracted)
  domestic_rep = (
    getattr(candidate, "domestic_replacement", None) if candidate is not None else None
  )

  hhi_rank   = _hhi_rank_score(fin.market_share_in_segment, fin.hhi_segment)
  gm_pct     = float(np.clip(fin.gross_margin_peer_percentile, 0.0, 1.0))
  rd         = _rd_score(fin.rd_ratio_ttm)
  patent     = _patent_score(fin.patent_count_3y)
  customer   = _customer_concentration_score(fin.top5_customer_pct, optimal)
  domestic   = _domestic_replacement_score(domestic_rep)

  # Base 5-sub-factor weighted score
  base = (
    ws["hhi_rank"] * hhi_rank
    + ws["gm_percentile"] * gm_pct
    + ws["rd_ratio"] * rd
    + ws["patent_count"] * patent
    + ws["customer_concentration"] * customer
  )

  # P0.1 — domestic_replacement modifier: high国产替代 → moat 加成,low 替代率
  # 意味着下游有海外巨头主导,公司议价能力弱 → moat 折损
  # Apply as a multiplicative tilt to keep base weights intact:
  #   tilt = 0.85 + 0.30 * domestic  (range 0.85-1.15)
  tilt = 0.85 + 0.30 * domestic
  score = float(np.clip(base * tilt, 0.0, 1.0))

  return FactorScoreDetail(
    score=score,
    breakdown={
      "hhi_rank": hhi_rank,
      "gm_percentile": gm_pct,
      "rd_score": rd,
      "patent_score": patent,
      "customer_concentration_score": customer,
      "domestic_replacement_score": domestic,
      "domestic_tilt": tilt,
      "raw_top5_pct": fin.top5_customer_pct,
      "raw_market_share": fin.market_share_in_segment,
      "raw_rd_ratio": fin.rd_ratio_ttm,
      "raw_patents_3y": float(fin.patent_count_3y),
      "raw_domestic_replacement": float(domestic_rep) if domestic_rep is not None else -1.0,
    },
    data_completeness=fin.data_completeness,
  )
