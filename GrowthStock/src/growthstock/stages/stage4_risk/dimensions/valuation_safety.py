"""Valuation safety: PE/PB/PS 5y percentile + DCF + PEG + dividend yield."""

from __future__ import annotations

import numpy as np

from growthstock.schemas import DimensionScore
from growthstock.stages.stage4_risk.data_prep import RiskBundle


def _percentile_rank(series: np.ndarray, value: float) -> float:
  if series.size == 0:
    return 0.5
  return float(np.mean(series <= value))


def _dcf_intrinsic_value(b: RiskBundle, *, discount_rate: float = 0.10,
                        terminal_growth: float = 0.025, years: int = 10) -> float:
  """Cheap two-stage DCF on FCF. Returns intrinsic value (¥)."""
  base_fcf = max(b.free_cashflow, b.operating_cashflow * 0.7, 1.0)
  growth = max(min(b.expected_growth, 0.40), -0.10)
  pv = 0.0
  fcf = base_fcf
  for t in range(1, years + 1):
    fcf *= (1 + growth)
    pv += fcf / ((1 + discount_rate) ** t)
  # Terminal value (Gordon growth)
  terminal_fcf = fcf * (1 + terminal_growth)
  terminal_value = terminal_fcf / (discount_rate - terminal_growth)
  pv += terminal_value / ((1 + discount_rate) ** years)
  return float(max(pv, 0.0))


def compute_valuation_safety(b: RiskBundle) -> tuple[DimensionScore, dict]:
  pe_pct = _percentile_rank(b.pe_history_5y, b.pe_ttm)
  pb_pct = _percentile_rank(b.pb_history_5y, b.pb_lf)
  ps_pct = _percentile_rank(b.ps_history_5y, b.ps_ttm)

  growth = max(b.expected_growth, 0.01)
  peg = b.pe_ttm / (growth * 100.0)
  peg_score = max(0.0, 1.0 - min(peg / 2.0, 1.0))           # 1.0 PEG = 0.5 score

  dcf = _dcf_intrinsic_value(b)
  margin_of_safety = dcf / max(b.market_cap, 1.0)
  mos_score = float(min(1.0, margin_of_safety / 1.5))       # 1.5x intrinsic → 1.0

  dy_score = float(min(0.5, b.dividend_yield * 10.0))       # 5% yield → 0.5 bonus

  # Lower percentile = safer (low valuation)
  pe_score = 1.0 - pe_pct
  pb_score = 1.0 - pb_pct
  ps_score = 1.0 - ps_pct

  score = (
    0.20 * pe_score
    + 0.20 * pb_score
    + 0.15 * ps_score
    + 0.20 * peg_score
    + 0.20 * mos_score
    + 0.05 * dy_score
  )

  raw_metrics = {
    "pe_percentile_5y": float(pe_pct),
    "pb_percentile_5y": float(pb_pct),
    "ps_percentile_5y": float(ps_pct),
    "peg": float(peg),
    "dcf_intrinsic_to_price": float(margin_of_safety),
    "dividend_yield": float(b.dividend_yield),
  }

  return (
    DimensionScore(
      dimension="valuation",
      score=float(max(0.0, min(1.0, score))),
      breakdown={
        "pe_score": pe_score, "pb_score": pb_score, "ps_score": ps_score,
        "peg_score": peg_score, "mos_score": mos_score, "dy_score": dy_score,
      },
      data_completeness=b.data_completeness,
    ),
    raw_metrics,
  )
