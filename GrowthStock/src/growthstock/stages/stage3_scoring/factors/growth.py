"""Growth factor: revenue CAGR + np CAGR + orders + capex + capacity utilization."""

from __future__ import annotations

import math

import numpy as np

from growthstock.config import get_stage_config
from growthstock.schemas import FactorScoreDetail
from growthstock.stages.stage3_scoring.data_prep import CompanyFinancials


def _cagr_score(cagr: float) -> float:
  """Logistic: 20% CAGR → 0.65, 50% → 0.92."""
  return 1.0 / (1.0 + math.exp(-6.0 * (cagr - 0.15)))


def _orders_score(otr: float) -> float:
  """Orders/revenue: 0 → 0.3, 1.0 → 0.7, 2.0+ → 0.9."""
  return float(min(0.95, 0.3 + otr * 0.30))


def _capex_score(capex_growth: float) -> float:
  """Healthy capex growth ~20-40%; very high may indicate over-extension."""
  if capex_growth < 0:
    return max(0.1, 0.5 + capex_growth)            # negative capex → declining
  if capex_growth < 0.4:
    return 0.5 + capex_growth                       # 0% → 0.5, 40% → 0.9
  return max(0.6, 0.9 - (capex_growth - 0.4) * 0.5)


def _utilization_score(u: float) -> float:
  """Sweet spot: 0.7-0.9; <0.5 → idle, >0.95 → bottleneck."""
  if u < 0.5:
    return max(0.1, u)
  if u <= 0.9:
    return 0.5 + (u - 0.5) * 1.25                   # 0.5→0.5, 0.9→1.0
  return max(0.7, 1.0 - (u - 0.9) * 2.0)            # 0.95→0.9


def _tender_lift_bonus(orders_growth_yoy_pct: float | None) -> float:
  """If Stage 2 M3.2 detected a tender lift (>= +30% orders), boost growth.

  +30%/+50%/+70%+ map to small/medium/large bonuses (0.05/0.10/0.15).
  Returns multiplicative tilt 1.0-1.15.
  """
  if orders_growth_yoy_pct is None:
    return 1.0
  pct = orders_growth_yoy_pct                         # candidate field is in %
  if pct >= 70:
    return 1.15
  if pct >= 50:
    return 1.10
  if pct >= 30:
    return 1.05
  return 1.0


def compute_growth(fin: CompanyFinancials, *, candidate=None) -> FactorScoreDetail:
  cfg = get_stage_config("stage3")["factors"]["growth"]
  ws = cfg["weights_sub"]

  rev_score = _cagr_score(fin.revenue_cagr_3y)
  np_score  = _cagr_score(fin.np_cagr_3y)
  orders    = _orders_score(fin.orders_to_revenue)
  capex     = _capex_score(fin.capex_growth_yoy)
  util      = _utilization_score(fin.capacity_utilization)

  base = (
    ws["revenue_cagr_3y"] * rev_score
    + ws["np_cagr_3y"] * np_score
    + ws["orders_to_revenue"] * orders
    + ws["capex_growth"] * capex
    + ws["capacity_utilization"] * util
  )

  # P0.2 — tender lift bonus: when public-procurement evidence shows
  # large orders incoming (Stage 0 → Stage 2), give the candidate a boost.
  orders_yoy = (
    getattr(candidate, "orders_growth_yoy", None) if candidate is not None else None
  )
  tilt = _tender_lift_bonus(orders_yoy)
  score = float(np.clip(base * tilt, 0.0, 1.0))

  return FactorScoreDetail(
    score=score,
    breakdown={
      "revenue_cagr_score": rev_score,
      "np_cagr_score": np_score,
      "orders_score": orders,
      "capex_score": capex,
      "utilization_score": util,
      "tender_lift_tilt": tilt,
      "raw_revenue_cagr": fin.revenue_cagr_3y,
      "raw_np_cagr": fin.np_cagr_3y,
      "raw_orders_to_revenue": fin.orders_to_revenue,
      "raw_capex_growth": fin.capex_growth_yoy,
      "raw_capacity_utilization": fin.capacity_utilization,
      "raw_orders_yoy_pct": float(orders_yoy) if orders_yoy is not None else -999.0,
    },
    data_completeness=fin.data_completeness,
  )
