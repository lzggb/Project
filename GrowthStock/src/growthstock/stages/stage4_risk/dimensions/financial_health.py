"""Financial health dimension: Altman Z + Piotroski F + cashflow + leverage."""

from __future__ import annotations

import math

from growthstock.schemas import DimensionScore
from growthstock.stages.stage4_risk.data_prep import RiskBundle


def altman_z_score(b: RiskBundle) -> float:
  """Manufacturing Z = 1.2·WC/TA + 1.4·RE/TA + 3.3·EBIT/TA + 0.6·MV/TL + 1.0·Sales/TA."""
  ta = max(b.total_assets, 1.0)
  tl = max(b.total_liabilities, 1.0)
  return float(
    1.2 * b.working_capital / ta
    + 1.4 * b.retained_earnings / ta
    + 3.3 * b.ebit / ta
    + 0.6 * b.market_cap / tl
    + 1.0 * b.total_revenue / ta
  )


def piotroski_f_score(b: RiskBundle) -> int:
  """Nine binary tests. Returns integer 0-9."""
  score = 0
  # Profitability (4)
  score += int(b.net_income > 0)
  score += int(b.operating_cashflow > 0)
  score += int(b.net_income > b.net_income_prev)
  score += int(b.operating_cashflow > b.net_income)

  # Leverage/Liquidity (3)
  score += int(b.long_term_debt_ratio_yoy < 0)             # debt ratio falling
  score += int(b.working_capital / max(b.total_assets, 1.0) > 0.1)
  score += int(b.shares_issued_yoy <= 0.0)                  # no dilution

  # Operating efficiency (2)
  score += int(b.gross_margin > b.gross_margin_prev)
  ta = max(b.total_assets, 1.0)
  asset_turn_now = b.total_revenue / ta
  asset_turn_prev = (b.total_revenue * 0.95) / ta           # synthetic proxy
  score += int(asset_turn_now > asset_turn_prev)

  return int(score)


def _logistic(x: float, midpoint: float, k: float = 1.0) -> float:
  # Clamp the argument to avoid math.exp overflow on extreme financial ratios
  # (e.g. ocf/ni when net_income is tiny positive → ratio explodes).
  z = -k * (x - midpoint)
  if z > 50:
    return 0.0
  if z < -50:
    return 1.0
  return 1.0 / (1.0 + math.exp(z))


def compute_financial_health(b: RiskBundle) -> tuple[DimensionScore, dict]:
  z = altman_z_score(b)
  f = piotroski_f_score(b)
  ocf_ni = b.operating_cashflow / b.net_income if abs(b.net_income) > 1e-6 else 0.0
  debt_ta = b.total_liabilities / max(b.total_assets, 1.0)
  roe = b.net_income / max(b.equity, 1.0)
  roic = b.ebit / max(b.equity + b.total_liabilities, 1.0)
  roe_minus_roic = roe - roic

  z_score_norm = _logistic(z, midpoint=2.5, k=1.2)        # Z=2.99 → 0.6+
  f_score_norm = f / 9.0
  ocf_norm = _logistic(ocf_ni, midpoint=0.6, k=2.0)
  debt_norm = 1.0 - _logistic(debt_ta, midpoint=0.6, k=8.0)  # lower better
  efficiency_norm = max(0.1, 1.0 - max(0.0, roe_minus_roic))  # large gap penalized

  score = (
    0.35 * z_score_norm
    + 0.25 * f_score_norm
    + 0.20 * ocf_norm
    + 0.10 * debt_norm
    + 0.10 * efficiency_norm
  )

  raw_metrics = {
    "z_score": float(z),
    "f_score": int(f),
    "ocf_to_ni": float(ocf_ni),
    "debt_to_assets": float(debt_ta),
    "roe": float(roe),
    "roic": float(roic),
    "roe_minus_roic": float(roe_minus_roic),
    # S4.P0.5 — working-capital YoY signals for context-aware red lines.
    # Positive value = worse (turnover slowed). Populated only when bundle
    # source=='real' AND prior-year comparable period was available;
    # otherwise 0.0 and red_line rules referencing these metrics silently
    # skip (missing metric behavior — see red_line_engine._condition_hits).
    "revenue_yoy": float(b.revenue_yoy),
    "receivable_days_yoy": float(b.receivable_days_yoy),
    "inventory_days_yoy": float(b.inventory_days_yoy),
  }

  return (
    DimensionScore(
      dimension="financial",
      score=float(max(0.0, min(1.0, score))),
      breakdown={
        "z_score_norm": z_score_norm,
        "f_score_norm": f_score_norm,
        "ocf_norm": ocf_norm,
        "debt_norm": debt_norm,
        "efficiency_norm": efficiency_norm,
      },
      data_completeness=b.data_completeness,
    ),
    raw_metrics,
  )
