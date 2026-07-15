"""Liquidity: ADV + Amihud + turnover."""

from __future__ import annotations

import math

from growthstock.schemas import DimensionScore
from growthstock.stages.stage4_risk.data_prep import RiskBundle


def _adv_score(adv: float) -> float:
  """ADV ¥50M → 0.5; ¥500M → 0.85; ¥5B+ → 0.95."""
  if adv <= 0:
    return 0.0
  return float(min(1.0, math.log10(adv / 1e7) / 4.0 + 0.3))


def _turnover_score(t: float) -> float:
  """Sweet spot 0.5%-5%. Below → illiquid; above → speculative."""
  if t < 0.005:
    return max(0.1, t / 0.005)
  if t <= 0.05:
    return 1.0
  return max(0.3, 1.0 - (t - 0.05) * 5.0)


def _amihud_score(amihud: float) -> float:
  """Smaller amihud = more liquid. Map roughly via exp."""
  if amihud <= 0:
    return 0.5
  return float(max(0.0, min(1.0, math.exp(-amihud * 5e6))))


def compute_liquidity(b: RiskBundle) -> tuple[DimensionScore, dict]:
  adv_s = _adv_score(b.adv_20d)
  turn_s = _turnover_score(b.turnover_20d)
  amihud_s = _amihud_score(b.amihud_60d)

  score = 0.5 * adv_s + 0.3 * turn_s + 0.2 * amihud_s

  raw_metrics = {
    "adv_20d": float(b.adv_20d),
    "turnover_20d": float(b.turnover_20d),
    "amihud": float(b.amihud_60d),
  }
  return (
    DimensionScore(
      dimension="liquidity",
      score=float(max(0.0, min(1.0, score))),
      breakdown={
        "adv_score": adv_s,
        "turnover_score": turn_s,
        "amihud_score": amihud_s,
      },
      data_completeness=b.data_completeness,
    ),
    raw_metrics,
  )
