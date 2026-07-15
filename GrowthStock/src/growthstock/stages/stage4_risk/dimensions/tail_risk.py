"""Tail risk: governance + opaqueness signals (goodwill / pledge / audit / related tx).

This dimension drives the red-line engine — its raw metrics also flow into RiskFlags.
"""

from __future__ import annotations

from growthstock.schemas import DimensionScore
from growthstock.stages.stage4_risk.data_prep import RiskBundle


def _goodwill_score(g_to_e: float) -> float:
  if g_to_e <= 0.10:
    return 1.0
  if g_to_e <= 0.30:
    return 0.85 - (g_to_e - 0.10) * 1.5
  if g_to_e <= 0.50:
    return 0.55 - (g_to_e - 0.30) * 1.0
  return max(0.05, 0.35 - (g_to_e - 0.50) * 1.0)


def _pledge_score(p: float) -> float:
  if p <= 0.20:
    return 1.0
  if p <= 0.50:
    return 0.85 - (p - 0.20) * 1.0
  if p <= 0.70:
    return 0.55 - (p - 0.50) * 1.5
  return max(0.0, 0.25 - (p - 0.70) * 1.0)


def _audit_score(opinion: str) -> float:
  return 1.0 if opinion == "标准" else 0.20


def _related_tx_score(r: float) -> float:
  return float(max(0.0, 1.0 - r * 1.8))


def compute_tail_risk(b: RiskBundle) -> tuple[DimensionScore, dict]:
  g_to_e = b.goodwill / max(b.equity, 1.0)
  gs = _goodwill_score(g_to_e)
  ps = _pledge_score(b.pledge_ratio)
  as_ = _audit_score(b.audit_opinion)
  rs = _related_tx_score(b.related_party_tx_ratio)

  score = 0.30 * gs + 0.30 * ps + 0.25 * as_ + 0.15 * rs

  raw_metrics = {
    "goodwill_to_equity": float(g_to_e),
    "pledge_ratio": float(b.pledge_ratio),
    "audit_opinion": b.audit_opinion,
    "related_party_tx_ratio": float(b.related_party_tx_ratio),
  }

  return (
    DimensionScore(
      dimension="tail_risk",
      score=float(max(0.0, min(1.0, score))),
      breakdown={
        "goodwill_score": gs,
        "pledge_score": ps,
        "audit_score": as_,
        "related_tx_score": rs,
      },
      data_completeness=b.data_completeness,
    ),
    raw_metrics,
  )
