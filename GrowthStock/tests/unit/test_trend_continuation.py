"""Unit tests for TrendContinuation (S4.P0.4.6)."""

from __future__ import annotations

import pytest

from growthstock.stages.stage4_risk.dimensions.trend_continuation import (
  ContinuationContext,
  compute_trend_continuation,
)


_CFG = {
  "rotation_max":      0.45,
  "sector_heat_min":   0.60,
  "momentum_lead_min": 0.10,
  "stage3_min_ratio":  1.00,
  "min_peers":         3,
}


def _ctx(heat: float = 0.80, median: float | None = 0.10, peers: int = 5):
  return ContinuationContext(
    sector_heat=heat, sector_median_ret_60d=median, peer_count=peers,
  )


# ── mutual exclusion ───────────────────────────────────────────
def test_excluded_when_rotation_high():
  score, brk = compute_trend_continuation(
    ret_60d=0.30, ret_20d=0.08, stage3_score=80.0, stage3_median=70.0,
    rotation_score=0.70,                                  # already laggard
    ctx=_ctx(), cfg=_CFG,
  )
  assert score == 0.0
  assert "reason_rotation_candidate" in brk


# ── basic gating ───────────────────────────────────────────────
def test_cold_sector_no_continuation():
  score, brk = compute_trend_continuation(
    ret_60d=0.40, ret_20d=0.10, stage3_score=80.0, stage3_median=70.0,
    rotation_score=0.0,
    ctx=_ctx(heat=0.30), cfg=_CFG,
  )
  assert score == 0.0
  assert "reason_cold_sector" in brk


def test_weak_momentum_lead_no_continuation():
  score, brk = compute_trend_continuation(
    ret_60d=0.12, ret_20d=0.04, stage3_score=80.0, stage3_median=70.0,
    rotation_score=0.0,
    ctx=_ctx(median=0.10), cfg=_CFG,             # lead only +2pp
  )
  assert score == 0.0
  assert "reason_weak_momentum_lead" in brk


def test_below_median_fundamentals_no_continuation():
  score, brk = compute_trend_continuation(
    ret_60d=0.40, ret_20d=0.08, stage3_score=60.0, stage3_median=70.0,
    rotation_score=0.0,
    ctx=_ctx(), cfg=_CFG,
  )
  assert score == 0.0
  assert "reason_weak_fundamentals" in brk


def test_too_few_peers_no_continuation():
  score, brk = compute_trend_continuation(
    ret_60d=0.40, ret_20d=0.08, stage3_score=80.0, stage3_median=70.0,
    rotation_score=0.0,
    ctx=_ctx(peers=2), cfg=_CFG,
  )
  assert score == 0.0
  assert "reason_insufficient_peers" in brk


# ── full integration ───────────────────────────────────────────
def test_strong_leader_high_score():
  # Sector leader: +40% vs median +10% (lead +30pp), stage3 1.15x median,
  # still rising 20d, hot sector
  score, brk = compute_trend_continuation(
    ret_60d=0.40, ret_20d=0.08,
    stage3_score=80.0, stage3_median=70.0,
    rotation_score=0.0,
    ctx=_ctx(heat=0.85, median=0.10, peers=8),
    cfg=_CFG,
  )
  assert score >= 0.70
  assert brk["momentum_lead_score"] >= 0.80
  assert brk["stage3_strength_score"] >= 0.60


def test_topping_leader_short_confirm_low():
  # Strong 60d but 20d already turning down
  score, brk = compute_trend_continuation(
    ret_60d=0.30, ret_20d=-0.04,
    stage3_score=80.0, stage3_median=70.0,
    rotation_score=0.0,
    ctx=_ctx(heat=0.80, median=0.10), cfg=_CFG,
  )
  assert brk["short_confirm_score"] <= 0.20
  # heat amplifier (×1.125) lifts an otherwise-mid score; ≤0.65 is the
  # right "topping leader" zone — high enough that strong fundamentals
  # don't get killed, low enough that the bonus is bounded.
  assert score <= 0.65


def test_continuation_score_in_unit_interval():
  score, _ = compute_trend_continuation(
    ret_60d=0.25, ret_20d=0.06,
    stage3_score=75.0, stage3_median=70.0,
    rotation_score=0.20,
    ctx=_ctx(), cfg=_CFG,
  )
  assert 0.0 <= score <= 1.0


# ── relative gate via composite_ranker ─────────────────────────
def test_rotation_relative_gate_dampens_low_percentile():
  from growthstock.stages.stage4_risk.composite_ranker import (
    _rotation_relative_gate,
  )
  from growthstock.schemas import FinalPick, RiskFlags

  cfg = {"min_percentile": 0.60, "min_multiplier": 0.40}
  # High absolute rotation but low percentile (other picks have higher)
  pick = FinalPick(
    ts_code="A", name="A", downstream_industry="i",
    stage3_total_score=70.0, stage3_confidence=0.8,
    risk_flags=RiskFlags(),
    health_score=70.0, composite_score=0.0, final_confidence=0.0,
    rotation_score=0.70,
  )
  percentile_map = {"A": 0.30}
  gate = _rotation_relative_gate(pick, percentile_map, cfg)
  assert 0.40 <= gate <= 0.60                            # damped


def test_rotation_relative_gate_full_at_high_percentile():
  from growthstock.stages.stage4_risk.composite_ranker import (
    _rotation_relative_gate,
  )
  from growthstock.schemas import FinalPick, RiskFlags
  pick = FinalPick(
    ts_code="A", name="A", downstream_industry="i",
    stage3_total_score=70.0, stage3_confidence=0.8,
    risk_flags=RiskFlags(),
    health_score=70.0, composite_score=0.0, final_confidence=0.0,
    rotation_score=0.70,
  )
  cfg = {"min_percentile": 0.60, "min_multiplier": 0.40}
  gate = _rotation_relative_gate(pick, {"A": 0.85}, cfg)
  assert gate == 1.0


def test_continuation_weight_in_config():
  from growthstock.config import get_stage_config
  cfg = get_stage_config("stage4")["composite"]
  assert "continuation_weight" in cfg
  assert 0.0 < cfg["continuation_weight"] <= 0.20
