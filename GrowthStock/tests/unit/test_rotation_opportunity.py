"""Unit tests for Stage 4 RotationOpportunity (S4.P0.4)."""

from __future__ import annotations

import pytest

from growthstock.config import get_stage_config
from growthstock.stages.stage4_risk.dimensions.rotation_opportunity import (
  PeerStats,
  _fundamentals_parity_score,
  _momentum_gap_score,
  _relative_pe_discount_score,
  _sector_heat_score,
  compute_rotation_opportunity,
)


_WEIGHTS = {
  "momentum_gap": 0.30,
  "relative_pe_discount": 0.25,
  "fundamentals_parity": 0.25,
  "sector_heat": 0.20,
}


# ── momentum gap ────────────────────────────────────────────────
def test_momentum_gap_deep_laggard_high_score():
  # pick at 0%, sector median at 30% — clear laggard
  s = _momentum_gap_score(0.0, 0.30, 0.50)
  assert s >= 0.85


def test_momentum_gap_already_ran_low_score():
  # pick at 40%, median at 10% — already led the move
  s = _momentum_gap_score(0.40, 0.10, 0.45)
  assert s <= 0.20


def test_momentum_gap_at_median_neutral():
  s = _momentum_gap_score(0.15, 0.15, 0.25)
  assert abs(s - 0.50) < 0.05


def test_momentum_gap_missing_data_neutral():
  assert _momentum_gap_score(None, 0.10, 0.20) == 0.5
  assert _momentum_gap_score(0.05, None, 0.20) == 0.5


# ── relative PE discount ────────────────────────────────────────
def test_relative_pe_deep_discount():
  # PE 40% of peer median
  s = _relative_pe_discount_score(12.0, 30.0)
  assert s >= 0.85


def test_relative_pe_premium_punished():
  s = _relative_pe_discount_score(45.0, 30.0)        # 1.5x
  assert s <= 0.15


def test_relative_pe_at_median_neutral():
  s = _relative_pe_discount_score(30.0, 30.0)
  assert abs(s - 0.50) < 0.05


# ── fundamentals parity ─────────────────────────────────────────
def test_fundamentals_above_median_high():
  # 110% of median
  s = _fundamentals_parity_score(77.0, 70.0)
  assert s >= 0.85


def test_fundamentals_garbage_kills_signal():
  # 50% of median fundamentals — laggard for a reason
  s = _fundamentals_parity_score(35.0, 70.0)
  assert s <= 0.15


def test_fundamentals_at_median_solid():
  # At median the curve already shifts into "passably good" territory
  # (0.7+) so a name with peer-median fundamentals + laggard momentum can
  # still earn a rotation thesis.
  s = _fundamentals_parity_score(70.0, 70.0)
  assert 0.70 <= s <= 0.80


# ── sector heat ─────────────────────────────────────────────────
def test_sector_heat_cold_floor():
  assert _sector_heat_score(0.0) <= 0.15


def test_sector_heat_hot_high():
  assert _sector_heat_score(1.0) >= 0.90


def test_sector_heat_clips():
  assert _sector_heat_score(-0.5) <= 0.15
  assert _sector_heat_score(2.0) <= 0.95


# ── integrated compute ──────────────────────────────────────────
def _stats(pe_m=30.0, ret_m=0.10, ret_max=0.40, s3_m=70.0, peers=5) -> PeerStats:
  return PeerStats(
    pe_median=pe_m, ret_60d_median=ret_m, ret_60d_max=ret_max,
    stage3_median=s3_m, peer_count=peers,
  )


def test_compute_pure_laggard_high_score():
  # Same fundamentals (75 vs 70 median), big momentum gap (5% vs 30% median +
  # 50% leader), discounted PE (22 vs 30 median), hot sector, recovering
  score, brk = compute_rotation_opportunity(
    ret_60d=0.05,
    pe_ttm=22.0,
    stage3_score=75.0,
    sector_heat=0.85,
    peer_stats=_stats(pe_m=30.0, ret_m=0.30, ret_max=0.50, s3_m=70.0),
    weights=_WEIGHTS,
    ret_20d=0.06,                                       # S4.P0.4.2: confirm recovery
  )
  assert score >= 0.70
  assert brk["momentum_gap_score"] >= 0.80
  assert brk["relative_pe_discount_score"] >= 0.75      # 22/30 ratio puts it in 0.78 band
  assert brk["fundamentals_parity_score"] >= 0.70
  assert brk["sector_heat_score"] >= 0.80


def test_compute_already_ran_low_score():
  # Already up 45% while peers at 15% — almost no room left
  score, brk = compute_rotation_opportunity(
    ret_60d=0.45,
    pe_ttm=55.0,
    stage3_score=72.0,
    sector_heat=0.85,
    peer_stats=_stats(pe_m=30.0, ret_m=0.15, ret_max=0.50, s3_m=70.0),
    weights=_WEIGHTS,
  )
  # Even with parity/heat solid, the run-up + premium PE crush momentum +
  # relative_pe scores below 0.20 each → composite stays under 0.50.
  assert score <= 0.50


def test_compute_garbage_laggard_killed_by_parity_gate():
  # Lagging + cheap, but fundamentals 40% of median — parity gate kicks in
  score, brk = compute_rotation_opportunity(
    ret_60d=0.0,
    pe_ttm=12.0,
    stage3_score=25.0,
    sector_heat=0.85,
    peer_stats=_stats(pe_m=30.0, ret_m=0.25, ret_max=0.40, s3_m=70.0),
    weights=_WEIGHTS,
  )
  assert score <= 0.30                              # parity gate suppresses
  assert brk["parity_gate_mult"] <= 0.25


def test_compute_cold_sector_no_rotation():
  # Perfect setup but the sector itself isn't moving — no thesis
  score, _brk = compute_rotation_opportunity(
    ret_60d=0.0,
    pe_ttm=20.0,
    stage3_score=75.0,
    sector_heat=0.05,
    peer_stats=_stats(),
    weights=_WEIGHTS,
  )
  # heat=0.05 → sector_heat_score≈0.15 → heat_gate≈0.35 (floor) → score
  # at most ~0.30 of pre-gate composite. Strong fundamentals can't save it.
  assert score <= 0.40


def test_compute_insufficient_peers_returns_zero():
  score, brk = compute_rotation_opportunity(
    ret_60d=0.0,
    pe_ttm=20.0,
    stage3_score=75.0,
    sector_heat=0.85,
    peer_stats=PeerStats(peer_count=2),               # below min_peers=3
    weights=_WEIGHTS,
  )
  assert score == 0.0
  assert brk.get("reason_insufficient_peers") == 1.0


# ── config-level invariants ────────────────────────────────────
def test_rotation_subweights_sum_to_one():
  cfg = get_stage_config("stage4")["rotation_opportunity"]
  sub = cfg["weights_sub"]
  assert sum(sub.values()) == pytest.approx(1.0, abs=1e-9)


def test_composite_has_rotation_weight():
  cfg = get_stage_config("stage4")["composite"]
  assert "rotation_weight" in cfg
  assert 0.0 <= cfg["rotation_weight"] <= 0.25


# ── S4.P0.4.2 — leader/laggard confirmation gates ─────────────
def test_falling_laggard_killed_by_recovery_gate():
  """Lagging + cheap, but candidate still falling 12% in 20d → reject."""
  score, brk = compute_rotation_opportunity(
    ret_60d=-0.05, pe_ttm=20.0, stage3_score=75.0,
    sector_heat=0.85,
    peer_stats=_stats(pe_m=30.0, ret_m=0.20, ret_max=0.50, s3_m=70.0),
    weights=_WEIGHTS,
    ret_20d=-0.12,                              # still in free-fall
  )
  assert score <= 0.35
  assert brk["laggard_recovery_score"] <= 0.10


def test_no_leader_kills_rotation():
  """Sector median +5% but max only +6% → no real leader rally."""
  score, brk = compute_rotation_opportunity(
    ret_60d=0.0, pe_ttm=20.0, stage3_score=75.0,
    sector_heat=0.85,
    peer_stats=_stats(pe_m=30.0, ret_m=0.05, ret_max=0.06, s3_m=70.0),
    weights=_WEIGHTS,
    ret_20d=0.03,
  )
  assert score <= 0.45
  assert brk["leader_confirm_score"] <= 0.30


def test_confirmed_laggard_high_score():
  """Sector leader +25%, candidate's 20d turning positive → real catch-up."""
  score, brk = compute_rotation_opportunity(
    ret_60d=0.05, pe_ttm=22.0, stage3_score=75.0,
    sector_heat=0.85,
    peer_stats=_stats(pe_m=30.0, ret_m=0.30, ret_max=0.50, s3_m=70.0),
    weights=_WEIGHTS,
    ret_20d=0.06,                               # already turning up
  )
  assert score >= 0.65
  assert brk["leader_confirm_score"] >= 0.90
  assert brk["laggard_recovery_score"] >= 0.90


def test_missing_short_window_uses_neutral():
  score, brk = compute_rotation_opportunity(
    ret_60d=0.05, pe_ttm=22.0, stage3_score=75.0,
    sector_heat=0.85,
    peer_stats=_stats(pe_m=30.0, ret_m=0.30, ret_max=0.50, s3_m=70.0),
    weights=_WEIGHTS,
    ret_20d=None,                               # unknown
  )
  # confirm_gate still gates by leader (1.0) × laggard_recovery (0.5) ≈ √0.5 ≈ 0.71
  assert brk["laggard_recovery_score"] == 0.5
  assert 0.55 <= score <= 0.85


# ── composite_ranker regime-aware + health gate ────────────────
def test_regime_aware_rotation_weight():
  from growthstock.stages.stage4_risk.composite_ranker import (
    _regime_aware_rotation_weight,
  )
  cfg = {
    "bull_threshold": 0.70, "bear_threshold": 0.30,
    "bull_multiplier": 1.0, "neutral_multiplier": 0.5, "bear_multiplier": 0.2,
  }
  assert _regime_aware_rotation_weight(0.10, 0.85, cfg) == pytest.approx(0.10)
  assert _regime_aware_rotation_weight(0.10, 0.50, cfg) == pytest.approx(0.05)
  assert _regime_aware_rotation_weight(0.10, 0.20, cfg) == pytest.approx(0.02)


def test_health_rotation_gate_halves_weak_health():
  from growthstock.schemas import FinalPick, RiskFlags
  from growthstock.stages.stage4_risk.composite_ranker import _health_rotation_gate

  cfg = {"min_health_for_full_bonus": 60.0, "weak_health_multiplier": 0.5}
  strong = FinalPick(
    ts_code="X", name="X", downstream_industry="i",
    stage3_total_score=70.0, stage3_confidence=0.8,
    risk_flags=RiskFlags(), health_score=70.0,
    composite_score=0.0, final_confidence=0.0,
    rotation_score=0.80,
  )
  weak = FinalPick(
    ts_code="Y", name="Y", downstream_industry="i",
    stage3_total_score=70.0, stage3_confidence=0.8,
    risk_flags=RiskFlags(), health_score=45.0,
    composite_score=0.0, final_confidence=0.0,
    rotation_score=0.80,
  )
  low_rot = FinalPick(
    ts_code="Z", name="Z", downstream_industry="i",
    stage3_total_score=70.0, stage3_confidence=0.8,
    risk_flags=RiskFlags(), health_score=45.0,
    composite_score=0.0, final_confidence=0.0,
    rotation_score=0.40,
  )
  assert _health_rotation_gate(strong, cfg) == 1.0
  assert _health_rotation_gate(weak, cfg) == 0.5
  # rotation < 0.65 → gate is bypassed regardless of health
  assert _health_rotation_gate(low_rot, cfg) == 1.0
