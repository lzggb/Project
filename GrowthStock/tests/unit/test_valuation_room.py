"""Unit tests for the ValuationRoom factor (Stage 3 P0.3)."""

from __future__ import annotations

from datetime import date

import pytest

from growthstock.config import get_stage_config
from growthstock.stages.stage3_scoring.data_prep import (
  CompanyFinancials,
  IndustryProsperity,
)
from growthstock.stages.stage3_scoring.factors.valuation_room import (
  _peg_score,
  _percentile_rank,
  _relative_pe_score,
  compute_valuation_room,
)


def _fin(
  *,
  ts_code: str = "300308.SZ",
  pe_ttm: float | None = 30.0,
  pb_lf: float | None = 4.0,
  pe_history: list[float] | None = None,
  pb_history: list[float] | None = None,
  peer_pe: float | None = 30.0,
  rev_cagr: float = 0.25,
  np_cagr: float = 0.30,
) -> CompanyFinancials:
  return CompanyFinancials(
    ts_code=ts_code,
    pe_ttm=pe_ttm,
    pb_lf=pb_lf,
    pe_history_5y=pe_history if pe_history is not None else [25.0] * 60,
    pb_history_5y=pb_history if pb_history is not None else [3.5] * 60,
    peer_pe_median=peer_pe,
    revenue_cagr_3y=rev_cagr,
    np_cagr_3y=np_cagr,
    data_completeness=0.9,
  )


def _prosperity(nowcast: float = 0.15) -> IndustryProsperity:
  return IndustryProsperity(
    industry="光模块", as_of=date(2026, 6, 15),
    composite_growth=0.20,
    nowcast_growth=nowcast,
    data_completeness=0.8,
  )


# ── percentile helper ─────────────────────────────────────────
def test_percentile_rank_returns_none_below_threshold():
  assert _percentile_rank([20, 22, 24], 25) is None      # < 20 samples


def test_percentile_rank_full_range():
  hist = list(range(1, 101))                              # 1..100
  assert _percentile_rank(hist, 50) == pytest.approx(0.50, abs=0.02)
  assert _percentile_rank(hist, 95) == pytest.approx(0.95, abs=0.02)


# ── PEG curve ─────────────────────────────────────────────────
def test_peg_optimal_band():
  # PE=20, growth=25% → PEG=0.8 → 1.0
  assert _peg_score(20.0, 0.25) == 1.0


def test_peg_excessive_premium_collapses():
  # PE=80, growth=10% → PEG=8 → 0.05
  assert _peg_score(80.0, 0.10) == 0.05


def test_peg_negative_growth_punished():
  assert _peg_score(30.0, -0.05) == 0.10


def test_peg_missing_inputs_neutral():
  assert _peg_score(None, 0.20) == 0.5
  assert _peg_score(30.0, None) == 0.5


# ── relative PE ───────────────────────────────────────────────
def test_relative_pe_premium_penalised():
  # PE 1.5x peer
  assert _relative_pe_score(45.0, 30.0) < 0.20


def test_relative_pe_discount_rewarded():
  # PE 50% of peer
  assert _relative_pe_score(15.0, 30.0) > 0.85


def test_relative_pe_at_peer_baseline():
  assert _relative_pe_score(30.0, 30.0) == pytest.approx(0.50, abs=0.02)


# ── full factor integration ───────────────────────────────────
def test_compute_valuation_room_high_pe_low_score():
  # PE deep in own history's top quartile + 3x peer → low room
  hist = list(range(10, 30))                              # 10..29
  hist.extend([30, 32, 34, 36, 38, 40] * 10)              # weighted heavier
  expensive = _fin(pe_ttm=80.0, pe_history=hist, peer_pe=20.0, rev_cagr=0.05)
  out = compute_valuation_room(expensive, _prosperity())
  assert out.score < 0.40


def test_compute_valuation_room_cheap_growth_high_score():
  # Cheap PE in own history + below peer + strong realised growth
  hist = list(range(40, 100))                             # historic 40..99
  cheap = _fin(pe_ttm=22.0, pe_history=hist, peer_pe=40.0, rev_cagr=0.35)
  out = compute_valuation_room(cheap, _prosperity(nowcast=0.20))
  assert out.score > 0.70


def test_compute_valuation_room_missing_data_is_neutral():
  # No PE, no PB, no peer — should land near 0.5 not at extremes
  blind = _fin(
    pe_ttm=None, pb_lf=None, peer_pe=None,
    pe_history=[], pb_history=[],
  )
  out = compute_valuation_room(blind, _prosperity())
  assert 0.35 <= out.score <= 0.65
  assert out.data_completeness <= 0.30 + 1e-9             # all 4 presence checks failed


def test_compute_valuation_room_score_in_unit_interval():
  out = compute_valuation_room(_fin(), _prosperity())
  assert 0.0 <= out.score <= 1.0
  assert 0.3 <= out.data_completeness <= 1.0


# ── config-level invariants ───────────────────────────────────
def test_all_weight_profiles_sum_to_one():
  profiles = get_stage_config("stage3")["weight_profiles"]
  for name, profile in profiles.items():
    total = sum(profile["weights"].values())
    assert total == pytest.approx(1.0, abs=1e-9), (
      f"profile {name} weights sum to {total}"
    )


def test_all_profiles_include_valuation_room_weight():
  profiles = get_stage_config("stage3")["weight_profiles"]
  for name, profile in profiles.items():
    assert "valuation_room" in profile["weights"], (
      f"profile {name} missing valuation_room weight"
    )
    assert 0.05 <= profile["weights"]["valuation_room"] <= 0.20


def test_valuation_room_subweights_sum_to_one():
  sub = get_stage_config("stage3")["factors"]["valuation_room"]["weights_sub"]
  assert sum(sub.values()) == pytest.approx(1.0, abs=1e-9)


# ── S3.P0.5 — value trap + regime gating ──────────────────────
def test_value_trap_killed_by_momentum_filter():
  """Cheap PE + falling price → value trap → trap_gate suppresses."""
  hist = list(range(60, 120))                              # PE history high
  trap = _fin(
    pe_ttm=20.0,                                          # below historic 60 → cheap
    pe_history=hist,
    peer_pe=40.0,                                         # cheaper than peers
    rev_cagr=0.10,
  )
  trap.recent_return_60d = -0.20                          # price keeps falling 20%
  out = compute_valuation_room(trap, _prosperity(), regime_score=1.0)
  # Even with PE/PEG/relative_pe all attractive, the price-drop trap_gate
  # should knock the score well below the "no-trap" baseline.
  baseline = _fin(pe_ttm=20.0, pe_history=hist, peer_pe=40.0, rev_cagr=0.10)
  baseline.recent_return_60d = 0.10                       # healthy bounce
  base_out = compute_valuation_room(baseline, _prosperity(), regime_score=1.0)
  assert out.score < base_out.score - 0.20                # trap penalty visible


def test_bear_regime_collapses_factor_to_neutral():
  hist = list(range(60, 120))
  cheap = _fin(pe_ttm=20.0, pe_history=hist, peer_pe=40.0, rev_cagr=0.30)
  cheap.recent_return_60d = 0.10                          # healthy
  bull = compute_valuation_room(cheap, _prosperity(), regime_score=1.0).score
  bear = compute_valuation_room(cheap, _prosperity(), regime_score=0.0).score
  neutral = compute_valuation_room(cheap, _prosperity(), regime_score=0.5).score
  assert bull > 0.65                                      # bull: full credit
  assert abs(bear - 0.5) < 0.01                           # bear: collapses to 0.5
  assert neutral == pytest.approx(0.5 + (bull - 0.5) * 0.5, abs=0.01)


def test_momentum_confirm_neutral_when_missing():
  hist = list(range(60, 120))
  fin = _fin(pe_ttm=25.0, pe_history=hist, peer_pe=30.0, rev_cagr=0.20)
  # recent_return_60d intentionally left None
  out = compute_valuation_room(fin, _prosperity(), regime_score=1.0)
  assert out.breakdown["momentum_confirm_score"] == 0.5
  assert out.breakdown["trap_gate_mult"] == 1.0           # neutral → full pass


def test_valuation_room_regime_breakdown_visible():
  hist = list(range(60, 120))
  fin = _fin(pe_ttm=25.0, pe_history=hist, peer_pe=30.0, rev_cagr=0.20)
  fin.recent_return_60d = 0.05
  out = compute_valuation_room(fin, _prosperity(), regime_score=0.7)
  assert out.breakdown["regime_score"] == pytest.approx(0.7)
  assert "pre_gate_score" in out.breakdown
