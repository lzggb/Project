"""Unit tests for sector_heat multi-source fusion (S4.P0.4.1)."""

from __future__ import annotations

from datetime import date

import pytest

from growthstock.schemas import (
  Evidence,
  FactorScoreDetail,
  RiskFlags,
  ScoredUpstream,
  UpstreamCandidate,
  UpstreamSegment,
)
from growthstock.stages.stage4_risk.stage4_graph import _compute_sector_heat_map


def _fd(score: float) -> FactorScoreDetail:
  return FactorScoreDetail(score=score, breakdown={}, data_completeness=0.9)


def _pick(ts_code: str, industry: str) -> "FinalPick":              # noqa: F821
  from growthstock.schemas import FinalPick
  return FinalPick(
    ts_code=ts_code, name=ts_code, downstream_industry=industry,
    stage3_total_score=70.0, stage3_confidence=0.8,
    dimensions={}, risk_flags=RiskFlags(),
    health_score=70.0, composite_score=70.0, final_confidence=0.8,
  )


# ── tilt-only path ───────────────────────────────────────────
def test_tilt_only_contributes_at_most_half():
  picks = [_pick("A.SZ", "光模块"), _pick("B.SZ", "光模块"), _pick("C.SZ", "光模块")]
  state = {"emerging_industries": [], "industries_with_meta": [
    type("M", (), {"industry": "光模块",
                   "type": type("T", (), {"value": "double_confirmed"})})()
  ]}
  ret_by_ts = {"A.SZ": None, "B.SZ": None, "C.SZ": None}        # no realised returns
  heat = _compute_sector_heat_map(picks, ret_by_ts, state)
  # double_confirmed → tilt=0.5; capped at 0.50; no other source contributes
  assert heat["光模块"] == pytest.approx(0.50, abs=0.01)


# ── realised-return path ────────────────────────────────────
def test_realised_return_drives_heat_when_tilt_zero():
  picks = [_pick("A.SZ", "电池"), _pick("B.SZ", "电池"), _pick("C.SZ", "电池")]
  state = {"emerging_industries": [], "industries_with_meta": []}
  # Industry peers averaged +20% over 60d — clearly hot
  ret_by_ts = {"A.SZ": 0.20, "B.SZ": 0.18, "C.SZ": 0.22}
  heat = _compute_sector_heat_map(picks, ret_by_ts, state)
  # avg = 0.20 >= 0.15 → +0.40 from realised return; no tilt or priority
  assert heat["电池"] == pytest.approx(0.40, abs=0.02)


def test_cold_sector_low_heat():
  picks = [_pick("A.SZ", "煤炭"), _pick("B.SZ", "煤炭"), _pick("C.SZ", "煤炭")]
  state = {"emerging_industries": [], "industries_with_meta": []}
  ret_by_ts = {"A.SZ": -0.05, "B.SZ": -0.10, "C.SZ": 0.02}     # bleeding sector
  heat = _compute_sector_heat_map(picks, ret_by_ts, state)
  assert heat["煤炭"] <= 0.10


# ── full fusion ──────────────────────────────────────────────
def test_full_fusion_caps_at_one():
  picks = [_pick("A.SZ", "半导体"), _pick("B.SZ", "半导体"), _pick("C.SZ", "半导体")]
  state = {
    "emerging_industries": [
      type("E", (), {"industry": "半导体", "resonance_score": 6.0})(),
    ],
    "industries_with_meta": [
      type("M", (), {"industry": "半导体",
                     "type": type("T", (), {"value": "double_confirmed"})})()
    ],
    "fused_industries": [
      type("F", (), {"industry": "半导体", "priority": "high"})(),
    ],
  }
  ret_by_ts = {"A.SZ": 0.30, "B.SZ": 0.25, "C.SZ": 0.20}        # avg ~25%
  heat = _compute_sector_heat_map(picks, ret_by_ts, state)
  assert heat["半导体"] == pytest.approx(1.0, abs=0.01)         # capped


def test_priority_only_modest_contribution():
  picks = [_pick("A.SZ", "光伏"), _pick("B.SZ", "光伏"), _pick("C.SZ", "光伏")]
  state = {
    "emerging_industries": [], "industries_with_meta": [],
    "fused_industries": [
      type("F", (), {"industry": "光伏", "priority": "high"})(),
    ],
  }
  ret_by_ts = {"A.SZ": None, "B.SZ": None, "C.SZ": None}
  heat = _compute_sector_heat_map(picks, ret_by_ts, state)
  assert heat["光伏"] == pytest.approx(0.20, abs=0.01)


def test_no_picks_no_heat():
  heat = _compute_sector_heat_map([], {}, {})
  assert heat == {}


# ── regression: cold sector with bad data shouldn't get free heat ──
def test_missing_data_doesnt_inflate_heat():
  picks = [_pick("A.SZ", "钢铁")]
  state = {}
  ret_by_ts = {"A.SZ": None}
  heat = _compute_sector_heat_map(picks, ret_by_ts, state)
  assert heat["钢铁"] == 0.0
