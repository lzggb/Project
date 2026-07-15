"""Unit tests for profile selector + composer + ranker."""

from __future__ import annotations

import pytest

from growthstock.schemas import (
  Evidence,
  FactorScoreDetail,
  ScoredUpstream,
  UpstreamCandidate,
  UpstreamSegment,
)
from growthstock.stages.stage3_scoring.composer import (
  composite_score,
  compute_confidence,
  fuse_with_qualitative_moat,
)
from growthstock.stages.stage3_scoring.profile_selector import select_profile
from growthstock.stages.stage3_scoring.ranker import (
  rank_dual,
  top_global,
  top_per_industry,
)


def test_select_profile_for_tech_industry():
  name, weights = select_profile("光模块")
  assert name == "tech"
  assert weights["moat"] == 0.30                # P0.3 — rebalanced for valuation_room


def test_select_profile_for_cyclic_industry():
  name, weights = select_profile("储能")
  assert name == "cyclic"
  assert weights["elasticity"] == 0.30          # P0.3 — rebalanced for valuation_room


def test_select_profile_falls_back_to_default():
  name, weights = select_profile("某不存在行业ZZZ")
  assert name == "default"
  assert sum(weights.values()) == pytest.approx(1.0)


def _fd(score: float):
  return FactorScoreDetail(score=score, breakdown={}, data_completeness=0.9)


def test_composite_score_zero_to_hundred():
  factors = {"exposure": _fd(0.5), "elasticity": _fd(0.5),
             "moat": _fd(0.5), "growth": _fd(0.5)}
  weights = {"exposure": 0.25, "elasticity": 0.25, "moat": 0.25, "growth": 0.25}
  s = composite_score(factors, weights)
  assert 49.0 <= s <= 51.0


def test_compose_confidence_combines_completeness_and_stage2():
  factors = {"exposure": _fd(0.8), "elasticity": _fd(0.8),
             "moat": _fd(0.8), "growth": _fd(0.8)}
  c = compute_confidence(factors, stage2_confidence=0.8)
  assert 0.7 <= c <= 0.95


def test_fuse_qualitative_moat_lifts_low_quant():
  quant = _fd(0.3)
  fused = fuse_with_qualitative_moat(quant, qual_score=0.9)
  assert fused.score > 0.3                     # qualitative pulled it up
  assert "qualitative_score" in fused.breakdown


def _scored(ts_code, industry, total, conf=0.7):
  cand = UpstreamCandidate(
    ts_code=ts_code, name=ts_code,
    upstream_segments=[UpstreamSegment(segment_name="seg")],
    downstream_industry=industry,
    relation_strength=0.8, confidence=0.8,
    evidence=[Evidence(source_type="seed", doc_id="d", quote="q",
                       publish_date=__import__("datetime").date(2026,1,1),
                       extracted_by="rule")],
    discovered_from=["seed"],
  )
  return ScoredUpstream.from_candidate(
    cand, exposure=_fd(0.5), elasticity=_fd(0.5),
    moat=_fd(0.5), growth=_fd(0.5), valuation_room=_fd(0.5),
    weight_profile="default",
    weights_used={
      "exposure": 0.25, "elasticity": 0.25, "moat": 0.20,
      "growth": 0.20, "valuation_room": 0.10,
    },
    total_score=total, confidence=conf,
  )


def test_ranker_filters_below_threshold_and_assigns_ranks():
  items = [
    _scored("A.SZ", "光模块", 80, conf=0.8),
    _scored("B.SZ", "光模块", 75, conf=0.75),
    _scored("C.SZ", "电池", 70, conf=0.6),
    _scored("D.SZ", "光模块", 20, conf=0.3),   # filtered out (low conf/score)
  ]
  ranked = rank_dual(items)
  assert len(ranked) == 3
  per = top_per_industry(ranked, n=2)
  assert len(per["光模块"]) == 2
  assert per["光模块"][0].ts_code == "A.SZ"
  glb = top_global(ranked, n=10)
  assert glb[0].rank_global == 1
  assert glb[0].ts_code == "A.SZ"
