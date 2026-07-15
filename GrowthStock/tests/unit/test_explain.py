"""Unit tests for the rule-based rationale generators."""

from __future__ import annotations

from datetime import date

from growthstock.explain import (
  emerging_industry_rationale,
  final_pick_rationale,
  hot_stock_rationale,
  scored_upstream_rationale,
  upstream_candidate_rationale,
)
from growthstock.schemas import (
  EmergingIndustry,
  Evidence,
  FactorBreakdown,
  FactorScoreDetail,
  FinalPick,
  HotStock,
  RiskFlags,
  ScoredUpstream,
  UpstreamCandidate,
  UpstreamSegment,
)


def test_emerging_industry_rationale_mentions_industry_and_sources():
  ei = EmergingIndustry(
    industry="光模块", resonance_score=8.5,
    signal_source_counts={"policy": 2, "tender": 1},
    confidence=0.8, thesis="x",
  )
  text, drivers = emerging_industry_rationale(ei)
  assert "光模块" in text
  assert "policy" in text or "policy×2" in str(drivers)
  assert any("共振分" in d for d in drivers)


def test_hot_stock_rationale_picks_top_factors():
  hs = HotStock(
    ts_code="300308.SZ", name="中际旭创",
    industry_l1="电子", industry_l2="光学光电子",
    hot_score=85.0, quant_score=85.0,
    factor_breakdown=FactorBreakdown(
      momentum=1.5, capital=0.5, earnings=0.3,
      sentiment=0.0, institution=0.0, volprice=0.0, technical=0.0,
    ),
  )
  text, drivers = hot_stock_rationale(hs)
  assert "中际旭创" in text
  # 'momentum' is the top driver
  assert any("动量" in d for d in drivers)


def test_upstream_candidate_rationale_includes_segment_and_strength():
  c = UpstreamCandidate(
    ts_code="002463.SZ", name="沪电股份",
    upstream_segments=[UpstreamSegment(segment_name="高频高速 PCB")],
    downstream_industry="光模块",
    relation_strength=0.95, confidence=0.92,
    evidence=[Evidence(source_type="research_report", doc_id="r1",
                       quote="沪电股份是AI服务器PCB核心供应商",
                       publish_date=date(2025, 12, 1),
                       extracted_by="rule")],
    discovered_from=["research_report", "kg"],
    is_double_confirmed=True, is_financial_verified=False,
  )
  text, drivers = upstream_candidate_rationale(c)
  assert "沪电股份" in text
  assert "光模块" in text
  assert "高频高速 PCB" in text
  assert any("双源" in d for d in drivers)
  # quote leaked into drivers
  assert any("AI" in d for d in drivers)


def _fd(score):
  return FactorScoreDetail(score=score, breakdown={}, data_completeness=0.9)


def test_scored_upstream_rationale_uses_profile_name():
  s = ScoredUpstream(
    ts_code="X", name="测试", downstream_industry="光模块",
    segments=["光芯片"], relation_strength=0.9, stage2_confidence=0.9,
    exposure=_fd(0.7), elasticity=_fd(0.6),
    moat=_fd(0.8), growth=_fd(0.5), valuation_room=_fd(0.55),
    weight_profile="tech",
    weights_used={
      "exposure": 0.22, "elasticity": 0.18, "moat": 0.30,
      "growth": 0.18, "valuation_room": 0.12,
    },
    total_score=72.0, confidence=0.85,
    rank_in_industry=1, rank_global=3,
  )
  text, drivers = scored_upstream_rationale(s)
  assert "科技型" in text
  assert "壁垒" in drivers[1] or "壁垒" in drivers[2]   # moat is top
  assert any("行业内 #1" in d for d in drivers)


def test_final_pick_rationale_blends_with_thesis():
  p = FinalPick(
    ts_code="X", name="某公司", downstream_industry="光模块",
    stage3_total_score=70.0, stage3_confidence=0.8,
    health_score=80.0, composite_score=74.0, final_confidence=0.85,
    risk_flags=RiskFlags(z_score=3.2, f_score=8, pe_percentile_5y=0.4,
                         goodwill_to_equity=0.1, pledge_ratio=0.05),
    investment_thesis="原有 LLM thesis",
    target_weight=0.07,
  )
  text, drivers = final_pick_rationale(p)
  assert "某公司" in text
  assert "Altman-Z 3.20" in text
  assert any("权重" in d for d in drivers)
