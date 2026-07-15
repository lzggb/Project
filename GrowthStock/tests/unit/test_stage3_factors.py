"""Unit tests for Stage 3 four factors."""

from __future__ import annotations

from datetime import date

import pytest

from growthstock.schemas import Evidence, UpstreamCandidate, UpstreamSegment
from growthstock.stages.stage3_scoring.data_prep import (
  CompanyFinancials,
  IndustryProsperity,
  fetch_company_financials,
  fetch_downstream_prosperity,
)
from growthstock.stages.stage3_scoring.factors.elasticity import compute_elasticity
from growthstock.stages.stage3_scoring.factors.exposure import compute_exposure
from growthstock.stages.stage3_scoring.factors.growth import compute_growth
from growthstock.stages.stage3_scoring.factors.moat import compute_moat


def _cand(ts_code="300308.SZ", industry="光模块"):
  return UpstreamCandidate(
    ts_code=ts_code, name=ts_code,
    upstream_segments=[UpstreamSegment(segment_name="光芯片")],
    downstream_industry=industry,
    relation_strength=0.95, confidence=0.9,
    evidence=[Evidence(source_type="seed", doc_id="t/1", quote="q",
                       publish_date=date(2026, 1, 1), extracted_by="rule")],
    discovered_from=["seed"],
  )


@pytest.mark.asyncio
async def test_exposure_within_unit_interval():
  c = _cand()
  fin = await fetch_company_financials(c.ts_code, industry=c.downstream_industry,
                                       as_of="2026-06-15")
  prosperity = await fetch_downstream_prosperity(c.downstream_industry, "2026-06-15")
  out = compute_exposure(c, fin, prosperity)
  assert 0.0 <= out.score <= 1.0
  assert "relation_strength" in out.breakdown


@pytest.mark.asyncio
async def test_elasticity_returns_score_and_beta():
  c = _cand()
  fin = await fetch_company_financials(c.ts_code, industry=c.downstream_industry,
                                       as_of="2026-06-15")
  prosperity = await fetch_downstream_prosperity(c.downstream_industry, "2026-06-15")
  out = compute_elasticity(fin, prosperity)
  assert 0.0 <= out.score <= 1.0
  assert "beta" in out.breakdown


@pytest.mark.asyncio
async def test_moat_combines_5_subfactors():
  c = _cand()
  fin = await fetch_company_financials(c.ts_code, industry=c.downstream_industry,
                                       as_of="2026-06-15")
  out = compute_moat(fin)
  assert 0.0 <= out.score <= 1.0
  assert "hhi_rank" in out.breakdown
  assert "patent_score" in out.breakdown


@pytest.mark.asyncio
async def test_growth_combines_5_subfactors():
  c = _cand()
  fin = await fetch_company_financials(c.ts_code, industry=c.downstream_industry,
                                       as_of="2026-06-15")
  out = compute_growth(fin)
  assert 0.0 <= out.score <= 1.0
  assert "revenue_cagr_score" in out.breakdown


def test_elasticity_fallback_with_insufficient_data():
  fin = CompanyFinancials(ts_code="000000.SZ", quarterly_revenue_yoy=[(date(2024,1,1), 0.1)])
  prosperity = IndustryProsperity(industry="x", as_of=date(2026,6,15),
                                  composite_growth=0.1, data_completeness=0.5)
  out = compute_elasticity(fin, prosperity)
  assert out.breakdown.get("fallback") == 1.0
