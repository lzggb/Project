"""Unit tests for Stage 4 financial health, red-line engine, optimizer."""

from __future__ import annotations

import numpy as np
import pytest

from growthstock.schemas import DimensionScore, FinalPick, RiskFlags
from growthstock.stages.stage4_risk.composite_ranker import composite_rank
from growthstock.stages.stage4_risk.data_prep import RiskBundle, fetch_risk_bundle
from growthstock.stages.stage4_risk.dimensions.financial_health import (
  altman_z_score,
  compute_financial_health,
  piotroski_f_score,
)
from growthstock.stages.stage4_risk.dimensions.liquidity import compute_liquidity
from growthstock.stages.stage4_risk.dimensions.tail_risk import compute_tail_risk
from growthstock.stages.stage4_risk.dimensions.technical_risk import compute_technical_risk
from growthstock.stages.stage4_risk.dimensions.valuation_safety import (
  compute_valuation_safety,
)
from growthstock.stages.stage4_risk.health_aggregator import (
  geometric_mean,
  synthesize_health,
)
from growthstock.stages.stage4_risk.portfolio_optimizer import build_portfolio
from growthstock.stages.stage4_risk.red_line_engine import compile_rules, evaluate_rules


@pytest.mark.asyncio
async def test_all_dimensions_emit_unit_scores():
  b = await fetch_risk_bundle("300308.SZ", "2026-06-15")
  for fn in [compute_financial_health, compute_valuation_safety,
             compute_liquidity, compute_tail_risk, compute_technical_risk]:
    score, raw = fn(b)
    assert 0.0 <= score.score <= 1.0
    assert isinstance(raw, dict)


def test_altman_z_strong_company():
  b = RiskBundle(
    ts_code="X", total_assets=1000, total_liabilities=200,
    working_capital=300, retained_earnings=400, ebit=200,
    market_cap=2000, total_revenue=1500,
  )
  z = altman_z_score(b)
  assert z > 3.0           # well above safe zone


def test_piotroski_perfect_score():
  b = RiskBundle(
    ts_code="X",
    total_assets=1000, total_liabilities=400, equity=600,
    working_capital=200, retained_earnings=300, ebit=200, total_revenue=1000,
    net_income=150, net_income_prev=100,
    operating_cashflow=200,                                     # > NI and > 0
    long_term_debt_ratio_yoy=-0.02,                             # debt falling
    shares_issued_yoy=0.0,                                      # no dilution
    gross_margin=0.40, gross_margin_prev=0.35,
  )
  f = piotroski_f_score(b)
  assert f >= 8


def test_red_line_engine_blocks_high_pledge():
  metrics = {"pledge_ratio": 0.80, "goodwill_to_equity": 0.2,
             "audit_opinion": "标准", "adv_20d": 1e9, "z_score": 3.0,
             "f_score": 7, "ocf_to_ni": 0.9, "pe_percentile_5y": 0.3,
             "debt_to_assets": 0.4, "related_party_tx_ratio": 0.1}
  hard, _warn = evaluate_rules(metrics, compile_rules())
  assert any("质押" in h for h in hard)


def test_red_line_engine_passes_clean():
  metrics = {"pledge_ratio": 0.1, "goodwill_to_equity": 0.1,
             "audit_opinion": "标准", "adv_20d": 5e9, "z_score": 3.5,
             "f_score": 8, "ocf_to_ni": 1.1, "pe_percentile_5y": 0.4,
             "debt_to_assets": 0.4, "related_party_tx_ratio": 0.1}
  hard, warn = evaluate_rules(metrics, compile_rules())
  assert hard == []


def test_geometric_mean_penalizes_short_board():
  dims = {
    "a": DimensionScore(dimension="financial", score=0.9, breakdown={}),
    "b": DimensionScore(dimension="valuation", score=0.9, breakdown={}),
    "c": DimensionScore(dimension="liquidity", score=0.1, breakdown={}),   # short board
    "d": DimensionScore(dimension="tail_risk", score=0.9, breakdown={}),
    "e": DimensionScore(dimension="technical", score=0.9, breakdown={}),
  }
  weights = {"a": 0.3, "b": 0.25, "c": 0.15, "d": 0.2, "e": 0.1}
  gm = geometric_mean(dims, weights)
  # arithmetic mean would be ~0.78; geometric drops below 0.65 due to short board
  arithmetic = sum(weights[k] * dims[k].score for k in dims)
  assert gm < arithmetic


def test_synthesize_health_warning_discount():
  dims = {"financial": DimensionScore(dimension="financial", score=0.8, breakdown={}),
          "valuation": DimensionScore(dimension="valuation", score=0.7, breakdown={}),
          "liquidity": DimensionScore(dimension="liquidity", score=0.7, breakdown={}),
          "tail_risk": DimensionScore(dimension="tail_risk", score=0.8, breakdown={}),
          "technical": DimensionScore(dimension="technical", score=0.7, breakdown={})}
  no_warn = synthesize_health(dims, n_warnings=0)
  with_warn = synthesize_health(dims, n_warnings=3)
  assert with_warn < no_warn
  assert no_warn <= 100.0


def test_composite_rank_assigns_scores_and_sorts():
  picks = [
    FinalPick(ts_code="A.SZ", name="A", downstream_industry="光模块",
              stage3_total_score=70, stage3_confidence=0.8,
              dimensions={}, risk_flags=RiskFlags(),
              health_score=80, composite_score=0, final_confidence=0),
    FinalPick(ts_code="B.SZ", name="B", downstream_industry="电池",
              stage3_total_score=60, stage3_confidence=0.7,
              dimensions={}, risk_flags=RiskFlags(),
              health_score=90, composite_score=0, final_confidence=0),
  ]
  out = composite_rank(picks)
  assert all(p.composite_score > 0 for p in out)
  # picks should be sorted descending by composite score
  assert out[0].composite_score >= out[1].composite_score


@pytest.mark.asyncio
async def test_build_portfolio_equal_method():
  bundles = {}
  picks = []
  for ts in ["A.SZ", "B.SZ", "C.SZ", "D.SZ"]:
    b = await fetch_risk_bundle(ts, "2026-06-15")
    bundles[ts] = b
    picks.append(FinalPick(
      ts_code=ts, name=ts, downstream_industry="光模块",
      stage3_total_score=70, stage3_confidence=0.8,
      dimensions={}, risk_flags=RiskFlags(),
      health_score=80, composite_score=75, final_confidence=0.7,
    ))

  port = build_portfolio(picks, bundles, method="equal")
  assert abs(sum(p.target_weight for p in port.picks) - 1.0) < 0.05
  assert port.expected_volatility >= 0
  assert port.optimization_method == "equal"
