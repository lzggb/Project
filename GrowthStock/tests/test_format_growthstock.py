"""Tests for the trade-agents skill's GrowthStock Feishu formatters.

The formatter module lives in the openclaw skill dir (pure dict -> markdown,
no growthstock import), so we add it to sys.path and feed serializer-shaped
dicts.
"""

import sys

import pytest

_SKILL_SCRIPTS = "/Users/lizhigang/.openclaw/workspace/skills/trade-agents/scripts"
if _SKILL_SCRIPTS not in sys.path:
  sys.path.insert(0, _SKILL_SCRIPTS)

import format_growthstock as fg  # noqa: E402


# ------------------------------------------------------------- Stage 0
def test_stage0_empty():
  out = fg.format_stage0([])
  assert "Stage 0" in out
  assert "无新兴信号" in out


def test_stage0_renders_table_and_sources():
  emerging = [{
    "industry": "光模块", "resonance_score": 8.5, "confidence": 0.82,
    "signal_source_counts": {"policy": 2, "capital": 3},
    "near_term_count": 3, "mid_term_count": 1, "long_term_count": 0,
    "thesis": "AI 算力驱动", "rationale": "多源共振", "rationale_drivers": ["政策", "资金"],
  }]
  out = fg.format_stage0(emerging)
  assert "光模块" in out
  assert "policy×2" in out and "capital×3" in out
  assert "3/1/0" in out
  assert "|---|" in out  # markdown table separator


# ------------------------------------------------------------- Stage 1
def test_stage1_industries_and_stocks():
  hot_stocks = [{
    "ts_code": "300308.SZ", "name": "中际旭创",
    "industry_l1": "通信", "industry_l2": "光模块",
    "hot_score": 91.2, "quant_score": 88.0,
    "factor_breakdown": {"llm_score": 85.0, "disagreement": 0.12, "thesis": "龙头"},
    "rationale": "动量强",
  }]
  out = fg.format_stage1(["光模块", "CPO"], hot_stocks)
  assert "光模块" in out and "CPO" in out
  assert "中际旭创" in out
  assert "300308.SZ" in out


def test_stage1_empty_stocks_still_shows_industries():
  out = fg.format_stage1(["电池"], [])
  assert "电池" in out
  assert "Stage 1" in out


# ------------------------------------------------------------- Fusion
def test_fusion_type_cn_mapping():
  meta = [
    {"industry": "光模块", "type": "double_confirmed", "composite_score": 92.0,
     "max_weight": 0.15, "priority": "high", "thesis": "双确认龙头"},
    {"industry": "储能", "type": "emerging", "composite_score": 70.0,
     "max_weight": 0.08, "priority": "mid", "thesis": ""},
  ]
  out = fg.format_fusion(meta)
  assert "双确认" in out and "新兴" in out
  assert "光模块" in out and "储能" in out


# ------------------------------------------------------------- Stage 2
def test_stage2_flags_and_grouping():
  upstream = {
    "光模块": [{
      "ts_code": "002463.SZ", "name": "沪电股份",
      "segments": ["PCB"], "relation_strength": 0.9, "confidence": 0.8,
      "discovered_from": ["kg", "llm"],
      "is_financial_verified": True, "is_double_confirmed": True,
      "rationale": "供货确认",
    }],
  }
  out = fg.format_stage2(upstream)
  assert "光模块" in out
  assert "沪电股份" in out
  assert "FD" in out  # both financial-verified and double-confirmed


def test_stage2_empty():
  out = fg.format_stage2({})
  assert "无候选" in out


# ------------------------------------------------------------- Stage 3
def test_stage3_global_top_sorted():
  scored = [
    {"ts_code": "A", "name": "低分", "downstream_industry": "光模块",
     "total_score": 60.0, "exposure": 0.5, "elasticity": 0.4, "moat": 0.3,
     "growth": 0.6, "confidence": 0.7, "rank_global": 2},
    {"ts_code": "B", "name": "高分", "downstream_industry": "光模块",
     "total_score": 90.0, "exposure": 0.9, "elasticity": 0.8, "moat": 0.7,
     "growth": 0.9, "confidence": 0.9, "rank_global": 1},
  ]
  out = fg.format_stage3(scored)
  # higher total_score row must appear before the lower one
  assert out.index("高分") < out.index("低分")


# ------------------------------------------------------------- Stage 4
def test_stage4_picks_theses_and_portfolio():
  picks = [{
    "ts_code": "300308.SZ", "name": "中际旭创", "downstream_industry": "光模块",
    "composite_score": 88.0, "health_score": 75.0, "final_confidence": 0.83,
    "target_weight": 0.12,
    "risk_flags": {"z_score": 4.2, "f_score": 7, "pe_percentile_5y": 0.65, "warnings": []},
    "thesis": "AI 算力核心受益", "catalysts": ["800G 放量"], "risks": ["估值偏高"],
  }]
  portfolios = {
    "black_litterman": {
      "method": "black_litterman", "expected_return": 0.18,
      "expected_volatility": 0.25, "sharpe": 0.72, "hhi": 0.15,
      "industry_distribution": {"光模块": 0.6, "储能": 0.4},
      "picks": picks,
    }
  }
  out = fg.format_stage4(picks, portfolios)
  assert "中际旭创" in out
  assert "AI 算力核心受益" in out
  assert "800G 放量" in out
  assert "black_litterman" in out
  assert "光模块:60" in out or "光模块:60.0%" in out


def test_stage4_empty():
  out = fg.format_stage4([], {})
  assert "无终选" in out
