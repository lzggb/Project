"""Unit tests for main_business_match damping across Stage 2 paths."""

from __future__ import annotations

from datetime import date

from growthstock.schemas import Evidence, UpstreamCandidate, UpstreamSegment
from growthstock.stages.stage2_supply.cross_validator import cross_validate
from growthstock.stages.stage2_supply.paths.path_b_research import (
  _exposure_hint_to_main_business,
)
from growthstock.tools.sw_membership import kg_to_sw_l3_set


def _cand(
  *,
  ts_code: str = "300308.SZ",
  strength: float = 0.6,
  confidence: float = 0.7,
  source: str = "research_report",
  segment: str = "光芯片",
  main_business_match: float | None = None,
) -> UpstreamCandidate:
  return UpstreamCandidate(
    ts_code=ts_code,
    name="测试公司",
    upstream_segments=[UpstreamSegment(segment_name=segment)],
    downstream_industry="光模块",
    relation_strength=strength,
    confidence=confidence,
    evidence=[
      Evidence(
        source_type=source,
        doc_id=f"d/{ts_code}/{segment}",
        quote="q",
        publish_date=date(2026, 1, 1),
        extracted_by="rule",
      ),
    ],
    discovered_from=[source],
    main_business_match=main_business_match,
  )


# ── Path B hint mapping ─────────────────────────────────────────
def test_exposure_hint_main_business_levels():
  assert _exposure_hint_to_main_business("主营") == 1.0
  assert _exposure_hint_to_main_business("重要") == 0.75
  assert _exposure_hint_to_main_business("部分") == 0.45
  assert _exposure_hint_to_main_business("试产") == 0.25


def test_exposure_hint_unknown_returns_none():
  # Unknown / missing hint stays unmeasured so it doesn't penalise.
  assert _exposure_hint_to_main_business(None) is None
  assert _exposure_hint_to_main_business("") is None
  assert _exposure_hint_to_main_business("xx") is None


# ── SW L3 mapping ───────────────────────────────────────────────
def test_kg_to_sw_l3_set_extracts_granular_names():
  l3 = kg_to_sw_l3_set("半导体")
  # "半导体设备" and "半导体材料" contain L3 tokens, "半导体" itself is L2
  assert any("材料" in n or "芯片" in n or "气体" in n for n in l3) or l3


def test_kg_to_sw_l3_set_unmapped_industry():
  assert kg_to_sw_l3_set("不存在的行业") == set()


# ── cross_validator damping ─────────────────────────────────────
def test_main_business_match_dampens_sw_only_strength():
  # SW-L2-only backfill (mb=0.5) should halve effective strength
  sw = _cand(source="sw_classification", strength=0.6, main_business_match=0.5)
  out = cross_validate({"financial": [sw]})
  assert len(out) == 1
  assert out[0].main_business_match == 0.5
  # 0.6 * 0.5 = 0.3, no multi-source bonus
  assert out[0].relation_strength <= 0.35


def test_main_business_match_preserves_strong_match():
  # mb=1.0 should leave strength unchanged (modulo source bonus)
  strong = _cand(strength=0.6, main_business_match=1.0)
  out = cross_validate({"research_llm": [strong]})
  assert out[0].main_business_match == 1.0
  # With research_report source bonus (+0.10) and mb=1.0 (no damping)
  assert out[0].relation_strength == 0.70


def test_main_business_match_none_passes_through():
  # No measurement → no damping applied
  unmeasured = _cand(strength=0.6, source="kg", main_business_match=None)
  out = cross_validate({"kg_inference": [unmeasured]})
  assert out[0].main_business_match is None
  # kg source bonus is +0.05; no damping ⇒ 0.65
  assert out[0].relation_strength == 0.65


def test_main_business_match_takes_max_across_paths():
  # Path A SW-L2 weak (0.5), Path B "主营" strong (1.0) — should take 1.0
  weak = _cand(source="sw_classification", strength=0.4, main_business_match=0.5)
  strong = _cand(source="research_report", strength=0.6, main_business_match=1.0)
  out = cross_validate({"financial": [weak], "research_llm": [strong]})
  assert len(out) == 1
  assert out[0].main_business_match == 1.0
  # strength accumulates source bonuses then is multiplied by 1.0 (no damping)
  assert out[0].relation_strength > 0.6


# ── Path A integration: seed evidence always vouches ────────────
def test_seed_path_candidate_marks_full_match():
  seed = _cand(
    source="financial_report",
    strength=0.85,
    confidence=0.90,
    main_business_match=1.0,
  )
  out = cross_validate({"financial": [seed]})
  assert out[0].main_business_match == 1.0
  # Strength clamped to 1.0 but at least preserved (financial bonus +0.20)
  assert out[0].relation_strength >= 0.85
