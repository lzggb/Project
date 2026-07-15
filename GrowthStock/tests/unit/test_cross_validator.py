"""Unit tests for cross_validator."""

from __future__ import annotations

from datetime import date

from growthstock.schemas import Evidence, UpstreamCandidate, UpstreamSegment
from growthstock.stages.stage2_supply.cross_validator import cross_validate


def _cand(ts_code="300308.SZ", industry="光模块", strength=0.5,
          confidence=0.7, sources=("research_report",),
          segment="光芯片"):
  return UpstreamCandidate(
    ts_code=ts_code, name="中际旭创",
    upstream_segments=[UpstreamSegment(segment_name=segment)],
    downstream_industry=industry,
    relation_strength=strength, confidence=confidence,
    evidence=[Evidence(source_type=sources[0], doc_id=f"d/{ts_code}/{segment}",
                       quote="q", publish_date=date(2026, 1, 1),
                       extracted_by="rule")],
    discovered_from=list(sources),
  )


def test_single_source_passes_through():
  out = cross_validate({"research_llm": [_cand(strength=0.6, confidence=0.7)]})
  assert len(out) == 1
  assert out[0].is_double_confirmed is False


def test_two_source_boosts_strength_and_confidence():
  c1 = _cand(strength=0.5, confidence=0.7, sources=("research_report",))
  c2 = _cand(strength=0.5, confidence=0.7, sources=("kg",))
  out = cross_validate({"research_llm": [c1], "kg_inference": [c2]})
  assert len(out) == 1
  v = out[0]
  assert v.is_double_confirmed is True
  assert v.relation_strength > 0.5
  assert v.confidence > 0.7


def test_financial_verified_flag():
  c1 = _cand(sources=("financial_report",))
  c2 = _cand(sources=("research_report",))
  out = cross_validate({"financial": [c1], "research_llm": [c2]})
  assert out[0].is_financial_verified is True
  # financial path yields strongest source bonus
  assert out[0].relation_strength > 0.5


def test_different_segments_kept_separately():
  c1 = _cand(segment="光芯片", sources=("research_report",))
  c2 = _cand(segment="PCB", sources=("research_report",))
  out = cross_validate({"research_llm": [c1, c2]})
  assert len(out) == 1                  # same ts_code+industry, merged
  segments = {s.segment_name for s in out[0].upstream_segments}
  assert segments == {"光芯片", "PCB"}


def test_evidence_dedup_by_doc_id():
  c1 = _cand(sources=("research_report",))
  c2 = _cand(sources=("research_report",))   # same doc_id (deterministic)
  out = cross_validate({"a": [c1], "b": [c2]})
  assert len(out[0].evidence) == 1
