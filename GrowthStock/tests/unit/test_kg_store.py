"""Unit tests for the KG store."""

from __future__ import annotations

from datetime import date

from growthstock.kg.networkx_store import NetworkXKGStore
from growthstock.kg.store import SupplyEdge
from growthstock.schemas import Evidence


def _edge(ts_code="300308.SZ", name="中际旭创", industry="光模块",
          segment="光芯片", strength=0.95, confidence=0.8,
          valid_from=date(2024, 1, 1), valid_to=None):
  return SupplyEdge(
    upstream_ts_code=ts_code, upstream_name=name,
    downstream_industry=industry, segment=segment,
    strength=strength, confidence=confidence,
    valid_from=valid_from, valid_to=valid_to,
    evidence=[Evidence(source_type="seed", doc_id="test/1",
                       quote="test", publish_date=valid_from,
                       extracted_by="rule")],
    extraction_methods=["seed"],
  )


def test_upsert_and_retrieve():
  store = NetworkXKGStore()
  store.upsert_supply(_edge())
  ups = store.upstreams_of("光模块", as_of=date(2026, 6, 10))
  assert len(ups) == 1
  assert ups[0].upstream_ts_code == "300308.SZ"


def test_point_in_time_filter():
  store = NetworkXKGStore()
  store.upsert_supply(_edge(valid_from=date(2024, 1, 1), valid_to=date(2025, 1, 1)))
  # as_of after valid_to → excluded
  assert store.upstreams_of("光模块", as_of=date(2026, 6, 10)) == []
  # as_of within window
  assert len(store.upstreams_of("光模块", as_of=date(2024, 6, 1))) == 1


def test_upsert_merges_evidence_and_methods():
  store = NetworkXKGStore()
  e1 = _edge(strength=0.6, confidence=0.7)
  e1.extraction_methods = ["seed"]
  e2 = _edge(strength=0.9, confidence=0.85)
  e2.extraction_methods = ["research_report"]
  e2.evidence = [Evidence(source_type="research_report", doc_id="r/1",
                          quote="quote", publish_date=date(2026, 1, 1),
                          extracted_by="llm-sonnet")]
  store.upsert_supply(e1)
  store.upsert_supply(e2)
  edge = store.get_edge("300308.SZ", "光模块", "光芯片")
  assert edge.strength == 0.9                       # max wins
  assert edge.confidence == 0.85
  assert set(edge.extraction_methods) == {"seed", "research_report"}
  assert len(edge.evidence) == 2


def test_min_confidence_filter():
  store = NetworkXKGStore()
  store.upsert_supply(_edge(confidence=0.4))
  store.upsert_supply(_edge(ts_code="002463.SZ", name="沪电股份",
                            segment="PCB", confidence=0.8))
  hi = store.upstreams_of("光模块", as_of=date(2026, 6, 10), min_confidence=0.6)
  assert len(hi) == 1 and hi[0].upstream_ts_code == "002463.SZ"


def test_snapshot_and_load(tmp_path):
  store = NetworkXKGStore()
  store.upsert_supply(_edge())
  path = tmp_path / "kg.pkl"
  store.snapshot(str(path))

  store2 = NetworkXKGStore()
  store2.load(str(path))
  assert len(store2) == 1
  ups = store2.upstreams_of("光模块", as_of=date(2026, 6, 10))
  assert ups and ups[0].upstream_ts_code == "300308.SZ"
