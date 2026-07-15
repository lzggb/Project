"""Verify same as_of_date produces same KG state across runs."""

from __future__ import annotations

from datetime import date

import pytest

from growthstock.kg import rebuild_from_seed, reset_kg_store
from growthstock.kg.store import SupplyEdge
from growthstock.schemas import Evidence


def _bogus_edge(ts="999999.SZ") -> SupplyEdge:
  return SupplyEdge(
    upstream_ts_code=ts, upstream_name="测试公司",
    downstream_industry="光模块", segment="污染环节",
    strength=0.5, confidence=0.5,
    valid_from=date(2024, 1, 1),
    evidence=[Evidence(source_type="research_report", doc_id="bogus",
                       quote="injected", publish_date=date(2024, 1, 1),
                       extracted_by="rule")],
    extraction_methods=["research_report"],
  )


def test_rebuild_from_seed_drops_runtime_writes():
  reset_kg_store()
  kg = rebuild_from_seed()
  before = len(kg)

  # Simulate a Stage 2 write
  kg.upsert_supply(_bogus_edge())
  assert len(kg) == before + 1

  # Rebuild should erase the runtime write
  kg2 = rebuild_from_seed()
  assert len(kg2) == before


def test_seed_size_is_deterministic():
  """Multiple seed reloads must produce the same edge count."""
  reset_kg_store()
  a = rebuild_from_seed()
  size_a = len(a)
  reset_kg_store()
  b = rebuild_from_seed()
  size_b = len(b)
  assert size_a == size_b


def test_reset_kg_store_does_not_touch_snapshot_by_default(tmp_path):
  """reset_kg_store(delete_snapshot=False) must NEVER unlink files.

  Without this guard, running tests would silently wipe the production
  data/cache/kg_snapshot.pkl that ingest commands have populated.
  """
  reset_kg_store()
  kg = rebuild_from_seed()
  snap = tmp_path / "kg_snap.pkl"
  kg.snapshot(str(snap))
  assert snap.exists()
  reset_kg_store()                                # no delete_snapshot
  assert snap.exists()
