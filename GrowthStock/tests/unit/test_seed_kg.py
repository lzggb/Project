"""Smoke test: seed YAML loads into KG without error."""

from __future__ import annotations

from datetime import date

from growthstock.kg.networkx_store import NetworkXKGStore
from growthstock.kg.seed import load_seed_into


def test_seed_loads_with_many_edges():
  store = NetworkXKGStore()
  n = load_seed_into(store, valid_from=date(2024, 1, 1))
  assert n > 50, f"expected at least 50 seed edges, got {n}"
  # Spot-check a known industry
  ups = store.upstreams_of("光模块", as_of=date(2026, 6, 10), min_confidence=0.5)
  assert any(u.upstream_ts_code == "300308.SZ" for u in ups), \
    "中际旭创 should appear in 光模块 upstream after seed load"
