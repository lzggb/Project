"""Tests for Neo4j adapter — graceful fallback when Neo4j unavailable."""

from __future__ import annotations

import os

import pytest

from growthstock.kg.store import _build_backend, reset_kg_store


def test_default_backend_is_networkx():
  os.environ.pop("KG_BACKEND", None)
  reset_kg_store()
  backend = _build_backend()
  assert type(backend).__name__ == "NetworkXKGStore"


def test_neo4j_without_envs_falls_back_to_networkx():
  os.environ["KG_BACKEND"] = "neo4j"
  # ensure no neo4j creds set
  os.environ.pop("NEO4J_URI", None)
  os.environ.pop("NEO4J_USER", None)
  os.environ.pop("NEO4J_PASSWORD", None)
  reset_kg_store()
  backend = _build_backend()
  # without creds, falls back to NetworkX
  assert type(backend).__name__ == "NetworkXKGStore"
  os.environ.pop("KG_BACKEND", None)


def test_neo4j_store_module_imports():
  """Don't actually connect — just verify the module loads & class shape OK."""
  from growthstock.kg.neo4j_store import Neo4jKGStore

  # Class itself is importable; instantiation requires a live DB
  assert Neo4jKGStore.__name__ == "Neo4jKGStore"
  # Methods required by KGStore protocol are present
  for method in ("upsert_supply", "upstreams_of", "downstreams_of",
                 "get_edge", "snapshot", "load"):
    assert hasattr(Neo4jKGStore, method), f"missing {method}"


@pytest.mark.skipif("neo4j" not in __import__("sys").modules
                    and __import__("importlib").util.find_spec("neo4j") is None,
                    reason="neo4j driver not installed")
def test_neo4j_driver_available_when_installed():
  import neo4j
  assert neo4j is not None
