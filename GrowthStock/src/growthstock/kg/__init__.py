"""Knowledge Graph layer — provider-agnostic abstraction.

Backends:
  - NetworkX (default, in-memory)
  - Neo4j   (optional; install with `uv pip install '.[kg]'` + set KG_BACKEND=neo4j)
"""

from growthstock.kg.networkx_store import NetworkXKGStore
from growthstock.kg.store import (
  KGStore,
  SupplyEdge,
  get_kg_store,
  rebuild_from_seed,
  reset_kg_store,
)

__all__ = [
  "KGStore", "SupplyEdge", "NetworkXKGStore",
  "get_kg_store", "reset_kg_store", "rebuild_from_seed",
]
