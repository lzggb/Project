"""NetworkX-backed in-memory KG store. Fast iteration, easy to inspect.

Edges are keyed by (upstream_ts_code, downstream_industry, segment) so that
the same supplier can supply different segments to the same industry without
collision.
"""

from __future__ import annotations

import json
import pickle
from datetime import date
from pathlib import Path
from typing import Any

import networkx as nx

from growthstock.kg.store import SupplyEdge
from growthstock.utils.logger import logger


class NetworkXKGStore:
  """Directed multigraph: Company -[SUPPLIES_TO]-> Industry/Segment."""

  def __init__(self) -> None:
    self._g: nx.MultiDiGraph = nx.MultiDiGraph()
    self._edges: dict[tuple[str, str, str], SupplyEdge] = {}

  # ── core ────────────────────────────────────────────────────
  def upsert_supply(self, edge: SupplyEdge) -> None:
    key = (edge.upstream_ts_code, edge.downstream_industry, edge.segment)
    existing = self._edges.get(key)
    if existing is None:
      self._edges[key] = edge
    else:
      # merge: keep max strength, accumulate evidence and methods. For M2
      # business-quality fields we take the max disclosed (any explicit
      # research_report extraction beats a None on an older edge).
      def _max_or_none(a: float | None, b: float | None) -> float | None:
        if a is None: return b
        if b is None: return a
        return max(a, b)

      merged_evidence = {e.doc_id: e for e in existing.evidence + edge.evidence}
      merged_methods = list({*existing.extraction_methods, *edge.extraction_methods})
      self._edges[key] = SupplyEdge(
        upstream_ts_code=edge.upstream_ts_code,
        upstream_name=edge.upstream_name or existing.upstream_name,
        downstream_industry=edge.downstream_industry,
        segment=edge.segment,
        strength=max(existing.strength, edge.strength),
        confidence=max(existing.confidence, edge.confidence),
        business_exposure_pct=edge.business_exposure_pct or existing.business_exposure_pct,
        valid_from=_earliest(existing.valid_from, edge.valid_from),
        valid_to=_latest(existing.valid_to, edge.valid_to),
        evidence=list(merged_evidence.values()),
        extraction_methods=merged_methods,
        market_share_pct=_max_or_none(existing.market_share_pct, edge.market_share_pct),
        orders_growth_yoy=_max_or_none(existing.orders_growth_yoy, edge.orders_growth_yoy),
        domestic_replacement=_max_or_none(
          existing.domestic_replacement, edge.domestic_replacement,
        ),
        customer_companies=sorted({*existing.customer_companies, *edge.customer_companies}),
      )

    # mirror into networkx for graph queries
    self._g.add_node(edge.upstream_ts_code, kind="company", name=edge.upstream_name)
    self._g.add_node(edge.downstream_industry, kind="industry")
    self._g.add_edge(
      edge.upstream_ts_code, edge.downstream_industry,
      key=edge.segment, **_edge_attrs(self._edges[key]),
    )

  def get_edge(
    self, upstream_ts_code: str, downstream_industry: str, segment: str
  ) -> SupplyEdge | None:
    return self._edges.get((upstream_ts_code, downstream_industry, segment))

  def upstreams_of(
    self, industry: str, *, as_of: date,
    min_confidence: float = 0.5, min_strength: float = 0.3,
  ) -> list[SupplyEdge]:
    out: list[SupplyEdge] = []
    for edge in self._edges.values():
      if edge.downstream_industry != industry:
        continue
      if edge.confidence < min_confidence or edge.strength < min_strength:
        continue
      if not edge.active_at(as_of):
        continue
      out.append(edge)
    out.sort(key=lambda e: -(e.strength * e.confidence))
    return out

  def downstreams_of(self, ts_code: str, *, as_of: date) -> list[SupplyEdge]:
    return [e for e in self._edges.values()
            if e.upstream_ts_code == ts_code and e.active_at(as_of)]

  def industries_served_by(
    self, ts_code: str, *, as_of: date,
    min_confidence: float = 0.5, min_strength: float = 0.3,
  ) -> list[str]:
    """M4 reverse index — distinct downstream industries a supplier serves.

    Lets Stage 2 detect "通吃型"卖铲人: a single ts_code that appears as
    upstream in multiple hot themes simultaneously.
    """
    industries: set[str] = set()
    for e in self._edges.values():
      if e.upstream_ts_code != ts_code:
        continue
      if e.confidence < min_confidence or e.strength < min_strength:
        continue
      if not e.active_at(as_of):
        continue
      industries.add(e.downstream_industry)
    return sorted(industries)

  def suppliers_serving_customer(
    self, customer_ts_code: str, *, as_of: date,
  ) -> list[SupplyEdge]:
    """M4 reverse-index: edges whose customer_companies includes this code."""
    return [
      e for e in self._edges.values()
      if customer_ts_code in (e.customer_companies or [])
      and e.active_at(as_of)
    ]

  # ── persistence ─────────────────────────────────────────────
  def snapshot(self, path: str) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
      pickle.dump({"edges": self._edges}, f)
    logger.info(f"KG snapshot saved → {path} ({len(self._edges)} edges)")

  def load(self, path: str) -> None:
    """Merge snapshot edges on top of whatever is already loaded.

    Previously this replaced `_edges` outright, which silently dropped any
    newly-added seed industries (the snapshot from an older seed would
    overwrite the fresh seed). We now upsert each edge so seed and snapshot
    coexist; same-key edges merge their evidence via upsert_supply. Each
    edge is canonicalized against the EntityResolver master so renamed
    companies and dangling ts_codes don't leak in.
    """
    p = Path(path)
    if not p.exists():
      return
    with p.open("rb") as f:
      data = pickle.load(f)

    from growthstock.tools.entity_resolver import load_master_sync
    master = load_master_sync()
    dropped = 0
    for e in data["edges"].values():
      if master:
        canonical = master.get(e.upstream_ts_code)
        if canonical is None:
          dropped += 1
          continue
        if canonical != e.upstream_name:
          e = SupplyEdge(
            upstream_ts_code=e.upstream_ts_code,
            upstream_name=canonical,
            downstream_industry=e.downstream_industry,
            segment=e.segment,
            strength=e.strength,
            confidence=e.confidence,
            business_exposure_pct=e.business_exposure_pct,
            valid_from=e.valid_from,
            valid_to=e.valid_to,
            evidence=e.evidence,
            extraction_methods=e.extraction_methods,
          )
      self.upsert_supply(e)
    if dropped:
      from growthstock.utils.logger import logger
      logger.warning(f"KG load dropped {dropped} snapshot edges (orphan ts_code)")

  def __len__(self) -> int:
    return len(self._edges)


def _edge_attrs(e: SupplyEdge) -> dict[str, Any]:
  return {
    "segment": e.segment,
    "strength": e.strength,
    "confidence": e.confidence,
    "methods": e.extraction_methods,
    "valid_from": e.valid_from,
    "valid_to": e.valid_to,
  }


def _earliest(a: date | None, b: date | None) -> date | None:
  if a is None: return b
  if b is None: return a
  return min(a, b)


def _latest(a: date | None, b: date | None) -> date | None:
  if a is None or b is None:
    return None                # null = still valid (open-ended)
  return max(a, b)


_ = json                       # placeholder (json kept for future export)
