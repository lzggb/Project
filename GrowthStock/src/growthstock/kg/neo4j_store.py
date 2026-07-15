"""Neo4j-backed KG store. Satisfies the KGStore protocol.

Schema:
  (:Company {ts_code, name})-[:SUPPLIES_TO {
      segment, strength, confidence, business_exposure_pct,
      valid_from, valid_to, evidence (json), extraction_methods (json),
  }]->(:Industry {name})

Point-in-time filter:
  WHERE r.valid_from <= $as_of AND (r.valid_to IS NULL OR r.valid_to >= $as_of)

The `neo4j` package is optional. Import failures degrade callers gracefully —
they should use the factory `select_kg_store()` instead of constructing directly.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

from growthstock.kg.store import SupplyEdge
from growthstock.schemas import Evidence
from growthstock.utils.logger import logger


class Neo4jKGStore:
  """Neo4j-backed implementation. Lazy-imports the driver to keep base install slim."""

  def __init__(self, uri: str, user: str, password: str) -> None:
    try:
      from neo4j import GraphDatabase                # local import
    except ImportError as exc:                       # pragma: no cover
      raise RuntimeError(
        "neo4j package missing. Install with: uv pip install 'growthstock[kg]'"
      ) from exc

    self._driver = GraphDatabase.driver(uri, auth=(user, password))
    self._ensure_constraints()
    logger.info(f"Neo4jKGStore connected → {uri}")

  def _ensure_constraints(self) -> None:
    with self._driver.session() as s:
      s.run("CREATE CONSTRAINT company_ts_code IF NOT EXISTS "
            "FOR (c:Company) REQUIRE c.ts_code IS UNIQUE")
      s.run("CREATE CONSTRAINT industry_name IF NOT EXISTS "
            "FOR (i:Industry) REQUIRE i.name IS UNIQUE")

  # ── core ────────────────────────────────────────────────────
  def upsert_supply(self, edge: SupplyEdge) -> None:
    cypher = """
    MERGE (c:Company {ts_code: $ts_code})
      ON CREATE SET c.name = $name
      ON MATCH  SET c.name = coalesce(c.name, $name)
    MERGE (i:Industry {name: $industry})
    MERGE (c)-[r:SUPPLIES_TO {segment: $segment}]->(i)
    ON CREATE SET
      r.strength = $strength,
      r.confidence = $confidence,
      r.business_exposure_pct = $exposure,
      r.valid_from = date($valid_from),
      r.valid_to = CASE WHEN $valid_to IS NULL THEN NULL ELSE date($valid_to) END,
      r.evidence = $evidence_json,
      r.extraction_methods = $methods_json
    ON MATCH SET
      r.strength = CASE WHEN $strength > r.strength THEN $strength ELSE r.strength END,
      r.confidence = CASE WHEN $confidence > r.confidence THEN $confidence ELSE r.confidence END,
      r.business_exposure_pct = coalesce($exposure, r.business_exposure_pct),
      r.evidence = $evidence_json_merged,
      r.extraction_methods = $methods_json_merged
    """

    # Merge evidence + methods at Python level for simplicity
    existing = self.get_edge(edge.upstream_ts_code, edge.downstream_industry, edge.segment)
    if existing:
      merged_methods = list({*existing.extraction_methods, *edge.extraction_methods})
      ev_by_id = {e.doc_id: e for e in existing.evidence + edge.evidence}
      merged_ev = list(ev_by_id.values())
    else:
      merged_methods = list(edge.extraction_methods)
      merged_ev = list(edge.evidence)

    params = {
      "ts_code": edge.upstream_ts_code,
      "name": edge.upstream_name,
      "industry": edge.downstream_industry,
      "segment": edge.segment,
      "strength": float(edge.strength),
      "confidence": float(edge.confidence),
      "exposure": edge.business_exposure_pct,
      "valid_from": edge.valid_from.isoformat() if edge.valid_from else None,
      "valid_to": edge.valid_to.isoformat() if edge.valid_to else None,
      "evidence_json": _ev_to_json(edge.evidence),
      "methods_json": json.dumps(edge.extraction_methods, ensure_ascii=False),
      "evidence_json_merged": _ev_to_json(merged_ev),
      "methods_json_merged": json.dumps(merged_methods, ensure_ascii=False),
    }
    with self._driver.session() as s:
      s.run(cypher, **params)

  def get_edge(
    self, upstream_ts_code: str, downstream_industry: str, segment: str
  ) -> SupplyEdge | None:
    cypher = """
    MATCH (c:Company {ts_code: $ts_code})
          -[r:SUPPLIES_TO {segment: $segment}]->
          (i:Industry {name: $industry})
    RETURN c.name AS name, r AS rel
    """
    with self._driver.session() as s:
      rec = s.run(cypher, ts_code=upstream_ts_code,
                  segment=segment, industry=downstream_industry).single()
    if rec is None:
      return None
    return _record_to_edge(upstream_ts_code, rec["name"], downstream_industry,
                           segment, rec["rel"])

  def upstreams_of(
    self, industry: str, *, as_of: date,
    min_confidence: float = 0.5, min_strength: float = 0.3,
  ) -> list[SupplyEdge]:
    cypher = """
    MATCH (c:Company)-[r:SUPPLIES_TO]->(i:Industry {name: $industry})
    WHERE r.confidence >= $min_conf
      AND r.strength >= $min_str
      AND r.valid_from <= date($as_of)
      AND (r.valid_to IS NULL OR r.valid_to >= date($as_of))
    RETURN c.ts_code AS ts_code, c.name AS name, r AS rel
    ORDER BY r.strength * r.confidence DESC
    """
    edges: list[SupplyEdge] = []
    with self._driver.session() as s:
      for rec in s.run(cypher, industry=industry, min_conf=min_confidence,
                       min_str=min_strength, as_of=as_of.isoformat()):
        edges.append(_record_to_edge(rec["ts_code"], rec["name"],
                                     industry, rec["rel"]["segment"], rec["rel"]))
    return edges

  def downstreams_of(self, ts_code: str, *, as_of: date) -> list[SupplyEdge]:
    cypher = """
    MATCH (c:Company {ts_code: $ts_code})-[r:SUPPLIES_TO]->(i:Industry)
    WHERE r.valid_from <= date($as_of)
      AND (r.valid_to IS NULL OR r.valid_to >= date($as_of))
    RETURN c.name AS name, i.name AS industry, r AS rel
    """
    edges: list[SupplyEdge] = []
    with self._driver.session() as s:
      for rec in s.run(cypher, ts_code=ts_code, as_of=as_of.isoformat()):
        edges.append(_record_to_edge(ts_code, rec["name"], rec["industry"],
                                     rec["rel"]["segment"], rec["rel"]))
    return edges

  # ── persistence ─────────────────────────────────────────────
  def snapshot(self, path: str) -> None:
    """Export to a Python pickle for portability."""
    cypher = """
    MATCH (c:Company)-[r:SUPPLIES_TO]->(i:Industry)
    RETURN c.ts_code AS ts_code, c.name AS name,
           i.name AS industry, r AS rel
    """
    edges_dict: dict[tuple[str, str, str], dict] = {}
    with self._driver.session() as s:
      for rec in s.run(cypher):
        edge = _record_to_edge(rec["ts_code"], rec["name"], rec["industry"],
                               rec["rel"]["segment"], rec["rel"])
        edges_dict[(edge.upstream_ts_code, edge.downstream_industry, edge.segment)] = edge
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
      pickle.dump({"edges": edges_dict}, f)

  def load(self, path: str) -> None:
    """Reload a pickle snapshot into Neo4j."""
    p = Path(path)
    if not p.exists():
      return
    with p.open("rb") as f:
      data = pickle.load(f)
    for edge in data["edges"].values():
      self.upsert_supply(edge)

  def __len__(self) -> int:
    with self._driver.session() as s:
      return s.run("MATCH ()-[r:SUPPLIES_TO]->() RETURN count(r) AS c").single()["c"]

  def close(self) -> None:
    self._driver.close()


# ── helpers ────────────────────────────────────────────────────
def _ev_to_json(evidence: list[Evidence]) -> str:
  items = []
  for e in evidence:
    d = e.model_dump() if hasattr(e, "model_dump") else asdict(e)
    if "publish_date" in d and hasattr(d["publish_date"], "isoformat"):
      d["publish_date"] = d["publish_date"].isoformat()
    items.append(d)
  return json.dumps(items, ensure_ascii=False, default=str)


def _ev_from_json(s: str | None) -> list[Evidence]:
  if not s:
    return []
  try:
    items = json.loads(s)
  except Exception:
    return []
  out: list[Evidence] = []
  for it in items:
    try:
      if isinstance(it.get("publish_date"), str):
        it["publish_date"] = date.fromisoformat(it["publish_date"])
      out.append(Evidence(**it))
    except Exception:                              # pragma: no cover
      continue
  return out


def _record_to_edge(ts_code: str, name: str, industry: str,
                    segment: str, rel: Any) -> SupplyEdge:
  return SupplyEdge(
    upstream_ts_code=ts_code,
    upstream_name=name or ts_code,
    downstream_industry=industry,
    segment=segment,
    strength=float(rel["strength"]),
    confidence=float(rel["confidence"]),
    business_exposure_pct=rel.get("business_exposure_pct"),
    valid_from=_parse_date(rel.get("valid_from")),
    valid_to=_parse_date(rel.get("valid_to")),
    evidence=_ev_from_json(rel.get("evidence")),
    extraction_methods=json.loads(rel.get("extraction_methods") or "[]"),
  )


def _parse_date(v: Any) -> date | None:
  if v is None:
    return None
  if isinstance(v, date):
    return v
  if hasattr(v, "to_native"):                      # neo4j.time.Date
    return v.to_native()
  if isinstance(v, str):
    return date.fromisoformat(v)
  return None
