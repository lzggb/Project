"""KG writer — persist validated candidates back into the knowledge graph."""

from __future__ import annotations

from datetime import date

from growthstock.kg.store import SupplyEdge, get_kg_store
from growthstock.schemas import UpstreamCandidate
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


def write_candidates_to_kg(
  candidates: list[UpstreamCandidate], *, as_of: str | date,
) -> int:
  """Upsert candidates into the KG. Returns number of edges written."""
  as_of_d = to_date(as_of)
  store = get_kg_store()
  written = 0

  for c in candidates:
    if not c.upstream_segments:
      segment_names = ["未分类环节"]
    else:
      segment_names = [s.segment_name for s in c.upstream_segments]

    for seg in segment_names:
      edge = SupplyEdge(
        upstream_ts_code=c.ts_code,
        upstream_name=c.name,
        downstream_industry=c.downstream_industry,
        segment=seg,
        strength=c.relation_strength,
        confidence=c.confidence,
        business_exposure_pct=c.business_exposure_pct,
        valid_from=as_of_d,
        valid_to=None,
        evidence=list(c.evidence),
        extraction_methods=list(c.discovered_from),
        market_share_pct=c.market_share_pct,
        orders_growth_yoy=c.orders_growth_yoy,
        domestic_replacement=c.domestic_replacement,
        customer_companies=list(c.customer_ts_codes or []),
      )
      store.upsert_supply(edge)
      written += 1

  logger.info(f"KG writer: {written} edges upserted ({len(candidates)} candidates)")
  return written
