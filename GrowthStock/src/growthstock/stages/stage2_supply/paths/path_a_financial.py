"""Path A — financial / industry-classification grounding.

Two-tier strategy:

1. **Seed-backed evidence** (high confidence, ≥0.85)
   Companies already in KG via manual seed are emitted with `is_financial_verified=True`.

2. **SW classification backfill** (medium confidence, 0.55)
   For industries with a KG→SW mapping (`tools/sw_membership._KG_TO_SW`),
   we pull all currently-listed members of the matching SW L2/L3 buckets
   from the Tushare-sourced `sw_membership.parquet`. These act as a broad
   candidate net that cross_validation will upgrade when a research_report
   or seed path also corroborates the link.

The Tushare APIs that *would* give true supplier disclosures
(`fina_audit`, `top_customer`) require permissions we don't currently hold,
so the SW backfill is the highest-fidelity grounding available with the
free token tier.
"""

from __future__ import annotations

import asyncio
from datetime import date

from growthstock.kg.store import get_kg_store
from growthstock.schemas import (
  Evidence,
  UpstreamCandidate,
  UpstreamSegment,
)
from growthstock.tools.entity_resolver import get_entity_resolver
from growthstock.tools.sw_membership import (
  is_sw_cache_fresh,
  kg_to_sw_industries,
  kg_to_sw_l3_set,
  lookup_members,
  refresh_sw_membership,
)
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


# Hard cap to keep Path A from drowning Path B/C with mass-market noise.
_MAX_SW_CANDIDATES_PER_INDUSTRY = 25
_SW_BACKFILL_CONFIDENCE = 0.55
_SW_BACKFILL_STRENGTH = 0.40


async def extract_financial_path(
  industry: str, as_of: str | date,
) -> list[UpstreamCandidate]:
  """Path A — seed-backed candidates + SW-classification backfill."""
  as_of_d = to_date(as_of)
  resolver = get_entity_resolver()
  await resolver.ensure_loaded()

  candidates: list[UpstreamCandidate] = []
  seen_ts: set[str] = set()

  # Tier 1 — KG seed evidence (historical, high confidence)
  kg = get_kg_store()
  for edge in kg.upstreams_of(industry, as_of=as_of_d,
                              min_confidence=0.7, min_strength=0.0):
    if "seed" not in edge.extraction_methods:
      continue
    if edge.upstream_ts_code in seen_ts:
      continue
    seen_ts.add(edge.upstream_ts_code)
    candidates.append(UpstreamCandidate(
      ts_code=edge.upstream_ts_code,
      name=edge.upstream_name,
      upstream_segments=[UpstreamSegment(segment_name=edge.segment)],
      downstream_industry=industry,
      relation_strength=edge.strength,
      confidence=edge.confidence,
      evidence=[Evidence(
        source_type="financial_report",
        doc_id=f"seed::{industry}::{edge.segment}",
        quote=(f"{edge.upstream_name} 历史年报披露在 {industry} 行业 "
               f"({edge.segment}) 中存在供应关系。"),
        publish_date=as_of_d,
        extracted_by="rule",
      )],
      discovered_from=["financial_report"],
      is_financial_verified=True,
      main_business_match=1.0,                       # seed edges are audited
    ))

  # Tier 2 — SW classification backfill
  sw_targets = kg_to_sw_industries(industry)
  if sw_targets:
    if not is_sw_cache_fresh():
      try:
        await asyncio.to_thread(refresh_sw_membership)
      except Exception as exc:                          # pragma: no cover
        logger.warning(f"SW cache refresh failed (continuing with stale): {exc}")
    members = lookup_members(sw_targets)
    if not members.is_empty():
      # Main-business match: L3 names (most granular, e.g. "光学元件") are a
      # strong signal that the listed company actually does the segment work.
      # L2-only matches (e.g. "光学光电子") are broader — they let in adjacent
      # businesses that may not core-supply this theme.
      l3_target_set = kg_to_sw_l3_set(industry)
      added = 0
      for row in members.iter_rows(named=True):
        ts_code = row["ts_code"]
        if ts_code in seen_ts:
          continue
        seen_ts.add(ts_code)
        seg_name = row.get("l3_name") or row.get("l2_name") or "SW 同业"
        l3 = row.get("l3_name") or ""
        l2 = row.get("l2_name") or ""
        if l3 and l3 in l3_target_set:
          mb_match = 1.0                              # L3 exact match
        elif l3 and l3 in sw_targets:                 # L3 was in the mapping
          mb_match = 1.0
        elif l2 and l2 in sw_targets:                 # only L2 matched
          mb_match = 0.5
        else:
          mb_match = 0.3                              # weakest backfill tail
        candidates.append(UpstreamCandidate(
          ts_code=ts_code,
          name=row["name"],
          upstream_segments=[UpstreamSegment(segment_name=f"SW: {seg_name}")],
          downstream_industry=industry,
          relation_strength=_SW_BACKFILL_STRENGTH,
          confidence=_SW_BACKFILL_CONFIDENCE,
          evidence=[Evidence(
            source_type="sw_classification",
            doc_id=f"sw::{row.get('l2_name','')}::{row.get('l3_name','')}",
            quote=(f"{row['name']} 属于申万行业 "
                   f"{row.get('l2_name','?')} / {row.get('l3_name','?')},"
                   f"与 {industry} 主题在产业链上有结构性关联。"),
            publish_date=as_of_d,
            extracted_by="sw_membership",
          )],
          discovered_from=["sw_classification"],
          is_financial_verified=False,
          main_business_match=mb_match,
        ))
        added += 1
        if added >= _MAX_SW_CANDIDATES_PER_INDUSTRY:
          break

  logger.info(
    f"path_a (financial): {industry} → {len(candidates)} candidates "
    f"(seed-verified + SW backfill)"
  )
  return candidates


async def extract_financial_paths_parallel(
  industries: list[str], as_of: str | date,
) -> dict[str, list[UpstreamCandidate]]:
  results = await asyncio.gather(*[extract_financial_path(i, as_of) for i in industries])
  return dict(zip(industries, results, strict=False))
