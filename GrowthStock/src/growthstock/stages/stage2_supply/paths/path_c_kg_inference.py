"""Path C — KG-only inference (cheap, always-on baseline).

Returns whatever the in-memory KG already knows about this industry. The
seed loader + previous run results populate it.
"""

from __future__ import annotations

from datetime import date

from growthstock.config import get_stage_config
from growthstock.kg.store import get_kg_store
from growthstock.schemas import Evidence, UpstreamCandidate, UpstreamSegment
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


async def extract_kg_path(industry: str, as_of: str | date) -> list[UpstreamCandidate]:
  cfg = get_stage_config("stage2")["kg_inference"]
  min_conf = float(cfg.get("min_existing_confidence", 0.5))
  as_of_d = to_date(as_of)

  store = get_kg_store()
  edges = store.upstreams_of(industry, as_of=as_of_d, min_confidence=min_conf)

  out: list[UpstreamCandidate] = []
  for e in edges:
    out.append(UpstreamCandidate(
      ts_code=e.upstream_ts_code,
      name=e.upstream_name,
      upstream_segments=[UpstreamSegment(segment_name=e.segment)],
      downstream_industry=industry,
      relation_strength=e.strength,
      confidence=max(0.3, e.confidence - 0.10),         # de-rate (KG-only = weak alone)
      evidence=[
        Evidence(
          source_type="kg",
          doc_id=f"kg::{e.upstream_ts_code}::{industry}::{e.segment}",
          quote=(f"{e.upstream_name} 在 {industry}({e.segment}) 已有历史供应记录,"
                 f"强度 {e.strength:.2f}, 历史置信度 {e.confidence:.2f}。"),
          publish_date=e.valid_from or as_of_d,
          extracted_by="rule",
        ),
      ],
      discovered_from=["kg"],
      # M2: surface KG-accumulated business-quality so future runs benefit
      # from past extractions without re-querying research reports
      market_share_pct=e.market_share_pct,
      orders_growth_yoy=e.orders_growth_yoy,
      domestic_replacement=e.domestic_replacement,
      # M4: surface accumulated customer ts_codes
      customer_ts_codes=list(e.customer_companies or []),
    ))
  logger.info(f"path_c (kg): {industry} → {len(out)} edges from KG")
  return out
