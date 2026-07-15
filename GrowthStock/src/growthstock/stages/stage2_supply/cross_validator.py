"""Cross-validation of candidates from Path A / B / C.

Groups by (ts_code, downstream_industry), merges evidence, boosts strength &
confidence when multiple distinct paths converge on the same company.
"""

from __future__ import annotations

from collections import defaultdict

from growthstock.config import get_stage_config
from growthstock.schemas import UpstreamCandidate, UpstreamSegment


def _merge_segments(*lists: list[UpstreamSegment]) -> list[UpstreamSegment]:
  by_name: dict[str, UpstreamSegment] = {}
  for lst in lists:
    for s in lst:
      if s.segment_name not in by_name:
        by_name[s.segment_name] = s
      else:
        existing = by_name[s.segment_name]
        existing.description = existing.description or s.description
        existing.key_technologies = list({*existing.key_technologies, *s.key_technologies})
        existing.key_materials = list({*existing.key_materials, *s.key_materials})
  return list(by_name.values())


def cross_validate(
  per_path: dict[str, list[UpstreamCandidate]],
) -> list[UpstreamCandidate]:
  """Merge candidates across paths (financial / research_llm / kg)."""
  cfg = get_stage_config("stage2")["cross_validation"]
  source_bonus = dict(cfg.get("source_bonus", {}))
  step_bonus = float(cfg.get("multi_source_step_bonus", 0.15))

  grouped: dict[tuple[str, str], list[UpstreamCandidate]] = defaultdict(list)
  for path_name, cands in per_path.items():
    for c in cands:
      grouped[(c.ts_code, c.downstream_industry)].append(c)

  out: list[UpstreamCandidate] = []
  for (ts_code, industry), items in grouped.items():
    name = next((i.name for i in items if i.name), ts_code)
    sources = {src for c in items for src in c.discovered_from}

    # Strength: max + path-specific bonus + multi-source step
    base_strength = max(c.relation_strength for c in items)
    bonus = sum(source_bonus.get(s, 0.0) for s in sources)
    bonus += step_bonus * max(0, len(sources) - 1)
    strength = min(1.0, base_strength + bonus)

    # Main-business match: take the max across contributing paths (most
    # generous interpretation — a single confident path is enough to vouch).
    # Apply as a multiplicative damping when present: SW-L2-only backfill
    # (mb=0.5) loses half its strength, "试产" (mb=0.25) loses 75%, while
    # explicit "主营" / L3 hits (mb=1.0) are untouched.
    mb_values = [c.main_business_match for c in items
                 if c.main_business_match is not None]
    main_business = max(mb_values) if mb_values else None
    if main_business is not None:
      strength = min(1.0, strength * main_business)

    # Confidence: source diversity + financial verification weight
    n_sources = len(sources)
    base_conf = max(c.confidence for c in items)
    conf_bonus = 0.10 * (n_sources - 1) + (0.10 if "financial_report" in sources else 0.0)
    confidence = min(0.99, base_conf + conf_bonus)

    is_financial = "financial_report" in sources
    is_double = n_sources >= 2

    # Evidence: dedup by doc_id
    by_doc: dict[str, object] = {}
    for c in items:
      for e in c.evidence:
        by_doc.setdefault(e.doc_id, e)
    evidence = list(by_doc.values())

    segments = _merge_segments(*[c.upstream_segments for c in items])

    # business_exposure_pct: take max non-null
    exposures = [c.business_exposure_pct for c in items if c.business_exposure_pct is not None]
    biz_exp = max(exposures) if exposures else None

    # Growth-quality dimensions: take any non-null value from contributing
    # candidates (Path A populates most via Tushare; Path B may add market_share
    # / domestic_replacement extracted from research reports)
    def _first_non_null(attr: str) -> float | None:
      for c in items:
        v = getattr(c, attr, None)
        if v is not None:
          return v
      return None

    # M4 — merge all customer ts_codes seen across contributing paths
    merged_customers: set[str] = set()
    for c in items:
      for code in (getattr(c, "customer_ts_codes", None) or []):
        merged_customers.add(code)

    out.append(UpstreamCandidate(
      ts_code=ts_code, name=name,
      upstream_segments=segments,
      downstream_industry=industry,
      relation_strength=strength,
      business_exposure_pct=biz_exp,
      customer_concentration=_first_non_null("customer_concentration"),
      confidence=confidence,
      evidence=evidence,            # type: ignore[arg-type]
      discovered_from=sorted(sources),
      is_double_confirmed=is_double,
      is_financial_verified=is_financial,
      main_business_match=main_business,
      market_share_pct=_first_non_null("market_share_pct"),
      orders_growth_yoy=_first_non_null("orders_growth_yoy"),
      capex_growth_yoy=_first_non_null("capex_growth_yoy"),
      rd_intensity=_first_non_null("rd_intensity"),
      domestic_replacement=_first_non_null("domestic_replacement"),
      customer_ts_codes=sorted(merged_customers),
    ))

  out.sort(key=lambda c: -(c.relation_strength * c.confidence))
  # Attach rationale per candidate
  from growthstock.explain import upstream_candidate_rationale
  for c in out:
    text, drivers = upstream_candidate_rationale(c)
    c.rationale = text
    c.rationale_evidence_keys = drivers
  return out
