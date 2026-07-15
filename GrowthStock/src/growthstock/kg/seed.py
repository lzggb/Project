"""Load seed supply-chain into KG store on first use."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml

from growthstock.config import CONFIG_DIR
from growthstock.kg.store import KGStore, SupplyEdge
from growthstock.schemas import Evidence
from growthstock.utils.logger import logger


SEED_FILES = [
  CONFIG_DIR / "seed_supply_chain.yaml",
  CONFIG_DIR / "seed_supply_chain_extra.yaml",
  CONFIG_DIR / "seed_supply_chain_v3.yaml",
  CONFIG_DIR / "seed_supply_chain_v4.yaml",
  CONFIG_DIR / "seed_supply_chain_v5.yaml",
  CONFIG_DIR / "seed_supply_chain_v6.yaml",
  CONFIG_DIR / "seed_supply_chain_v7.yaml",
  CONFIG_DIR / "seed_supply_chain_v8.yaml",
  CONFIG_DIR / "seed_supply_chain_v9.yaml",
  CONFIG_DIR / "seed_supply_chain_quality.yaml",
]


def _load_yaml_files() -> dict[str, list[dict]]:
  """Merge all seed YAML files. Later files extend earlier ones per industry."""
  merged: dict[str, list[dict]] = {}
  for f in SEED_FILES:
    if not f.exists():
      continue
    with f.open("r", encoding="utf-8") as fp:
      content = yaml.safe_load(fp) or {}
    for industry, segments in content.items():
      merged.setdefault(industry, []).extend(segments)
  return merged


def load_seed_into(store: KGStore, *, valid_from: date | None = None) -> int:
  """Populate KG from the YAML seeds. Returns edge count loaded.

  Companies are canonicalized against the cached EntityResolver master if
  present: name overrides come from master; ts_codes missing from master
  are skipped to avoid feeding the KG dangling references.
  """
  data = _load_yaml_files()
  if not data:
    logger.warning("no seed files found")
    return 0

  # Sync master lookup (populated by EntityResolver on its first async load).
  from growthstock.tools.entity_resolver import load_master_sync
  master = load_master_sync()
  master_known = bool(master)

  valid_from = valid_from or date(2024, 1, 1)
  seed_evidence_id = "seed/manual_v1"
  count = 0
  dropped: list[str] = []
  renamed: list[tuple[str, str, str]] = []

  for industry, segments in data.items():
    for seg in segments:
      segment_name = seg["segment"]
      for co in seg.get("companies", []):
        ts_code = co["ts_code"]
        yaml_name = co["name"]
        canonical_name = yaml_name

        if master_known:
          master_name = master.get(ts_code)
          if master_name is None:
            dropped.append(f"{ts_code} {yaml_name} ({industry})")
            continue
          if master_name != yaml_name:
            renamed.append((ts_code, yaml_name, master_name))
            canonical_name = master_name

        # Optional M2 manual annotations (market_share / orders / 国产替代)
        ms = co.get("market_share_pct")
        og = co.get("orders_growth_yoy")
        dr = co.get("domestic_replacement")
        edge = SupplyEdge(
          upstream_ts_code=ts_code,
          upstream_name=canonical_name,
          downstream_industry=industry,
          segment=segment_name,
          strength=float(co.get("strength", 0.5)),
          confidence=0.85,                        # seed = high confidence (manual)
          business_exposure_pct=None,
          valid_from=valid_from,
          valid_to=None,
          evidence=[Evidence(
            source_type="seed",
            doc_id=seed_evidence_id,
            quote=f"{canonical_name} 在 {industry}({segment_name}) 环节具备布局。",
            publish_date=valid_from,
            extracted_by="rule",
          )],
          extraction_methods=["seed"],
          market_share_pct=float(ms) if ms is not None else None,
          orders_growth_yoy=float(og) if og is not None else None,
          domestic_replacement=float(dr) if dr is not None else None,
        )
        store.upsert_supply(edge)
        count += 1

  if master_known:
    if renamed:
      logger.info(f"KG seed canonicalized {len(renamed)} renamed companies")
    if dropped:
      logger.warning(
        f"KG seed dropped {len(dropped)} edges (ts_code not in master): "
        f"{dropped[:5]}{'...' if len(dropped) > 5 else ''}"
      )
  else:
    logger.info("KG seed loaded without master canonicalization (first run)")
  logger.info(f"KG seed loaded: {count} edges across {len(data)} industries")
  return count
