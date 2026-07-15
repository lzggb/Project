"""KG protocol & shared types. Provider-agnostic — implementations live elsewhere."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

from growthstock.schemas import Evidence


@dataclass
class SupplyEdge:
  """A supply relationship with full provenance for point-in-time queries."""

  upstream_ts_code: str
  upstream_name: str
  downstream_industry: str
  segment: str                              # 如 "光芯片"

  strength: float                           # 0-1
  confidence: float                         # 0-1
  business_exposure_pct: float | None = None

  valid_from: date | None = None
  valid_to: date | None = None              # None = still valid
  evidence: list[Evidence] = field(default_factory=list)
  extraction_methods: list[str] = field(default_factory=list)

  # M2 business-quality metrics persisted on the edge so KG accumulates
  # growth signals over time (research-extracted + manual seed annotations).
  market_share_pct: float | None = None        # 0-1
  orders_growth_yoy: float | None = None       # -1..+inf
  domestic_replacement: float | None = None    # 0-1

  # M4 multi-hop customer relationships: ts_codes of major listed customers
  # this upstream company sells into. Lets the system find "通吃型"卖铲人
  # — a single supplier serving multiple hot themes simultaneously.
  customer_companies: list[str] = field(default_factory=list)

  def active_at(self, as_of: date) -> bool:
    if self.valid_from and as_of < self.valid_from:
      return False
    if self.valid_to and as_of > self.valid_to:
      return False
    return True


class KGStore(Protocol):
  """Minimal supply-chain KG interface."""

  def upsert_supply(self, edge: SupplyEdge) -> None: ...

  def upstreams_of(
    self, industry: str, *, as_of: date,
    min_confidence: float = 0.5, min_strength: float = 0.3,
  ) -> list[SupplyEdge]: ...

  def downstreams_of(self, ts_code: str, *, as_of: date) -> list[SupplyEdge]: ...

  def industries_served_by(
    self, ts_code: str, *, as_of: date,
    min_confidence: float = 0.5, min_strength: float = 0.3,
  ) -> list[str]: ...

  def suppliers_serving_customer(
    self, customer_ts_code: str, *, as_of: date,
  ) -> list[SupplyEdge]: ...

  def get_edge(
    self, upstream_ts_code: str, downstream_industry: str, segment: str
  ) -> SupplyEdge | None: ...

  def snapshot(self, path: str) -> None: ...
  def load(self, path: str) -> None: ...

  def __len__(self) -> int: ...


_singleton: KGStore | None = None


def _build_backend() -> "KGStore":
  """Pick backend from KG_BACKEND env: 'neo4j' | 'networkx' (default)."""
  import os

  from growthstock.kg.networkx_store import NetworkXKGStore
  from growthstock.utils.logger import logger

  backend = os.environ.get("KG_BACKEND", "networkx").lower()
  if backend == "neo4j":
    try:
      from growthstock.config import get_settings
      from growthstock.kg.neo4j_store import Neo4jKGStore

      s = get_settings()
      if not (s.neo4j_uri and s.neo4j_user and s.neo4j_password):
        logger.warning("KG_BACKEND=neo4j but neo4j_* envs missing — falling back to networkx")
      else:
        return Neo4jKGStore(s.neo4j_uri, s.neo4j_user, s.neo4j_password)
    except Exception as exc:
      logger.warning(f"Neo4j backend failed ({exc}); falling back to NetworkX")
  return NetworkXKGStore()


def get_kg_store() -> "KGStore":
  """Lazy singleton: seed YAMLs first, then overlay any persisted snapshot.

  This lets web-ingested edges accumulate across processes once an ingest
  snapshot exists.
  """
  global _singleton
  if _singleton is None:
    from pathlib import Path

    from growthstock.kg.seed import load_seed_into
    from growthstock.utils.logger import logger

    _singleton = _build_backend()
    load_seed_into(_singleton)
    snap = Path("data/cache/kg_snapshot.pkl")
    if snap.exists():
      try:
        before = len(_singleton)
        _singleton.load(str(snap))
        logger.info(f"KG snapshot overlay: {before} → {len(_singleton)} edges")
      except Exception as exc:                     # pragma: no cover
        logger.warning(f"KG snapshot overlay failed: {exc}")
  return _singleton


def reset_kg_store(*, delete_snapshot: bool = False) -> None:
  """Drop the in-memory singleton. By default does NOT touch the snapshot file.

  Passing `delete_snapshot=True` also removes data/cache/kg_snapshot.pkl —
  use this ONLY in clearly destructive flows. Tests must never delete the
  production snapshot.
  """
  global _singleton
  if _singleton is not None and hasattr(_singleton, "close"):
    try:
      _singleton.close()
    except Exception:
      pass
  _singleton = None
  if delete_snapshot:
    from pathlib import Path
    snap = Path("data/cache/kg_snapshot.pkl")
    if snap.exists():
      try:
        snap.unlink()
      except Exception:
        pass


def rebuild_from_seed() -> "KGStore":
  """Reload from seed YAMLs only, drop runtime+snapshot overlay.

  Used by Stage 2 wrapper when `reset_before_run=true`. We delete the snapshot
  so the rebuild really is seed-only; if you want to preserve it, set the
  config flag to false.
  """
  reset_kg_store(delete_snapshot=True)
  return get_kg_store()
