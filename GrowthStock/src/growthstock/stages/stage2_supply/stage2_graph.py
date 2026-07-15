"""Stage 2 LangGraph subgraph.

Topology:
  dispatcher (Send fan-out per industry)
      ↓
  extract_per_industry  (3 paths parallel → resolve → validate → kg_write)
      ↓
  aggregate (collect from all industries)

Retry policy: each path is wrapped in a 3-attempt retry; on exhaustion the
path is degraded (empty list) and the pipeline continues — single-path failure
never aborts the whole stage.
"""

from __future__ import annotations

import asyncio
from datetime import date
from operator import add
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from tenacity import (
  AsyncRetrying,
  retry_if_exception_type,
  stop_after_attempt,
  wait_exponential,
)

from growthstock.config import get_stage_config
from growthstock.schemas import IndustryMeta, UpstreamCandidate
from growthstock.stages.stage2_supply.cross_validator import cross_validate
from growthstock.stages.stage2_supply.hallucination_validator import (
  apply_hallucination_validation,
)
from growthstock.stages.stage2_supply.kg_writer import write_candidates_to_kg
from growthstock.stages.stage2_supply.strength_quantifier import (
  apply_quantitative_strength,
)
from growthstock.stages.stage2_supply.paths.path_a_financial import (
  extract_financial_path,
)
from growthstock.stages.stage2_supply.paths.path_b_research import (
  extract_research_llm_path,
)
from growthstock.stages.stage2_supply.paths.path_c_kg_inference import (
  extract_kg_path,
)
from growthstock.utils.logger import logger


def _merge_dict(a: dict, b: dict) -> dict:
  return {**(a or {}), **(b or {})}


# ── Per-industry state (used inside Send fan-out) ─────────────
class _IndustryState(TypedDict, total=False):
  industry: str
  as_of_date: str
  tender_signals: list                              # M3.2 — propagated from parent
  industry_upstream: Annotated[dict[str, list[UpstreamCandidate]], _merge_dict]


# ── Stage 2 parent state ─────────────────────────────────────
class _Stage2State(TypedDict, total=False):
  as_of_date: str
  fused_industries: list[IndustryMeta]
  tender_signals: list                              # M3.2 — from Stage 0
  industry_upstream: Annotated[dict[str, list[UpstreamCandidate]], _merge_dict]
  upstream_candidates: list[UpstreamCandidate]
  kg_writes: int
  messages: Annotated[list[str], add]


async def _retrying(coro_fn, *args, label: str = ""):
  """Wrap a path coroutine with 3-attempt exponential retry; degrade on failure."""
  retry_cfg = get_stage_config("stage2")["extraction"]["retry"]
  try:
    async for attempt in AsyncRetrying(
      stop=stop_after_attempt(int(retry_cfg.get("max_attempts", 3))),
      wait=wait_exponential(multiplier=float(retry_cfg.get("initial_wait", 2.0)), max=30.0),
      retry=retry_if_exception_type(Exception),
      reraise=True,
    ):
      with attempt:
        return await coro_fn(*args)
  except Exception as exc:
    if retry_cfg.get("fallback_on_exhaust", True):
      logger.warning(f"path '{label}' failed after retries: {exc}; degrading to []")
      return []
    raise


async def extract_per_industry_node(state: _IndustryState) -> dict:
  industry = state["industry"]
  as_of = state["as_of_date"]
  cfg = get_stage_config("stage2")["extraction"]
  enabled = set(cfg.get("paths_enabled", ["financial", "research_llm", "kg_inference"]))

  jobs: list = []
  if "financial" in enabled:
    jobs.append(("financial", _retrying(extract_financial_path, industry, as_of,
                                        label=f"financial::{industry}")))
  if "research_llm" in enabled:
    jobs.append(("research_llm", _retrying(extract_research_llm_path, industry, as_of,
                                           label=f"research_llm::{industry}")))
  if "kg_inference" in enabled:
    jobs.append(("kg_inference", _retrying(extract_kg_path, industry, as_of,
                                           label=f"kg_inference::{industry}")))

  results = await asyncio.gather(*[j[1] for j in jobs])
  per_path = {name: res for (name, _), res in zip(jobs, results, strict=False)}

  validated = cross_validate(per_path)
  if not validated:
    logger.warning(f"stage2: no candidates for industry={industry}")

  # ── M1: enrich with business-quality metrics + compute growth_score ─
  tender_signals = state.get("tender_signals") if isinstance(state, dict) else None
  await _enrich_with_business_quality(validated, as_of, tender_signals=tender_signals)

  # ── B4: hallucination validation — guard against LLM-invented relations.
  # Runs BEFORE kg_writer so PRIOR KG state is used for cross-checking
  # (avoids circular validation against edges we're about to write).
  validated = apply_hallucination_validation(
    validated, industry=industry, as_of=as_of, tender_signals=tender_signals,
  )

  # Persist into KG
  write_candidates_to_kg(validated, as_of=as_of)

  # Apply filters
  out_cfg = get_stage_config("stage2")["output"]
  min_conf = float(out_cfg.get("min_confidence", 0.5))
  min_str = float(out_cfg.get("min_strength", 0.3))
  min_growth = float(out_cfg.get("min_growth_score", 0.0))
  min_mb = float(out_cfg.get("min_main_business_match", 0.0))
  top_n = int(out_cfg.get("top_n_per_industry", 12))

  def _mb_ok(c: UpstreamCandidate) -> bool:
    # None = unmeasured (kg_inference-only); don't gate on it.
    return c.main_business_match is None or c.main_business_match >= min_mb

  kept = [
    c for c in validated
    if c.confidence >= min_conf
    and c.relation_strength >= min_str
    and c.growth_score >= min_growth
    and _mb_ok(c)
  ][:top_n]

  return {
    "industry_upstream": {industry: kept},
  }


async def _enrich_with_business_quality(
  candidates: list[UpstreamCandidate], as_of: str | date,
  tender_signals: list | None = None,
) -> None:
  """In-place: pull Tushare business-quality + write growth_score on each.

  Safe to call with empty candidates. Failures degrade silently — Stage 3
  still has elasticity / moat / growth factors that overlap with this signal.

  M3.2: also reuses Stage 0 tender_radar signals — when a large public
  procurement event mentions a candidate's downstream industry, we treat it
  as a real orders-growth lift (boost ≥ +0.30 YoY).
  """
  if not candidates:
    return
  try:
    from growthstock.tools.business_quality import (
      compute_growth_score_table, fetch_business_quality,
    )
    from growthstock.utils.time_utils import to_date
    as_of_d = to_date(as_of) if isinstance(as_of, str) else as_of
    ts_codes = list({c.ts_code for c in candidates})
    bq = await asyncio.to_thread(fetch_business_quality, ts_codes, as_of_d)
    if bq.is_empty():
      return
    scored = compute_growth_score_table(bq)
    by_code = {row["ts_code"]: row for row in scored.iter_rows(named=True)}

    # M3.2 — derive industry → orders_lift_yoy from tender signals
    tender_lift_by_industry: dict[str, float] = {}
    for sig in (tender_signals or []):
      industry_hint = (
        getattr(sig, "raw_metrics", {}).get("theme")
        or getattr(sig, "raw_metrics", {}).get("industry")
        or ""
      )
      amount = float(getattr(sig, "raw_metrics", {}).get("amount_cny") or 0.0)
      if not industry_hint:
        continue
      lift = 0.30 + min(0.40, amount / 5e10)            # +30% base, +1% per ¥500M
      tender_lift_by_industry[industry_hint] = max(
        tender_lift_by_industry.get(industry_hint, 0.0), lift,
      )

    for c in candidates:
      r = by_code.get(c.ts_code)
      if r is None:
        continue
      if r.get("capex_growth_yoy") is not None:
        c.capex_growth_yoy = float(r["capex_growth_yoy"])
      if r.get("rd_intensity") is not None:
        c.rd_intensity = float(r["rd_intensity"])
      if r.get("revenue_growth_yoy") is not None:
        if c.orders_growth_yoy is None:
          c.orders_growth_yoy = float(r["revenue_growth_yoy"])
      # M3.2 — overlay tender lift if the candidate's industry was mentioned
      tender_lift = tender_lift_by_industry.get(c.downstream_industry)
      if tender_lift is not None:
        prior = c.orders_growth_yoy or 0.0
        c.orders_growth_yoy = max(prior, tender_lift * 100.0)   # to percentage
      if r.get("growth_score") is not None:
        c.growth_score = float(r["growth_score"])
  except Exception as exc:
    logger.warning(f"business_quality enrich failed: {exc}")


async def preflight_node(state: _Stage2State) -> dict:
  """Idempotency + auto-discovery, formerly handled by ``stage2_wrapper``.

  Two responsibilities:
    1. Reset the KG to seed-only when ``kg_persistence.reset_before_run`` is on,
       so prior-run pollution can't bleed into this run.
    2. Trigger bounded web ingestion for industries with zero KG coverage so
       Stage 2 paths always have *something* to work with.
  """
  cfg_kg = get_stage_config("stage2").get("kg_persistence", {})
  if cfg_kg.get("reset_before_run", True):
    from growthstock.kg import rebuild_from_seed
    rebuild_from_seed()
    logger.info("[stage2] KG reset to seed-only for idempotent run")

  pre_msgs = await _auto_ingest_unknown_industries(
    state.get("fused_industries", []) or [],
    state.get("as_of_date", ""),
  )
  return {"messages": pre_msgs}


async def _auto_ingest_unknown_industries(
  meta: list[IndustryMeta], as_of: str,
) -> list[str]:
  """Bounded one-shot web ingest for industries with zero KG edges.

  Stays best-effort — failures degrade quietly. Freshly extracted edges land
  in the same in-process KG singleton consumed by ``extract_per_industry``.
  """
  cfg = get_stage_config("stage2").get("auto_discovery", {})
  if not cfg.get("enabled", True):
    return []
  per_run_cap = int(cfg.get("max_industries_per_run", 3))
  max_articles = int(cfg.get("max_articles_per_industry", 2))

  from growthstock.kg.store import get_kg_store
  kg = get_kg_store()
  edges_by_industry: dict[str, int] = {}
  for e in kg._edges.values():                          # noqa: SLF001
    edges_by_industry[e.downstream_industry] = edges_by_industry.get(
      e.downstream_industry, 0,
    ) + 1
  unknown = [m.industry for m in meta if edges_by_industry.get(m.industry, 0) == 0]
  if not unknown:
    return []
  targets = unknown[:per_run_cap]
  logger.info(f"[stage2] auto-discovery: {len(unknown)} unknown industries → "
              f"ingesting {len(targets)}: {targets}")

  from growthstock.ingest.runner import ingest_many
  try:
    stats_list = await ingest_many(
      targets, per_query=6, max_articles=max_articles,
      concurrency=2, allow_any_domain=True, as_of=as_of,
    )
  except Exception as exc:
    logger.warning(f"auto-discovery ingest failed: {exc}")
    return [f"auto-discovery aborted: {exc}"]
  edges_added = sum(s.edges_written for s in stats_list)
  return [
    f"auto-discovery: {len(targets)} industries refreshed, "
    f"{edges_added} new edges written"
  ]


def dispatch_industries(state: _Stage2State):
  industries = state.get("fused_industries", []) or []
  tenders = state.get("tender_signals") or []
  return [Send("extract_per_industry", {
    "industry": m.industry,
    "as_of_date": state["as_of_date"],
    "tender_signals": tenders,
  }) for m in industries if m.priority in ("high", "exploratory", "normal")]


async def aggregate_node(state: _Stage2State) -> dict:
  per_ind = state.get("industry_upstream", {}) or {}
  flat: list[UpstreamCandidate] = []
  for cands in per_ind.values():
    flat.extend(cands)

  # M4 — multi-theme bonus: reward 通吃型卖铲人 serving multiple hot themes.
  # Also populates `served_industries` on each candidate, which the
  # quantitative-strength step below relies on.
  _apply_multi_theme_bonus(flat, state.get("as_of_date", ""))

  # B1 — quantitative relation_strength refinement (regime-aware blending).
  # Reads `regime_score` from market_regime (cached from Stage 1's detection
  # earlier in the run); bull regimes use a lower blend (preserve breadth),
  # bear / range-bound regimes use a higher blend (concentrate on focused
  # upstreams).
  regime_score: float | None = None
  try:
    from growthstock.tools.market_regime import detect_market_regime
    regime = await detect_market_regime(state.get("as_of_date", ""))
    regime_score = float(regime.regime_score)
  except Exception as exc:
    logger.debug(f"stage2 regime fetch failed ({exc}); using neutral blend")
  apply_quantitative_strength(flat, regime_score=regime_score)

  flat.sort(key=lambda c: -(c.relation_strength * c.confidence))
  multi_theme_n = sum(1 for c in flat if c.multi_theme_bonus > 0)
  return {
    "upstream_candidates": flat,
    "messages": [
      f"stage2: {len(flat)} upstream candidates across "
      f"{len(per_ind)} industries (multi_theme boost on {multi_theme_n})"
    ],
  }


def _apply_multi_theme_bonus(candidates: list[UpstreamCandidate], as_of: str) -> None:
  """Detect 通吃型卖铲人 — single ts_code appearing as upstream in 2+ hot themes.

  Two evidence sources:
    1. This run's candidate list (same ts_code in multiple industries)
    2. KG reverse index (industries_served_by) — past runs' accumulated edges
  Bonus tops out at +15 to growth_score so it can't dominate, but it does
  meaningfully boost names like 北方华创 (半导体 + 半导体设备 + IC 设计).
  """
  from growthstock.utils.time_utils import to_date
  try:
    from growthstock.kg.store import get_kg_store
    kg = get_kg_store()
  except Exception:
    kg = None
  try:
    as_of_d = to_date(as_of) if as_of else None
  except Exception:
    as_of_d = None

  # Build this run's reverse index
  this_run_industries: dict[str, set[str]] = {}
  for c in candidates:
    this_run_industries.setdefault(c.ts_code, set()).add(c.downstream_industry)

  for c in candidates:
    served: set[str] = set(this_run_industries.get(c.ts_code, set()))
    if kg is not None and as_of_d is not None:
      try:
        for ind in kg.industries_served_by(
          c.ts_code, as_of=as_of_d, min_confidence=0.5, min_strength=0.3,
        ):
          served.add(ind)
      except Exception:
        pass
    c.served_industries = sorted(served)
    # Bonus scaling: 2 themes = +5, 3 = +9, 4 = +12, 5+ = +15 (capped)
    n = len(served)
    if n >= 2:
      bonus = min(15.0, 4.0 * (n - 1) + 1.0)
      c.multi_theme_bonus = bonus
      c.growth_score = min(100.0, c.growth_score + bonus)


async def kg_snapshot_node(state: _Stage2State) -> dict:
  cfg = get_stage_config("stage2")["kg_persistence"]
  if cfg.get("snapshot_after_run", True):
    from growthstock.kg.store import get_kg_store

    snap_path = cfg.get("snapshot_path", "data/cache/kg_snapshot.pkl")
    try:
      if cfg.get("backup_before_snapshot", True):
        _rotate_kg_backup(snap_path, keep_last=int(cfg.get("backup_keep_last", 5)))
      get_kg_store().snapshot(snap_path)
      logger.info(f"kg snapshot persisted: {snap_path} ({len(get_kg_store())} edges)")
    except Exception as exc:
      logger.warning(f"kg snapshot failed: {exc}")
  return {"kg_writes": len(state.get("upstream_candidates", []) or [])}


def _rotate_kg_backup(snap_path: str, *, keep_last: int = 5) -> None:
  """Copy existing snapshot to a timestamped backup, then prune oldest backups.

  Safety net: a bad LLM extraction cannot permanently poison the KG — operators
  can restore by `cp` the latest pre-corruption backup back to snap_path.
  """
  from datetime import datetime
  from pathlib import Path
  import shutil

  src = Path(snap_path)
  if not src.exists():
    return
  ts = datetime.now().strftime("%Y%m%d_%H%M%S")
  backup = src.with_name(f"{src.stem}.{ts}{src.suffix}")
  shutil.copy2(src, backup)

  # Prune old backups (keep only the newest `keep_last`)
  prefix = f"{src.stem}."
  backups = sorted(
    (p for p in src.parent.glob(f"{src.stem}.*{src.suffix}") if p.name.startswith(prefix)),
    key=lambda p: p.stat().st_mtime, reverse=True,
  )
  for p in backups[keep_last:]:
    try:
      p.unlink()
    except OSError:
      pass


def build_stage2_subgraph():
  g = StateGraph(_Stage2State)
  g.add_node("preflight", preflight_node)
  g.add_node("dispatcher", lambda s: s)
  g.add_node("extract_per_industry", extract_per_industry_node)
  g.add_node("aggregate", aggregate_node)
  g.add_node("kg_snapshot", kg_snapshot_node)

  g.add_edge(START, "preflight")
  g.add_edge("preflight", "dispatcher")
  g.add_conditional_edges("dispatcher", dispatch_industries, ["extract_per_industry"])
  g.add_edge("extract_per_industry", "aggregate")
  g.add_edge("aggregate", "kg_snapshot")
  g.add_edge("kg_snapshot", END)
  logger.info("Stage2 subgraph compiled")
  return g.compile()
