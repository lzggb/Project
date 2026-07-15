"""Main pipeline orchestrator: Stage 0 → Stage 1 → Fusion → Stage 2 → 3 → 4.

The wrappers in this module are PURE STATE ADAPTERS:
  - Read what their stage subgraph needs from the master state.
  - Skip (return empty payload) when the stage is disabled by flag.
  - Re-prefix message strings and re-publish stage outputs.

Business logic, side effects (KG resets, auto-discovery, snapshots, etc.) live
inside the stage subgraphs themselves. Keep this file boring.
"""

from __future__ import annotations

from pathlib import Path

from langgraph.graph import END, START, StateGraph

from growthstock.config import ensure_data_dirs, get_settings
from growthstock.fusion import fuse_industries
from growthstock.stages.stage0_radar import build_stage0_subgraph
from growthstock.stages.stage1_hotspot import build_stage1_subgraph
from growthstock.stages.stage2_supply import build_stage2_subgraph
from growthstock.stages.stage3_scoring import build_stage3_subgraph
from growthstock.stages.stage4_risk import build_stage4_subgraph
from growthstock.state import GrowthStockState
from growthstock.utils.logger import logger


def _prefix(tag: str, msgs: list[str]) -> list[str]:
  return [f"[{tag}] {m}" for m in msgs]


async def stage0_wrapper(state: GrowthStockState) -> dict:
  if state.get("enable_stage0", True) is False:
    return {
      "raw_signals": [], "interpreted_signals": [], "emerging_industries": [],
      "messages": ["[stage0] skipped via flag"],
    }
  subgraph = build_stage0_subgraph()
  result = await subgraph.ainvoke({
    "as_of_date": state["as_of_date"],
    "messages": [],
  })
  return {
    "raw_signals": result.get("raw_signals", []),
    "interpreted_signals": result.get("interpreted_signals", []),
    "emerging_industries": result.get("emerging_industries", []),
    "messages": _prefix("stage0", result.get("messages", [])),
  }


async def stage1_wrapper(state: GrowthStockState) -> dict:
  subgraph = build_stage1_subgraph(enable_council=state.get("enable_council", True))
  result = await subgraph.ainvoke({
    "as_of_date": state["as_of_date"],
    "top_n_industry": state.get("top_n_industry", 5),
    "user_constraints": state.get("user_constraints", {}),
    "factor_panels": {},
    "council_results": {},
    "messages": [],
  })
  return {
    "hot_stocks": result.get("hot_stocks", []),
    "hot_industries": result.get("hot_industries", []),
    "messages": _prefix("stage1", result.get("messages", [])),
    "costs": result.get("costs", []),
  }


async def fusion_node(state: GrowthStockState) -> dict:
  meta = fuse_industries(
    hot=state.get("hot_industries", []),
    emerging=state.get("emerging_industries", []),
  )

  from growthstock.schemas import IndustryMeta
  from growthstock.schemas.industry import IndustryType

  existing = {m.industry for m in meta}
  for ind in state.get("force_include_industries", []) or []:
    if ind in existing:
      continue
    meta.append(IndustryMeta(
      industry=ind,
      type=IndustryType.VALIDATED,
      composite_score=60.0,
      max_weight=0.10,
      priority="exploratory",
      thesis="force-included via CLI",
    ))

  meta_sorted = sorted(meta, key=lambda m: -m.composite_score)
  return {
    "industries_with_meta": meta_sorted,
    "hot_industries": [m.industry for m in meta_sorted],
    "messages": [f"[fusion] {len(meta)} industries unified for Stage 2"],
  }


async def stage2_wrapper(state: GrowthStockState) -> dict:
  if state.get("enable_stage2", True) is False:
    return {
      "upstream_candidates": [], "industry_upstream": {},
      "messages": ["[stage2] skipped via flag"],
    }
  meta = state.get("industries_with_meta", []) or []
  if not meta:
    return {
      "upstream_candidates": [], "industry_upstream": {},
      "messages": ["[stage2] no industries to map — skipped"],
    }
  # Stage 0 tender (中标) signals feed Stage 2's orders_growth_yoy lift.
  raw_signals = state.get("raw_signals") or []
  tender_signals = [
    s for s in raw_signals
    if getattr(s, "source", None) and getattr(s.source, "value", s.source) == "tender"
  ]
  subgraph = build_stage2_subgraph()
  result = await subgraph.ainvoke({
    "as_of_date": state["as_of_date"],
    "fused_industries": meta,
    "tender_signals": tender_signals,
    "industry_upstream": {},
    "messages": [],
  })
  return {
    "upstream_candidates": result.get("upstream_candidates", []),
    "industry_upstream": result.get("industry_upstream", {}),
    "kg_writes": result.get("kg_writes", 0),
    "messages": _prefix("stage2", result.get("messages", [])),
  }


async def stage3_wrapper(state: GrowthStockState) -> dict:
  if state.get("enable_stage3", True) is False:
    return {"scored_upstreams": [], "messages": ["[stage3] skipped via flag"]}
  candidates = state.get("upstream_candidates") or []
  if not candidates:
    return {
      "scored_upstreams": [],
      "messages": ["[stage3] no upstream candidates to score"],
    }
  subgraph = build_stage3_subgraph()
  result = await subgraph.ainvoke({
    "as_of_date": state["as_of_date"],
    "upstream_candidates": candidates,
    "raw_signals": state.get("raw_signals", []),
    "messages": [],
  })
  return {
    "scored_upstreams": result.get("scored_upstreams", []),
    "regime_score": float(result.get("regime_score", 0.5) or 0.5),
    "messages": _prefix("stage3", result.get("messages", [])),
  }


async def stage4_wrapper(state: GrowthStockState) -> dict:
  if state.get("enable_stage4", True) is False:
    return {
      "final_picks": [], "portfolios": {},
      "messages": ["[stage4] skipped via flag"],
    }
  ups = state.get("scored_upstreams") or []
  if not ups:
    return {
      "final_picks": [], "portfolios": {},
      "messages": ["[stage4] no scored upstreams to filter"],
    }
  meta = state.get("industries_with_meta", [])
  subgraph = build_stage4_subgraph()
  result = await subgraph.ainvoke({
    "as_of_date": state["as_of_date"],
    "scored_upstreams": ups,
    # S4.P0.3 — propagate macro/theme signals so Stage 4 can build industry tilt
    "emerging_industries": state.get("emerging_industries", []),
    "industries_with_meta": meta,
    "fused_industries": meta,                      # alias for Stage 4 heat fusion
    "regime_score": float(state.get("regime_score", 0.5) or 0.5),
    "messages": [],
  })
  return {
    "final_picks": result.get("final_picks", []),
    "portfolios": result.get("portfolios", {}),
    "messages": _prefix("stage4", result.get("messages", [])),
  }


def build_main_graph(use_checkpointer: bool = True):
  """Compile the main pipeline. Optional SQLite checkpointer for durable runs."""
  ensure_data_dirs()

  g = StateGraph(GrowthStockState)
  g.add_node("stage0_radar", stage0_wrapper)
  g.add_node("stage1_hotspot", stage1_wrapper)
  g.add_node("fusion", fusion_node)
  g.add_node("stage2_supply", stage2_wrapper)
  g.add_node("stage3_scoring", stage3_wrapper)
  g.add_node("stage4_risk", stage4_wrapper)

  g.add_edge(START, "stage0_radar")
  g.add_edge(START, "stage1_hotspot")              # parallel
  g.add_edge("stage0_radar", "fusion")
  g.add_edge("stage1_hotspot", "fusion")
  g.add_edge("fusion", "stage2_supply")
  g.add_edge("stage2_supply", "stage3_scoring")
  g.add_edge("stage3_scoring", "stage4_risk")
  g.add_edge("stage4_risk", END)

  if use_checkpointer:
    try:
      import aiosqlite
      from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

      db_path = Path(get_settings().sqlite_path)
      db_path.parent.mkdir(parents=True, exist_ok=True)
      # NOTE: caller must keep checkpointer alive; for CLI we use a context manager.
      conn = aiosqlite.connect(str(db_path))
      checkpointer = AsyncSqliteSaver(conn)
      logger.info(f"checkpointer enabled @ {db_path}")
      return g.compile(checkpointer=checkpointer)
    except Exception as exc:
      logger.warning(f"checkpointer unavailable: {exc}")

  return g.compile()
