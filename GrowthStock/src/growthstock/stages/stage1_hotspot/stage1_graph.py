"""Stage 1 main subgraph: data → 7 factors (parallel) → synthesis → council → fusion → industry."""

from __future__ import annotations

import asyncio
from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send


def _merge_dict(a: dict, b: dict) -> dict:
  return {**(a or {}), **(b or {})}


def _take_last(a, b):
  """Pick last write — for keys that may receive identical concurrent writes."""
  return b if b is not None else a

from growthstock.config import get_stage_config
from growthstock.schemas import HotStock
from growthstock.stages.stage1_hotspot.council import build_single_council
from growthstock.stages.stage1_hotspot.factors import FACTOR_REGISTRY
from growthstock.stages.stage1_hotspot.factor_synthesis import (
  compute_dynamic_weights,
  select_regime_weights,
  synthesize_hot_score,
)
from growthstock.tools.market_regime import (
  confirm_regime,
  detect_market_regime,
  smoothed_regime,
)
from growthstock.stages.stage1_hotspot.industry_aggregator import (
  aggregate_to_industry,
  materialize_hot_stocks,
)
from growthstock.state import GrowthStockState
from growthstock.tools.market_data import get_market_service
from growthstock.utils.logger import logger


# ─── internal shared dict for parallel factor accumulation ───
class _Stage1State(TypedDict, total=False):
  run_id: str
  as_of_date: Annotated[str, _take_last]        # tolerate parallel Send write-backs
  top_n_industry: Annotated[int, _take_last]
  user_constraints: Annotated[dict[str, Any], _take_last]

  raw_market_data: dict[str, Any]                         # MarketSnapshot serialized
  factor_panels: Annotated[dict[str, Any], _merge_dict]
  factor_weights: dict[str, float]
  scored_df: Any                                          # polars DataFrame
  hot_stocks: list[HotStock]
  council_results: Annotated[dict[str, Any], _merge_dict]
  hot_industries: list[str]
  regime_score: float                                     # bull/neutral/bear gate
  regime_label: str
  messages: Annotated[list[str], add]
  costs: Annotated[list[dict], add]


async def fetch_market_node(state: _Stage1State) -> dict:
  svc = get_market_service()
  snapshot = await svc.fetch_universe_snapshot(state["as_of_date"], universe_size_cap=300)
  return {
    "raw_market_data": {"snapshot": snapshot},
    "messages": [f"market snapshot ready: {len(snapshot.universe)} stocks"],
  }


def _make_factor_node(name: str):
  """Factory: build a sync node per factor (Polars is sync-friendly)."""
  fn = FACTOR_REGISTRY[name]

  async def _node(state: _Stage1State) -> dict:
    snapshot = state["raw_market_data"]["snapshot"]
    df = await asyncio.to_thread(fn, snapshot)
    return {
      "factor_panels": {name: df},
      "messages": [f"factor[{name}] computed: {len(df)} rows"],
    }

  _node.__name__ = f"factor_{name}_node"
  return _node


async def composite_node(state: _Stage1State) -> dict:
  cfg = get_stage_config("stage1")["factors"]
  enabled = cfg["enabled"]
  static_w = cfg["static_weights"]

  # Detect market regime — cached per (as_of, benchmark) so reusing later
  # (in industry_rank_node) is free. Apply EMA smoothing (or legacy hysteresis)
  # so single-bar noise doesn't whipsaw the acted-upon score.
  regime_score: float | None = None
  regime_label = "neutral"
  ra_cfg = cfg.get("regime_aware", {}) or {}
  sm_cfg = ra_cfg.get("smoothing", {}) or {}
  mode = sm_cfg.get(
    "mode",
    "hysteresis" if ra_cfg.get("hysteresis_periods", 1) > 1 else "off",
  )
  try:
    if mode == "ema":
      regime = await smoothed_regime(
        state["as_of_date"],
        ema_alpha=float(sm_cfg.get("ema_alpha", 0.5)),
      )
    elif mode == "hysteresis":
      regime = await confirm_regime(
        state["as_of_date"],
        hysteresis_periods=int(sm_cfg.get("hysteresis_periods", 2)),
      )
    else:
      regime = await detect_market_regime(state["as_of_date"])
    regime_score = float(regime.regime_score)
    regime_label = regime.label
  except Exception as exc:
    logger.warning(f"stage1 regime detect failed ({exc}); falling back to neutral")

  # Regime-select static weights, then blend with dynamic IC if available.
  regime_static, label = select_regime_weights(static_w, enabled, regime_score)
  weights = compute_dynamic_weights(
    ic_history=None,                                       # MVP: no IC history yet
    enabled_factors=enabled,
    static_weights=regime_static,
  )

  panels = state["factor_panels"]
  snapshot = state["raw_market_data"]["snapshot"]
  scored = synthesize_hot_score(
    factor_dfs={k: v for k, v in panels.items() if k in enabled and not v.is_empty()},
    weights=weights,
    universe=snapshot.universe,
  )
  return {
    "scored_df": scored,
    "factor_weights": weights,
    "regime_score": regime_score if regime_score is not None else 0.5,
    "regime_label": label,
    "messages": [
      f"regime: {label} (score={regime_score:.2f})" if regime_score is not None
      else "regime: neutral (detect failed)",
      f"composite hot_score computed; weights={weights}",
    ],
  }


async def materialize_for_council_node(state: _Stage1State) -> dict:
  """Materialize Top-N hot stocks BEFORE council fan-out so fusion can see them."""
  llm_cfg = get_stage_config("stage1")["llm_council"]
  top_n = int(llm_cfg.get("coarse_screen_top_n", 200))
  panels = state["factor_panels"]
  candidates = materialize_hot_stocks(state["scored_df"], panels, top_n=top_n)
  return {"hot_stocks": candidates,
          "messages": [f"materialized {len(candidates)} candidates for council"]}


def dispatch_to_council(state: _Stage1State):
  """Fan-out hot_stocks (already materialized) to council subgraph."""
  llm_cfg = get_stage_config("stage1")["llm_council"]
  if not llm_cfg.get("enabled", True):
    return []
  return [
    Send("single_council", {
      "candidate": c,
      "as_of_date": state["as_of_date"],
      "costs": [],
    })
    for c in state.get("hot_stocks", [])
  ]


async def council_collect_node(state: _Stage1State) -> dict:
  """No-op aggregator (council results land via dict merger automatically)."""
  return {"messages": ["council debates finished"]}


async def fusion_node(state: _Stage1State) -> dict:
  """Combine quant_score and llm_score into final hot_score; refresh top-N.

  When ``disagreement_score`` exceeds ``disagreement_penalty_threshold``, the
  final hot_score is multiplied by ``disagreement_penalty_factor`` (default
  0.8) AND the stock is flagged ``needs_review=True`` so downstream surfaces
  (CLI / API / UI) can render a "需重点研判" badge.
  """
  llm_cfg = get_stage_config("stage1")["llm_council"]
  alpha = float(llm_cfg.get("fusion_alpha", 0.6))
  dynamic = bool(llm_cfg.get("dynamic_alpha", True))
  disagree_th = float(llm_cfg.get("disagreement_penalty_threshold", 0.7))
  disagree_pen = float(llm_cfg.get("disagreement_penalty_factor", 0.8))

  council = state.get("council_results", {})
  fused: list[HotStock] = []
  high_disagree = 0
  for hs in state.get("hot_stocks", []):
    verdict = council.get(hs.ts_code)
    if verdict is None:
      fused.append(hs)
      continue
    a = alpha
    if dynamic:
      a = alpha + (1 - alpha) * verdict.disagreement_score * 0.5
      a = min(0.9, max(0.3, a))
    final_score = a * hs.quant_score + (1 - a) * verdict.llm_score

    # High-disagreement penalty — confidence haircut on names where the
    # council failed to converge. Discount applied AFTER alpha-blend so it
    # affects the final picked rank, not just the LLM component.
    needs_review = verdict.disagreement_score >= disagree_th
    if needs_review:
      final_score *= disagree_pen
      high_disagree += 1

    hs.hot_score = float(final_score)
    hs.factor_breakdown.llm_score = verdict.llm_score
    hs.factor_breakdown.thesis = verdict.thesis
    hs.factor_breakdown.disagreement = verdict.disagreement_score
    hs.factor_breakdown.needs_review = needs_review
    fused.append(hs)

  fused.sort(key=lambda x: -x.hot_score)
  msg = (
    f"fusion done; alpha={alpha} dynamic={dynamic} "
    f"high_disagreement≥{disagree_th}: {high_disagree} (×{disagree_pen} penalty)"
  )
  return {
    "hot_stocks": fused[: get_stage_config("stage1")["output"]["top_n_stocks"]],
    "messages": [msg],
  }


async def industry_rank_node(state: _Stage1State) -> dict:
  cfg = get_stage_config("stage1")["industry"]
  scored = state["scored_df"]
  earnings = state["factor_panels"].get("earnings")
  if earnings is None or earnings.is_empty():
    import polars as pl

    earnings = pl.DataFrame({"ts_code": scored["ts_code"], "earnings": [0.0] * len(scored)})

  excluded = state.get("user_constraints", {}).get("exclude_industries", [])
  industries = aggregate_to_industry(
    scored, earnings,
    top_n=state.get("top_n_industry", cfg["top_n"]),
    excluded=excluded,
    as_of_date=state.get("as_of_date"),
    regime_label=state.get("regime_label", "neutral"),
    regime_score=state.get("regime_score"),
  )
  return {"hot_industries": industries,
          "messages": [f"hot_industries: {industries}"]}


def build_stage1_subgraph(enable_council: bool | None = None):
  """Compile Stage 1 graph. `enable_council` overrides config when given."""
  cfg = get_stage_config("stage1")
  use_council = (
    cfg["llm_council"]["enabled"] if enable_council is None else enable_council
  )

  g = StateGraph(_Stage1State)
  g.add_node("fetch_market", fetch_market_node)

  factor_names = cfg["factors"]["enabled"]
  for name in factor_names:
    g.add_node(f"factor_{name}", _make_factor_node(name))

  g.add_node("composite", composite_node)
  g.add_node("industry_rank", industry_rank_node)

  g.add_edge(START, "fetch_market")
  for name in factor_names:
    g.add_edge("fetch_market", f"factor_{name}")
    g.add_edge(f"factor_{name}", "composite")

  if use_council:
    g.add_node("materialize_for_council", materialize_for_council_node)
    g.add_node("single_council", build_single_council())
    g.add_node("council_collect", council_collect_node)
    g.add_node("fusion", fusion_node)

    g.add_edge("composite", "materialize_for_council")
    g.add_conditional_edges(
      "materialize_for_council", dispatch_to_council, ["single_council"]
    )
    g.add_edge("single_council", "council_collect")
    g.add_edge("council_collect", "fusion")
    g.add_edge("fusion", "industry_rank")
  else:
    # Skip council, materialize hot_stocks here
    async def materialize_only(state: _Stage1State) -> dict:
      panels = state["factor_panels"]
      cap = get_stage_config("stage1")["output"]["top_n_stocks"]
      stocks = materialize_hot_stocks(state["scored_df"], panels, top_n=cap)
      return {"hot_stocks": stocks}

    g.add_node("materialize", materialize_only)
    g.add_edge("composite", "materialize")
    g.add_edge("materialize", "industry_rank")

  g.add_edge("industry_rank", END)
  logger.info(f"Stage1 subgraph compiled (council={use_council})")
  return g.compile()
