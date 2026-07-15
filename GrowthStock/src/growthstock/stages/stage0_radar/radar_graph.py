"""Stage 0 LangGraph subgraph — radars (parallel) → anomaly → LLM → resonance."""

from __future__ import annotations

import asyncio
from operator import add
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from growthstock.config import get_stage_config
from growthstock.schemas import EmergingIndustry
from growthstock.schemas.signal import InterpretedSignal, RawSignal
from growthstock.stages.stage0_radar.anomaly_detector import filter_signals
from growthstock.stages.stage0_radar.radars import RADAR_REGISTRY
from growthstock.stages.stage0_radar.resonance_scorer import score_emerging_industries
from growthstock.stages.stage0_radar.signal_interpreter import interpret_signals_parallel
from growthstock.utils.logger import logger


class _Stage0State(TypedDict, total=False):
  as_of_date: str
  raw_signals: Annotated[list[RawSignal], add]               # accumulated from radars
  filtered_signals: list[RawSignal]                          # post-anomaly, replaced
  interpreted_signals: list[InterpretedSignal]               # replaced (single producer)
  emerging_industries: list[EmergingIndustry]
  messages: Annotated[list[str], add]


def _make_radar_node(name: str):
  fn = RADAR_REGISTRY[name]

  async def _node(state: _Stage0State) -> dict:
    signals = await fn(state["as_of_date"])
    return {
      "raw_signals": signals,
      "messages": [f"radar[{name}] emitted {len(signals)} raw signals"],
    }

  _node.__name__ = f"radar_{name}_node"
  return _node


async def anomaly_filter_node(state: _Stage0State) -> dict:
  before = len(state.get("raw_signals", []))
  filtered = filter_signals(list(state.get("raw_signals", [])))
  return {
    "filtered_signals": filtered,
    "messages": [f"anomaly filter: {before} → {len(filtered)} survived"],
  }


async def interpret_node(state: _Stage0State) -> dict:
  signals = state.get("filtered_signals", []) or state.get("raw_signals", [])
  if not signals:
    return {"interpreted_signals": [], "messages": ["no signals to interpret"]}
  cfg = get_stage_config("stage0")["llm_interpretation"]
  interpreted = await interpret_signals_parallel(
    signals,
    concurrency=int(cfg.get("max_concurrent", 8)),
  )
  return {
    "interpreted_signals": interpreted,
    "messages": [f"interpreted {len(interpreted)} signals via LLM"],
  }


async def resonance_node(state: _Stage0State) -> dict:
  industries = score_emerging_industries(
    state.get("interpreted_signals", []),
    as_of=state["as_of_date"],
  )
  return {
    "emerging_industries": industries,
    "messages": [f"emerging industries: {[ei.industry for ei in industries]}"],
  }


# `asyncio` imported but unused at module level — silence linter
_ = asyncio


def build_stage0_subgraph():
  """Compile Stage 0 — radars run in parallel, then sequential pipeline."""
  g = StateGraph(_Stage0State)

  # Override default reducer for raw_signals because we replace at filter step
  # Workaround: keep filter idempotent by replacing with full filtered list.
  cfg = get_stage_config("stage0")["radars"]
  enabled_radars = [name for name, c in cfg.items() if c.get("enabled", True)]

  for name in enabled_radars:
    g.add_node(f"radar_{name}", _make_radar_node(name))

  g.add_node("anomaly_filter", anomaly_filter_node)
  g.add_node("interpret", interpret_node)
  g.add_node("resonance", resonance_node)

  for name in enabled_radars:
    g.add_edge(START, f"radar_{name}")
    g.add_edge(f"radar_{name}", "anomaly_filter")

  g.add_edge("anomaly_filter", "interpret")
  g.add_edge("interpret", "resonance")
  g.add_edge("resonance", END)

  logger.info(f"Stage0 subgraph compiled with radars: {enabled_radars}")
  return g.compile()
