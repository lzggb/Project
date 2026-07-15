"""Pipeline service — single source of truth for running the main graph.

CLI, FastAPI background worker, and the backtest loop all go through
`run_pipeline` so the input-state shape, recursion limit, and message streaming
behave identically across surfaces.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from growthstock.graph import build_main_graph


# Mirrors the contract `build_main_graph().astream` expects. Documented here so
# CLI/API don't have to keep the literal dict in sync.
_EMPTY_LISTS = ("raw_signals", "interpreted_signals", "messages", "costs")


@dataclass(frozen=True)
class PipelineConfig:
  """Inputs needed to launch one pipeline run.

  Centralized so CLI flags, API request bodies, and backtest iterations all
  flow through the same dataclass and produce a byte-identical input_state.
  """

  as_of_date: str
  top_industry: int = 5
  top_final: int = 10
  exclude_industries: tuple[str, ...] = ()
  force_include_industries: tuple[str, ...] = ()
  enable_council: bool = True
  enable_stage0: bool = True
  enable_stage2: bool = True
  enable_stage3: bool = True
  enable_stage4: bool = True
  run_id: str = ""
  recursion_limit: int = 200
  extra_state: dict[str, Any] = field(default_factory=dict)

  def to_input_state(self) -> dict[str, Any]:
    state: dict[str, Any] = {
      "run_id": self.run_id,
      "as_of_date": self.as_of_date,
      "top_n_industry": self.top_industry,
      "top_n_final": self.top_final,
      "user_constraints": {"exclude_industries": list(self.exclude_industries)},
      "enable_council": self.enable_council,
      "enable_stage0": self.enable_stage0,
      "enable_stage2": self.enable_stage2,
      "enable_stage3": self.enable_stage3,
      "enable_stage4": self.enable_stage4,
      "force_include_industries": list(self.force_include_industries),
    }
    for k in _EMPTY_LISTS:
      state[k] = []
    if self.extra_state:
      state.update(self.extra_state)
    return state

  def graph_config(self) -> dict[str, Any]:
    return {
      "configurable": {"thread_id": self.run_id or "default"},
      "recursion_limit": self.recursion_limit,
    }


OnMessage = Callable[[str], None]


async def run_pipeline(
  cfg: PipelineConfig,
  *,
  on_message: OnMessage | None = None,
  graph: Any = None,
) -> dict[str, Any]:
  """Drive the LangGraph pipeline to completion.

  `on_message` fires once per newly-appended message in ``state["messages"]``,
  matching the streaming contract that both Rich console and SSE consumers
  expect. The full final state is returned.
  """
  g = graph if graph is not None else build_main_graph(use_checkpointer=False)
  state = cfg.to_input_state()
  config = cfg.graph_config()

  final_state: dict[str, Any] = {}
  last_msg_seen = 0
  async for event in g.astream(state, config=config, stream_mode="values"):
    final_state = event
    if on_message is not None:
      msgs = event.get("messages") or []
      if len(msgs) > last_msg_seen:
        for m in msgs[last_msg_seen:]:
          on_message(m)
        last_msg_seen = len(msgs)
  return final_state
