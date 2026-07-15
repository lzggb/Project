"""LangGraph subgraph for a single stock's council debate."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from growthstock.stages.stage1_hotspot.council.agents import (
  CouncilState,
  bear_analyst_node,
  bull_analyst_node,
  industry_expert_node,
  macro_strategist_node,
  quant_researcher_node,
  supervisor_node,
)


def build_single_council():
  """5 analysts run in parallel → Supervisor synthesizes."""
  g = StateGraph(CouncilState)

  g.add_node("bull", bull_analyst_node)
  g.add_node("bear", bear_analyst_node)
  g.add_node("industry", industry_expert_node)
  g.add_node("macro", macro_strategist_node)
  g.add_node("quant", quant_researcher_node)
  g.add_node("supervisor", supervisor_node)

  for agent in ["bull", "bear", "industry", "macro", "quant"]:
    g.add_edge(START, agent)
    g.add_edge(agent, "supervisor")

  g.add_edge("supervisor", END)
  return g.compile()
