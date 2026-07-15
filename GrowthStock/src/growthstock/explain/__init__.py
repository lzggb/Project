"""Rationale generators — explainable, deterministic, no-LLM-required.

Per stage, given the structured output, emit a 1-2 sentence Chinese rationale
plus a list of drivers (3-5 short bullet strings). Drives the "why" UI.
"""

from growthstock.explain.rationales import (
  emerging_industry_rationale,
  final_pick_rationale,
  hot_stock_rationale,
  scored_upstream_rationale,
  upstream_candidate_rationale,
)

__all__ = [
  "emerging_industry_rationale",
  "final_pick_rationale",
  "hot_stock_rationale",
  "scored_upstream_rationale",
  "upstream_candidate_rationale",
]
