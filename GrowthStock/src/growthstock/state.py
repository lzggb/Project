"""LangGraph shared state for the full pipeline."""

from __future__ import annotations

from operator import add
from typing import Annotated, Any, TypedDict

from growthstock.schemas import (
  EmergingIndustry,
  FinalPick,
  HotStock,
  IndustryMeta,
  InterpretedSignal,
  Portfolio,
  RawSignal,
  ScoredUpstream,
  UpstreamCandidate,
)


class GrowthStockState(TypedDict, total=False):
  """Shared state across all stages.

  `Annotated[list, add]` enables parallel-node result merging.
  """

  # ── Inputs ──
  run_id: str
  as_of_date: str
  top_n_industry: int
  top_n_final: int
  user_constraints: dict[str, Any]
  enable_council: bool                       # override yaml at runtime
  enable_stage0: bool
  force_include_industries: list[str]        # inject into Stage 2 even if not in hot/emerging

  # ── Stage 0 outputs ──
  raw_signals: Annotated[list[RawSignal], add]
  interpreted_signals: Annotated[list[InterpretedSignal], add]
  emerging_industries: list[EmergingIndustry]

  # ── Stage 1 outputs ──
  raw_market_data: dict[str, Any]
  factor_panels: dict[str, Any]            # factor_name → Polars DF (lazy)
  factor_weights: dict[str, float]
  hot_stocks: list[HotStock]
  hot_industries: list[str]

  # ── Fusion ──
  industries_with_meta: list[IndustryMeta]

  # ── Stage 2 outputs ──
  upstream_candidates: list[UpstreamCandidate]
  industry_upstream: dict[str, list[UpstreamCandidate]]
  kg_writes: int
  enable_stage2: bool

  # ── Stage 3 outputs ──
  scored_upstreams: list[ScoredUpstream]
  enable_stage3: bool
  regime_score: float                        # S3.P0.5 — market regime (0=bear, 1=bull)

  # ── Stage 4 outputs ──
  final_picks: list[FinalPick]
  portfolios: dict[str, Portfolio]
  enable_stage4: bool

  # ── Meta ──
  messages: Annotated[list[str], add]
  errors: Annotated[list[str], add]
  costs: Annotated[list[dict], add]        # LLM cost tracking
