"""Stock-level outputs (Stage 1)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class FactorBreakdown(BaseModel):
  momentum: float = 0.0
  reversal: float = 0.0
  capital: float = 0.0
  earnings: float = 0.0
  sentiment: float = 0.0
  institution: float = 0.0
  volprice: float = 0.0
  technical: float = 0.0

  # populated after LLM Council
  llm_score: float | None = None
  thesis: str | None = None
  disagreement: float | None = None
  needs_review: bool = False               # raised when council disagreement crosses threshold


class HotStock(BaseModel):
  ts_code: str
  name: str
  industry_l1: str
  industry_l2: str
  concept_tags: list[str] = Field(default_factory=list)
  hot_score: float
  quant_score: float
  factor_breakdown: FactorBreakdown
  rationale: str = ""                       # explainable "why hot"
  rationale_drivers: list[str] = Field(default_factory=list)


class CouncilVerdict(BaseModel):
  ts_code: str
  bull_score: float = 0.0
  bear_score: float = 0.0
  industry_score: float = 0.0
  macro_score: float = 0.0
  quant_score: float = 0.0

  llm_score: float = 0.0
  thesis: str = ""
  key_disagreement: str = ""
  decisive_view: str = ""
  disagreement_score: float = 0.0
  needs_further_research: bool = False
