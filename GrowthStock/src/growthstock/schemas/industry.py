"""Industry-level outputs from Stage 0 / Stage 1."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from growthstock.schemas.signal import InterpretedSignal


class IndustryType(StrEnum):
  VALIDATED = "validated"             # Stage1 quant + LLM confirmed
  EMERGING = "emerging"               # Stage0 leading-signal only
  DOUBLE_CONFIRMED = "double_confirmed"


class EmergingIndustry(BaseModel):
  industry: str
  resonance_score: float

  near_term_signals: list[InterpretedSignal] = Field(default_factory=list)
  mid_term_signals: list[InterpretedSignal] = Field(default_factory=list)
  long_term_signals: list[InterpretedSignal] = Field(default_factory=list)

  signal_source_counts: dict[str, int] = Field(default_factory=dict)
  historical_analogs: list[str] = Field(default_factory=list)

  thesis: str = ""
  confidence: float = 0.0
  risk_factors: list[str] = Field(default_factory=list)

  suggested_quant_screen: dict = Field(default_factory=dict)

  # Explainability
  rationale: str = ""
  rationale_drivers: list[str] = Field(default_factory=list)


class IndustryMeta(BaseModel):
  """Final industry passed downstream to Stage 2."""

  industry: str
  type: IndustryType
  composite_score: float
  max_weight: float
  priority: Literal["high", "normal", "exploratory"] = "normal"
  thesis: str = ""
  signal_evidence: list[str] = Field(default_factory=list)
