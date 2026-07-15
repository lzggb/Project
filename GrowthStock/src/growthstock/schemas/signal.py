"""Schemas for early signals (Stage 0)."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class SignalSource(StrEnum):
  POLICY = "policy"
  RESEARCH_VISIT = "research_visit"
  OVERSEAS = "overseas"
  TENDER = "tender"
  CUSTOMS = "customs"
  HIRING = "hiring"
  PATENT = "patent"
  SOCIAL = "social"
  CAPITAL = "capital"


class SourceTier(StrEnum):
  T1 = "t1"   # daily
  T2 = "t2"   # weekly
  T3 = "t3"   # streaming


class RawSignal(BaseModel):
  """A raw observation from a single radar before interpretation."""

  signal_id: str
  source: SignalSource
  tier: SourceTier
  observed_at: datetime
  as_of_date: date
  title: str
  content: str
  raw_metrics: dict[str, Any] = Field(default_factory=dict)
  anomaly_score: float = 0.0
  url: str | None = None


class IndustryImpact(BaseModel):
  industry: str                   # 申万二级行业名
  thesis: str
  lag_months: float               # 信号 → 业绩兑现时滞
  strength: float = Field(ge=0.0, le=1.0)
  key_companies: list[str] = Field(default_factory=list)


class InterpretedSignal(BaseModel):
  """A raw signal after LLM interpretation + industry mapping."""

  signal_id: str
  source: SignalSource
  as_of_date: date
  summary: str

  first_order: list[IndustryImpact] = Field(default_factory=list)
  second_order: list[IndustryImpact] = Field(default_factory=list)

  historical_analog: str | None = None
  key_assumptions: list[str] = Field(default_factory=list)
  confidence: float = Field(default=0.0, ge=0.0, le=1.0)

  # Provenance
  raw_signal: RawSignal | None = None
