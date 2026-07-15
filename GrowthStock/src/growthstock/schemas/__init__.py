"""Pydantic schemas — single source of truth for cross-stage data shapes."""

from growthstock.schemas.industry import EmergingIndustry, IndustryMeta
from growthstock.schemas.signal import RawSignal, InterpretedSignal, SignalSource
from growthstock.schemas.stock import (
  HotStock,
  CouncilVerdict,
  FactorBreakdown,
)
from growthstock.schemas.supply_chain import (
  Evidence,
  UpstreamCandidate,
  UpstreamSegment,
)
from growthstock.schemas.scoring import FactorScoreDetail, ScoredUpstream
from growthstock.schemas.risk import (
  DimensionScore,
  FinalPick,
  Portfolio,
  RiskFlags,
)

__all__ = [
  "EmergingIndustry",
  "IndustryMeta",
  "RawSignal",
  "InterpretedSignal",
  "SignalSource",
  "HotStock",
  "CouncilVerdict",
  "FactorBreakdown",
  "Evidence",
  "UpstreamCandidate",
  "UpstreamSegment",
  "FactorScoreDetail",
  "ScoredUpstream",
  "DimensionScore",
  "FinalPick",
  "Portfolio",
  "RiskFlags",
]
