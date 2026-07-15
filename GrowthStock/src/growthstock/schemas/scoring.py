"""Stage 3 output schemas — scored upstream companies."""

from __future__ import annotations

from pydantic import BaseModel, Field

from growthstock.schemas import UpstreamCandidate


class FactorScoreDetail(BaseModel):
  """Per-factor score + transparent breakdown for explainability."""

  score: float = Field(ge=0.0, le=1.0)
  breakdown: dict[str, float] = Field(default_factory=dict)
  data_completeness: float = Field(default=1.0, ge=0.0, le=1.0)


class ScoredUpstream(BaseModel):
  """One company, scored across all four factors for one downstream industry."""

  # Identity (carried from Stage 2)
  ts_code: str
  name: str
  downstream_industry: str
  segments: list[str] = Field(default_factory=list)

  # Carried from Stage 2 for context
  relation_strength: float
  stage2_confidence: float
  discovered_from: list[str] = Field(default_factory=list)   # path provenance from Stage 2
  # S4.P0.1 — pass-through multi-source signals from Stage 2 to Stage 4 BL
  growth_score: float = 0.0                                  # Stage 2 growth composite (0-100)
  multi_theme_bonus: float = 0.0                             # M4 multi-theme boost (0-15)

  # Five factor outputs (valuation_room added P0.3 — caps overheated names)
  exposure: FactorScoreDetail
  elasticity: FactorScoreDetail
  moat: FactorScoreDetail
  growth: FactorScoreDetail
  valuation_room: FactorScoreDetail

  # Qualitative LLM augmentation
  qualitative_moat: str | None = None
  qualitative_moat_score: float = 0.0       # 0-1 adjustment to moat

  # Composition
  weight_profile: str                       # tech | cyclic | consumer | pharma | default
  weights_used: dict[str, float]
  total_score: float                        # 0-100
  confidence: float                         # combined confidence

  # Ranks (filled after global aggregation)
  rank_in_industry: int = 0
  rank_global: int = 0

  # Explainability
  rationale: str = ""
  rationale_drivers: list[str] = Field(default_factory=list)

  @classmethod
  def from_candidate(
    cls,
    candidate: UpstreamCandidate,
    *,
    exposure: FactorScoreDetail,
    elasticity: FactorScoreDetail,
    moat: FactorScoreDetail,
    growth: FactorScoreDetail,
    valuation_room: FactorScoreDetail,
    weight_profile: str,
    weights_used: dict[str, float],
    total_score: float,
    confidence: float,
  ) -> "ScoredUpstream":
    return cls(
      ts_code=candidate.ts_code,
      name=candidate.name,
      downstream_industry=candidate.downstream_industry,
      segments=[s.segment_name for s in candidate.upstream_segments],
      relation_strength=candidate.relation_strength,
      stage2_confidence=candidate.confidence,
      discovered_from=list(candidate.discovered_from),
      growth_score=float(getattr(candidate, "growth_score", 0.0) or 0.0),
      multi_theme_bonus=float(getattr(candidate, "multi_theme_bonus", 0.0) or 0.0),
      exposure=exposure, elasticity=elasticity, moat=moat, growth=growth,
      valuation_room=valuation_room,
      weight_profile=weight_profile,
      weights_used=weights_used,
      total_score=total_score,
      confidence=confidence,
    )
