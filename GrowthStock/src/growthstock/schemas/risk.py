"""Stage 4 schemas — risk filtering + portfolio output."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RiskFlags(BaseModel):
  """Aggregated risk diagnostics for a single company."""

  hard_blocks: list[str] = Field(default_factory=list)        # >0 → exclude
  warnings: list[str] = Field(default_factory=list)           # ↓ confidence

  # Financial health
  z_score: float = 0.0                                        # Altman Z
  f_score: int = 0                                            # Piotroski F (0-9)
  ocf_to_ni: float = 0.0
  debt_to_assets: float = 0.0
  roe_minus_roic: float = 0.0

  # Valuation
  pe_percentile_5y: float = 0.5                               # 0-1
  pb_percentile_5y: float = 0.5
  peg: float = 1.0
  dcf_intrinsic_to_price: float = 1.0

  # Liquidity
  adv_20d: float = 0.0                                        # ¥
  amihud: float = 0.0
  turnover_20d: float = 0.0

  # Tail risk
  goodwill_to_equity: float = 0.0
  pledge_ratio: float = 0.0
  audit_opinion: str = "标准"
  related_party_tx_ratio: float = 0.0

  # Technical
  beta_252d: float = 1.0
  vol_252d: float = 0.0
  max_drawdown_252d: float = 0.0
  var_95_1d: float = 0.0


class DimensionScore(BaseModel):
  """A 0-1 score for one of the five risk dimensions."""

  dimension: Literal["financial", "valuation", "liquidity", "tail_risk", "technical"]
  score: float = Field(ge=0.0, le=1.0)
  breakdown: dict[str, float] = Field(default_factory=dict)
  data_completeness: float = Field(default=1.0, ge=0.0, le=1.0)


class FinalPick(BaseModel):
  """One company that survived Stage 4 and is recommended for the portfolio."""

  # Identity (from Stage 3)
  ts_code: str
  name: str
  downstream_industry: str

  # Carried
  stage3_total_score: float
  stage3_confidence: float

  # Dimension scores
  dimensions: dict[str, DimensionScore] = Field(default_factory=dict)
  risk_flags: RiskFlags = Field(default_factory=RiskFlags)

  # Composite
  health_score: float                                          # 0-100
  composite_score: float                                       # final ranking score
  final_confidence: float

  # S4.P0.4 — Sector rotation opportunity (机会信号,与 health 解耦)
  # health_score 衡量"安不安全",rotation_score 衡量"是否同板块补涨候选"。
  # 二者分开:补涨股可能 health 一般但 rotation_score 高(基本面对等 + 涨幅
  # 滞后 + 估值折价 + 板块在热)。final composite 同时融入两者。
  rotation_score: float = 0.0                                  # 0-1
  rotation_breakdown: dict[str, float] = Field(default_factory=dict)

  # S4.P0.4.6 — Trend continuation (leader 延续 bonus,与 rotation 互补)
  # rotation 奖励"补涨",continuation 奖励"沿趋势延续"。互斥触发:
  # rotation_score < 0.45 + sector_heat 高 + 自身 60d 强于板块中位 + stage3 高
  # → 给 leader 一个温和加分,使其也能进入 portfolio Top-N。
  continuation_score: float = 0.0                              # 0-1
  continuation_breakdown: dict[str, float] = Field(default_factory=dict)

  # S4.P0.1 — multi-source signals for Black-Litterman posterior
  growth_score: float = 0.0                                    # Stage 2 0-100
  multi_theme_bonus: float = 0.0                               # Stage 2 0-15
  qualitative_moat_score: float = 0.0                          # Stage 3 LLM 0-1
  elasticity_score: float = 0.0                                # Stage 3 0-1

  # Portfolio
  target_weight: float = 0.0                                   # 0-1
  position_band: tuple[float, float] = (0.02, 0.15)

  # LLM
  investment_thesis: str = ""                                  # ≤150 chars
  key_catalysts: list[str] = Field(default_factory=list)
  key_risks: list[str] = Field(default_factory=list)


class Portfolio(BaseModel):
  """A complete actionable portfolio."""

  picks: list[FinalPick]
  optimization_method: Literal["equal", "risk_parity", "black_litterman"]

  expected_return: float
  expected_volatility: float
  sharpe: float

  industry_distribution: dict[str, float] = Field(default_factory=dict)
  concentration_hhi: float = 0.0
  active_share: float = 0.0

  diagnostic: dict[str, float] = Field(default_factory=dict)
