"""Pydantic request / response models for the public API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class RunRequest(BaseModel):
  as_of_date: str = Field(description="YYYY-MM-DD")
  top_industry: int = 5
  top_final: int = 20
  enable_council: bool = False
  enable_stage0: bool = True
  enable_stage2: bool = True
  enable_stage3: bool = True
  enable_stage4: bool = True
  exclude_industries: list[str] = Field(default_factory=list)
  force_include_industries: list[str] = Field(default_factory=list)


class RunHandle(BaseModel):
  run_id: str
  status: Literal["queued", "running", "succeeded", "failed"]
  created_at: datetime


class RunSummary(BaseModel):
  run_id: str
  status: Literal["queued", "running", "succeeded", "failed"]
  as_of_date: str
  created_at: datetime
  updated_at: datetime
  duration_seconds: float | None = None
  error: str | None = None
  message_count: int = 0
  n_hot_industries: int = 0
  n_upstream_candidates: int = 0
  n_scored_upstreams: int = 0
  n_final_picks: int = 0


class PickResponse(BaseModel):
  ts_code: str
  name: str
  downstream_industry: str
  total_score: float
  health_score: float
  composite_score: float
  target_weight: float
  thesis: str = ""
  catalysts: list[str] = Field(default_factory=list)
  risks: list[str] = Field(default_factory=list)
  # S4.P0.1 — multi-source signals (BL view fusion)
  growth_score: float = 0.0
  multi_theme_bonus: float = 0.0
  qualitative_moat_score: float = 0.0
  elasticity_score: float = 0.0


class PortfolioResponse(BaseModel):
  method: str
  expected_return: float
  expected_volatility: float
  sharpe: float
  hhi: float
  industry_distribution: dict[str, float]
  picks: list[PickResponse]


class RunDetail(BaseModel):
  run_id: str
  status: Literal["queued", "running", "succeeded", "failed"]
  as_of_date: str
  created_at: datetime
  updated_at: datetime
  duration_seconds: float | None = None
  error: str | None = None

  messages: list[str] = Field(default_factory=list)
  hot_industries: list[str] = Field(default_factory=list)
  emerging_industries: list[dict] = Field(default_factory=list)
  hot_stocks: list[dict] = Field(default_factory=list)
  industries_with_meta: list[dict] = Field(default_factory=list)
  upstream_per_industry: dict[str, list[dict]] = Field(default_factory=dict)
  scored_upstreams: list[dict] = Field(default_factory=list)
  final_picks: list[PickResponse] = Field(default_factory=list)
  portfolios: dict[str, PortfolioResponse] = Field(default_factory=dict)


class BacktestRequest(BaseModel):
  start: str
  end: str
  frequency: Literal["monthly", "quarterly"] = "monthly"
  include_industries: list[str] = Field(default_factory=list)


class BacktestSummary(BaseModel):
  start_date: str
  end_date: str
  total_return: float
  benchmark_return: float
  annual_return: float
  annual_vol: float
  sharpe: float
  max_drawdown: float
  information_ratio: float
  hit_rate: float
  avg_turnover: float
  rebalance_count: int
  nav_curve: list[dict[str, Any]]                          # [{date, port, bench}]
  per_period: list[dict[str, Any]]
