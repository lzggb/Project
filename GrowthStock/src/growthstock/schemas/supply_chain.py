"""Schemas for Stage 2 — supply chain mapping."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class Evidence(BaseModel):
  """Provenance for any extracted supply-chain claim. ≤200 字原文摘录强约束。"""

  source_type: Literal[
    "financial_report",
    "research_report",
    "news",
    "kg",
    "announcement",
    "seed",
    "sw_classification",
  ]
  doc_id: str
  quote: str = Field(max_length=200)
  publish_date: date
  url: str | None = None
  extracted_by: str = "rule"           # 'rule' | 'llm-haiku' | 'llm-sonnet'


class UpstreamSegment(BaseModel):
  segment_name: str                    # 如 "光芯片/PCB"
  description: str = ""
  key_technologies: list[str] = Field(default_factory=list)
  key_materials: list[str] = Field(default_factory=list)


class UpstreamCandidate(BaseModel):
  """A listed upstream supplier discovered for a downstream industry."""

  ts_code: str
  name: str

  upstream_segments: list[UpstreamSegment] = Field(default_factory=list)
  downstream_industry: str

  relation_strength: float = Field(ge=0.0, le=1.0)
  business_exposure_pct: float | None = None
  customer_concentration: float | None = None
  historical_supply_years: int = 0

  evidence: list[Evidence] = Field(default_factory=list)
  confidence: float = Field(ge=0.0, le=1.0)
  discovered_from: list[str] = Field(default_factory=list)

  is_double_confirmed: bool = False
  is_financial_verified: bool = False

  # Degree to which the candidate's own listed-company main business overlaps
  # the upstream segment we inferred. 1.0 = exact SW-L3 / "主营" match, 0.0 =
  # only loosely related (e.g. SW-L2-only sibling, or research report flagged
  # "试产"). None = unmeasured (legacy KG edge, kg_inference path). Used as a
  # multiplicative damping factor in cross_validate so SW-classification
  # backfill never out-scores a name with explicit research-report exposure.
  main_business_match: float | None = None

  rationale: str = ""                       # explainable "why this is upstream"
  rationale_evidence_keys: list[str] = Field(default_factory=list)

  # ── M1 growth quality dimensions ─────────────────────────────
  # Each None when data not yet sourced. Pulled by Path A from Tushare
  # (cashflow/fina_indicator) or extracted from research reports (Path B).
  market_share_pct: float | None = None      # 0-1: segment share (research-extracted)
  orders_growth_yoy: float | None = None     # in-hand orders YoY (-1.0~+inf, capped)
  capex_growth_yoy: float | None = None      # capex YoY from cashflow
  rd_intensity: float | None = None          # R&D / revenue ratio (0-1)
  domestic_replacement: float | None = None  # 0-1: domestic substitution level
  growth_score: float = 0.0                  # composite 0-100, computed at cross_validate

  # ── M4 multi-hop customer graph ─────────────────────────────
  # ts_codes of named downstream customers extracted from research reports.
  # Stage 2 uses this to detect 通吃型 suppliers serving multiple hot themes.
  customer_ts_codes: list[str] = Field(default_factory=list)
  served_industries: list[str] = Field(default_factory=list)  # reverse-index fill
  multi_theme_bonus: float = 0.0             # 0-15 added to growth_score

  # ── B4 hallucination validation ─────────────────────────────
  # Cross-source validation signals — independent of cross_validate's
  # source-count bonus. Each True means an independent corroborating signal
  # was found in PRIOR data (not the same path that surfaced this candidate).
  # When ALL signals are False on a research-only candidate, confidence is
  # heavily discounted (B4: hallucination guard).
  validation_signals: dict[str, bool] = Field(default_factory=dict)
  validation_passed: bool = True             # False means hallucination penalty applied
