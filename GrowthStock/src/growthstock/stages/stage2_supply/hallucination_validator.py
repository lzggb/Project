"""B4 — LLM hallucination validation layer.

Path B (research_llm) generates the highest-leverage upstream candidates but
also has the highest hallucination risk: LLMs invent plausible-but-fake
relationships (e.g. real company name, wrong supply-chain position). This
module adds a post-cross_validate validation step that checks each candidate
against PRIOR independent sources, before the candidate is written to the KG.

A candidate passes when ANY of these independent signals corroborate the
upstream claim:

  1. ``multi_path``     — discovered by ≥2 of {financial, research_llm,
                          kg_inference, seed}. Cross-source convergence is
                          strong evidence of reality.
  2. ``kg_path``        — the (ts_code, downstream_industry) relationship
                          already exists in the persisted KG (independent
                          run, not this batch). KG edges from seed or prior
                          confirmed runs.
  3. ``main_business``  — SW classification matches: candidate's listed
                          business overlaps the inferred upstream segment
                          (``main_business_match >= 0.3``).
  4. ``tender``         — Stage 0 tender signals mentioned this candidate
                          (winner_name match) for the relevant industry.
  5. ``financial``      — ``is_financial_verified`` is True (Tushare
                          ``fina_indicator`` actually has data for this
                          ts_code, increasing confidence it's a real listed
                          company in operation).

Candidates that pass NO checks have their ``confidence`` multiplied by the
configured penalty (default 0.4). Candidates discovered by ≥2 paths skip the
check entirely (they're already cross-validated).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from growthstock.config import get_stage_config
from growthstock.schemas import UpstreamCandidate
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


# Names used in `validation_signals` dict. Keep aligned with the docstring.
SIGNAL_NAMES = ("multi_path", "kg_path", "main_business", "tender", "financial")


@dataclass(frozen=True)
class ValidationContext:
  """Shared, read-only context for validating all candidates in one industry."""

  as_of: date
  industry: str
  tender_signals: list[Any] = field(default_factory=list)
  kg_store: Any = None                       # KGStore | None
  main_business_floor: float = 0.3


def _check_multi_path(c: UpstreamCandidate) -> bool:
  return len(c.discovered_from or []) >= 2


def _check_kg_path(c: UpstreamCandidate, ctx: ValidationContext) -> bool:
  """Does the KG already record this ts_code as upstream of this industry?"""
  if ctx.kg_store is None:
    return False
  try:
    industries = ctx.kg_store.industries_served_by(
      c.ts_code, as_of=ctx.as_of, min_confidence=0.4, min_strength=0.25,
    )
  except Exception:
    return False
  return ctx.industry in industries


def _check_main_business(c: UpstreamCandidate, ctx: ValidationContext) -> bool:
  """SW classification supports the upstream-segment inference."""
  if c.main_business_match is None:
    return False                                # unmeasured ≠ confirmed
  return c.main_business_match >= ctx.main_business_floor


def _check_tender(c: UpstreamCandidate, ctx: ValidationContext) -> bool:
  """Stage 0 tender signals named this candidate alongside this industry."""
  if not ctx.tender_signals:
    return False
  name = (c.name or "").strip()
  if not name:
    return False
  for sig in ctx.tender_signals:
    raw = getattr(sig, "raw_metrics", None) or {}
    industry_hint = (
      raw.get("theme") or raw.get("industry") or ""
    )
    if industry_hint and ctx.industry not in industry_hint and industry_hint not in ctx.industry:
      continue
    # Match company name in winner or full text
    winner = (raw.get("winner_name") or "").strip()
    content = (getattr(sig, "content", "") or "")
    if name and (name in winner or name in content):
      return True
  return False


def _check_financial(c: UpstreamCandidate) -> bool:
  return bool(c.is_financial_verified)


def validate_one(
  c: UpstreamCandidate, ctx: ValidationContext,
) -> tuple[bool, dict[str, bool]]:
  """Run all checks; return ``(any_passed, signals_dict)``."""
  signals = {
    "multi_path":   _check_multi_path(c),
    "kg_path":      _check_kg_path(c, ctx),
    "main_business": _check_main_business(c, ctx),
    "tender":       _check_tender(c, ctx),
    "financial":    _check_financial(c),
  }
  return any(signals.values()), signals


def apply_hallucination_validation(
  candidates: list[UpstreamCandidate],
  *,
  industry: str,
  as_of: str | date,
  tender_signals: list[Any] | None = None,
) -> list[UpstreamCandidate]:
  """In-place validate each candidate; discount confidence on failure.

  Returns the same list (mutated). Failed candidates keep their entry — they
  just get a confidence haircut. Downstream filters in stage2_graph apply
  ``min_confidence`` after this and may drop them.
  """
  cfg = get_stage_config("stage2").get("hallucination_validation", {}) or {}
  if not cfg.get("enabled", True) or not candidates:
    return candidates

  penalty = float(cfg.get("failure_penalty", 0.4))
  exempt_multi_path = bool(cfg.get("exempt_multi_path", True))

  try:
    from growthstock.kg.store import get_kg_store
    kg = get_kg_store()
  except Exception:
    kg = None

  ctx = ValidationContext(
    as_of=to_date(as_of),
    industry=industry,
    tender_signals=list(tender_signals or []),
    kg_store=kg,
    main_business_floor=float(cfg.get("main_business_floor", 0.3)),
  )

  n_penalized = 0
  for c in candidates:
    passed, signals = validate_one(c, ctx)
    c.validation_signals = signals
    if passed or (exempt_multi_path and signals.get("multi_path", False)):
      c.validation_passed = True
      continue
    # Penalize: multiplicative haircut on confidence.
    c.validation_passed = False
    c.confidence = max(0.0, min(1.0, c.confidence * penalty))
    n_penalized += 1

  if n_penalized:
    logger.info(
      f"hallucination-validate[{industry}]: {n_penalized}/{len(candidates)} "
      f"candidates penalized (×{penalty})"
    )
  return candidates
