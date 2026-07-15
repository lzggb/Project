"""B1 — Quantitative relation_strength via measurable topology components.

The legacy ``cross_validate`` formula computes ``relation_strength`` as
``max(per-path strength) + source_bonuses``. This rewards source convergence
but ignores **how strong the actual supply relationship is**.

This module derives a *quantitative* strength score from measurable signals
and blends it with the legacy strength so candidates with strong topology
evidence outrank those with merely many low-quality sources.

Components (sum to 1.0):

  * ``exposure``       (0.40) — business_exposure_pct: how much of the
                                company's revenue depends on this segment
  * ``exclusivity``    (0.30) — 1 / (1 + 0.3*(n_served - 1)): one downstream
                                = fully exclusive (1.0); 5 downstreams = 0.4
  * ``evidence_quality`` (0.30) — discovery-source-derived prior on how
                                reliable the topology claim is

Final ``relation_strength`` = ``(1 - blend) * legacy + blend * quant``.
``blend_weight`` defaults to 0.5 — conservative initial mixing.

Note: This runs AFTER ``_apply_multi_theme_bonus`` populates
``served_industries`` (in ``aggregate_node``), so ``exclusivity`` reflects
the FULL cross-industry topology, not just this industry's view.
"""

from __future__ import annotations

from growthstock.config import get_stage_config
from growthstock.schemas import UpstreamCandidate
from growthstock.utils.logger import logger


# Evidence-source prior — strength of belief in the relationship given the
# discovery path. Hand-calibrated; tune after backtest comparison.
_EVIDENCE_QUALITY: dict[frozenset[str], float] = {
  frozenset({"seed"}):                                  0.95,
  frozenset({"seed", "financial_report"}):              0.97,
  frozenset({"seed", "research_report"}):               0.95,
  frozenset({"financial_report"}):                      0.90,
  frozenset({"financial_report", "research_report"}):   0.95,
  frozenset({"financial_report", "kg"}):                0.92,
  frozenset({"research_report", "kg"}):                 0.85,
  frozenset({"research_report", "financial_report", "kg"}): 0.97,
  frozenset({"research_report"}):                       0.70,
  frozenset({"kg"}):                                    0.65,
  frozenset({"sw_classification"}):                     0.40,
  frozenset({"sw_classification", "research_report"}):  0.65,
}
_DEFAULT_EVIDENCE_QUALITY = 0.50


def _exposure_score(c: UpstreamCandidate) -> float:
  """Map business_exposure_pct → 0..1. 50% exposure = max (saturate)."""
  if c.business_exposure_pct is None:
    # Fallback to legacy strength — preserves behavior when data missing.
    return float(c.relation_strength)
  return max(0.0, min(1.0, float(c.business_exposure_pct) / 0.5))


def _exclusivity_score(c: UpstreamCandidate) -> float:
  """Lower n_served = more exclusive. 1 industry → 1.0; 5 → 0.45; 10 → 0.27."""
  n_served = len(c.served_industries or [])
  if n_served <= 0:
    # No served_industries data → assume single-industry default (matches the
    # downstream_industry the candidate was discovered for).
    n_served = 1
  return 1.0 / (1.0 + 0.3 * (n_served - 1))


def _evidence_quality(c: UpstreamCandidate) -> float:
  sources = frozenset(c.discovered_from or [])
  return _EVIDENCE_QUALITY.get(sources, _DEFAULT_EVIDENCE_QUALITY)


def compute_quantitative_strength(c: UpstreamCandidate) -> tuple[float, dict[str, float]]:
  """Return (quantitative_strength, breakdown dict)."""
  exp = _exposure_score(c)
  excl = _exclusivity_score(c)
  ev = _evidence_quality(c)
  quant = 0.40 * exp + 0.30 * excl + 0.30 * ev
  quant = max(0.0, min(1.0, quant))
  return quant, {
    "exposure": exp,
    "exclusivity": excl,
    "evidence_quality": ev,
    "quantitative": quant,
  }


def _saturate(score: float, low: float = 0.15, high: float = 0.85) -> float:
  """Saturation mirrors Stage 1's `_saturate` so regime semantics align."""
  if score <= low:
    return 0.0
  if score >= high:
    return 1.0
  return (score - low) / (high - low)


def resolve_blend_weight(
  base: float, bull: float, bear: float, regime_score: float | None,
) -> tuple[float, str]:
  """Regime-aware blend weight via 3-anchor linear interpolation.

  Anchors:
    saturated_score = 0.0 (bear)    → ``bear``
    saturated_score = 0.5 (neutral) → ``base``
    saturated_score = 1.0 (bull)    → ``bull``

  Rationale (from 2024 H2 + 2026 H1 ablations):
    - Bull / trending markets reward BREADTH → low blend (legacy cross_validate
      keeps more candidates equally valid).
    - Bear / range-bound / sharp-rebound markets reward CONCENTRATION on
      validated focused upstreams → high blend (quantitative ranks dominate).
  """
  if regime_score is None:
    return base, "neutral"
  s = _saturate(float(regime_score))
  if s <= 0.5:
    t = s * 2.0                          # 0=bear, 1=neutral
    blend = (1.0 - t) * bear + t * base
  else:
    t = (s - 0.5) * 2.0                  # 0=neutral, 1=bull
    blend = (1.0 - t) * base + t * bull
  label = "bull" if regime_score >= 0.75 else ("bear" if regime_score <= 0.25 else "neutral")
  return max(0.0, min(1.0, blend)), label


def apply_quantitative_strength(
  candidates: list[UpstreamCandidate],
  *,
  regime_score: float | None = None,
) -> None:
  """In-place blend ``relation_strength`` with quantitative components.

  When ``regime_score`` is provided AND ``regime_aware.enabled = true``, the
  effective ``blend_weight`` is interpolated between bull/neutral/bear anchors
  defined in ``stage2.yaml::quantitative_strength.regime_aware``.
  """
  cfg = get_stage_config("stage2").get("quantitative_strength", {}) or {}
  if not cfg.get("enabled", True):
    return
  base_blend = float(cfg.get("blend_weight", 0.5))
  base_blend = max(0.0, min(1.0, base_blend))

  ra_cfg = cfg.get("regime_aware", {}) or {}
  if ra_cfg.get("enabled", False) and regime_score is not None:
    bull_blend = float(ra_cfg.get("bull_blend", 0.25))
    bear_blend = float(ra_cfg.get("bear_blend", 0.65))
    blend, label = resolve_blend_weight(base_blend, bull_blend, bear_blend, regime_score)
  else:
    blend, label = base_blend, "neutral"

  if blend <= 0.0:
    return

  n_shifted = 0
  total_legacy = 0.0
  total_quant = 0.0
  for c in candidates:
    legacy = float(c.relation_strength)
    quant, _ = compute_quantitative_strength(c)
    new = (1.0 - blend) * legacy + blend * quant
    if abs(new - legacy) > 0.001:
      n_shifted += 1
    total_legacy += legacy
    total_quant += quant
    c.relation_strength = max(0.0, min(1.0, new))

  if candidates:
    avg_legacy = total_legacy / len(candidates)
    avg_quant = total_quant / len(candidates)
    regime_tag = (
      f"regime={label} score={regime_score:.2f}"
      if regime_score is not None else "regime=off"
    )
    logger.info(
      f"quantitative-strength: {n_shifted}/{len(candidates)} shifted "
      f"(blend={blend:.2f}, {regime_tag}, "
      f"avg legacy={avg_legacy:.3f}, avg quant={avg_quant:.3f})"
    )
