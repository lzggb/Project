"""Composite scoring: Stage3 × α + health × (1-α) + rotation × β.

S4.P0.4.2 — adds regime-aware β and a health-rotation interaction gate.
"""

from __future__ import annotations

from growthstock.config import get_stage_config
from growthstock.schemas import FinalPick


def _regime_aware_rotation_weight(
  base_weight: float, regime_score: float, cfg: dict,
) -> float:
  """Scale rotation_weight by market regime — laggard catch-up trades fire
  best in bull continuations and worst in bears.

  bull   (regime ≥ 0.7): full weight
  neutral (0.3 – 0.7):    half weight
  bear   (< 0.3):         quarter weight (very conservative)

  Avoids "rotation bonus dragged 2024H2 returns down by chasing falling
  knives in flat market" — observed in baseline backtest evaluation.
  """
  bull_thr = float(cfg.get("bull_threshold", 0.70))
  bear_thr = float(cfg.get("bear_threshold", 0.30))
  bull_mult = float(cfg.get("bull_multiplier", 1.0))
  neutral_mult = float(cfg.get("neutral_multiplier", 0.5))
  bear_mult = float(cfg.get("bear_multiplier", 0.20))
  if regime_score >= bull_thr:
    return base_weight * bull_mult
  if regime_score <= bear_thr:
    return base_weight * bear_mult
  return base_weight * neutral_mult


def _health_rotation_gate(pick: FinalPick, cfg: dict) -> float:
  """If a candidate scores high on rotation but its health is shaky,
  halve the rotation bonus. We don't want to overweight a 'cheap, lagging,
  recovering' name whose financials are weak — that's catching falling
  knives with a smile.
  """
  min_health = float(cfg.get("min_health_for_full_bonus", 60.0))
  weak_floor = float(cfg.get("weak_health_multiplier", 0.5))
  if pick.rotation_score < 0.65:
    return 1.0
  if pick.health_score >= min_health:
    return 1.0
  return weak_floor


def _stage3_quality_gate(
  pick: FinalPick, median_stage3: float, cfg: dict,
) -> float:
  """S4.P0.4.3 — rotation bonus must not rescue weak-fundamentals names.

  The 2024H2 backtest showed `rotation_score ≥ 0.65` cohort still ran
  −5.92% behind benchmark. Diagnosis: rotation pulled mid-quality picks
  (stage3 below median) into top portfolio slots — exactly the names the
  Stage 3 ranker was trying to deprioritise.

  Gate ratio = pick.stage3 / median_stage3:
    ≥ 1.05 → full rotation_bonus (top-half names: deserve the boost)
    1.00 → 1.05 → linear ramp
    0.90 → 1.00 → 50%-100% (below median: bonus halved)
    < 0.90 → 25% (well below median: rotation can't save you)

  Gate only fires for rotation_score ≥ 0.40 so low-rotation picks are
  unaffected — their composite is already dominated by stage3 + health.
  """
  if pick.rotation_score < 0.40:
    return 1.0
  if median_stage3 <= 0:
    return 1.0
  ratio = pick.stage3_total_score / median_stage3
  floor = float(cfg.get("weak_quality_floor", 0.60))
  mid_floor = float(cfg.get("mid_quality_floor", 0.80))
  if ratio >= 1.05:
    return 1.0
  if ratio >= 1.00:
    return 1.0                                  # at median: full credit
  if ratio >= 0.90:
    return mid_floor + (ratio - 0.90) * (1.0 - mid_floor) / 0.10
  return floor


def _median(values: list[float]) -> float:
  if not values:
    return 0.0
  s = sorted(values)
  n = len(s)
  if n % 2 == 1:
    return s[n // 2]
  return (s[n // 2 - 1] + s[n // 2]) / 2.0


def _rotation_percentile_map(picks: list[FinalPick]) -> dict[str, float]:
  """Cross-sectional percentile of each pick's rotation_score within the
  current pool. Returns ts_code → percentile in [0, 1].

  Picks with rotation_score == 0 are excluded from the rank pool but
  receive percentile 0.0.
  """
  scored = [(p.ts_code, p.rotation_score) for p in picks if p.rotation_score > 0]
  if len(scored) < 5:
    return {p.ts_code: 1.0 for p in picks}              # too thin to rank
  sorted_scores = sorted([s for _, s in scored])
  out: dict[str, float] = {}
  for p in picks:
    if p.rotation_score <= 0:
      out[p.ts_code] = 0.0
      continue
    rank = sum(1 for s in sorted_scores if s <= p.rotation_score)
    out[p.ts_code] = rank / len(sorted_scores)
  return out


def _rotation_relative_gate(
  pick: FinalPick, percentile_map: dict[str, float], cfg: dict,
) -> float:
  """S4.P0.4.5 — rotation_score is meaningful only in context.

  A rotation_score of 0.65 in a period where the cohort medians 0.10
  is genuinely high; the same 0.65 in a period medians 0.70 is just
  noise. The relative gate dampens bonus when a pick's percentile is
  low even though its absolute score crosses 0.65.

  Behaviour:
    percentile ≥ min_percentile (default 0.60): no damping (×1.0)
    below: linear damp down to `min_multiplier` (default 0.40)
    rotation_score < 0.40 absolute: gate bypassed (already low)
  """
  if pick.rotation_score < 0.40:
    return 1.0
  pct = percentile_map.get(pick.ts_code, 0.5)
  target = float(cfg.get("min_percentile", 0.60))
  floor = float(cfg.get("min_multiplier", 0.40))
  if pct >= target:
    return 1.0
  if target <= 0:
    return 1.0
  ratio = pct / target
  return max(floor, ratio)


def composite_rank(
  picks: list[FinalPick], *, regime_score: float = 1.0,
) -> list[FinalPick]:
  """Compute composite_score in-place, sort desc, return same list.

  composite = stage3_total × α + health × (1-α) + rotation_bonus × β_eff

    β_eff = base_β × regime_multiplier × health_rotation_gate

  - regime_multiplier scales β by market state (bull/neutral/bear).
  - health_rotation_gate halves the rotation bonus when picks are high-
    rotation but low-health — avoids upweighting fragile catch-up plays.
  """
  cfg = get_stage_config("stage4")["composite"]
  s3_w = float(cfg.get("stage3_weight", 0.6))
  h_w = float(cfg.get("health_weight", 0.4))
  base_rot_w = float(cfg.get("rotation_weight", 0.10))
  base_cont_w = float(cfg.get("continuation_weight", 0.07))
  regime_cfg = cfg.get("rotation_regime_scaling", {}) or {}
  cont_regime_cfg = cfg.get("continuation_regime_scaling", {}) or {}
  hr_cfg = cfg.get("health_rotation_gate", {}) or {}
  s3q_cfg = cfg.get("stage3_quality_gate", {}) or {}
  rel_cfg = cfg.get("rotation_relative_gate", {}) or {}

  rot_w_after_regime = _regime_aware_rotation_weight(base_rot_w, regime_score, regime_cfg)
  # S4.P0.4.7 — continuation is even more regime-sensitive than rotation:
  # 2023-2024 backtest showed +0.65 cohort lost 18% over fwd-60d in bear
  # periods (leaders rolling over). Default bear multiplier is 0 (disable).
  cont_w = _regime_aware_rotation_weight(base_cont_w, regime_score, cont_regime_cfg)

  # Median stage3 score across the pick pool — used by quality gate
  median_stage3 = _median([p.stage3_total_score for p in picks])
  # Cross-sectional rotation percentile — used by relative gate
  percentile_map = _rotation_percentile_map(picks)

  for p in picks:
    hr_gate = _health_rotation_gate(p, hr_cfg)
    s3q_gate = _stage3_quality_gate(p, median_stage3, s3q_cfg)
    rel_gate = _rotation_relative_gate(p, percentile_map, rel_cfg)
    rot_w_eff = rot_w_after_regime * hr_gate * s3q_gate * rel_gate
    cont_score = float(getattr(p, "continuation_score", 0.0) or 0.0)
    composite = (
      s3_w * p.stage3_total_score
      + h_w * p.health_score
      + rot_w_eff * (p.rotation_score * 100.0)
      + cont_w * (cont_score * 100.0)
    )
    avg_completeness = sum(d.data_completeness for d in p.dimensions.values()) / max(1, len(p.dimensions))
    warning_penalty = max(0.5, 1.0 - 0.05 * len(p.risk_flags.warnings))
    p.composite_score = float(composite)
    p.final_confidence = float(
      min(0.99, p.stage3_confidence * 0.5 + avg_completeness * 0.3 + warning_penalty * 0.2)
    )
    # surface the effective rotation weight in breakdown for audit
    if p.rotation_breakdown is not None:
      p.rotation_breakdown["effective_rotation_weight"] = float(rot_w_eff)
      p.rotation_breakdown["regime_score_at_compose"] = float(regime_score)
      p.rotation_breakdown["health_gate_mult"] = float(hr_gate)
      p.rotation_breakdown["stage3_quality_gate_mult"] = float(s3q_gate)
      p.rotation_breakdown["relative_gate_mult"] = float(rel_gate)
      p.rotation_breakdown["rotation_percentile"] = float(
        percentile_map.get(p.ts_code, 0.0)
      )

  picks.sort(key=lambda p: -p.composite_score)
  # Attach rule-based rationale; fallback for LLM thesis when missing.
  from growthstock.explain import final_pick_rationale
  for p in picks:
    text, drivers = final_pick_rationale(p)
    if not p.investment_thesis:
      p.investment_thesis = text
    if not p.key_catalysts:
      p.key_catalysts = drivers[:3]
  return picks
