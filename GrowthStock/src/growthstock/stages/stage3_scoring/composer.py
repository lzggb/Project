"""Score composition + multi-segment aggregation + segment-median fallback."""

from __future__ import annotations

from collections import defaultdict
from statistics import median

from growthstock.config import get_stage_config
from growthstock.schemas import FactorScoreDetail


def fuse_with_qualitative_moat(
  quant_moat: FactorScoreDetail, qual_score: float,
) -> FactorScoreDetail:
  """Combine quant moat (0-1) with LLM qualitative moat (0-1) using fixed weight."""
  cfg = get_stage_config("stage3")["llm_moat_augmentation"]
  w_qual = float(cfg.get("weight_against_quant_moat", 0.30))
  combined = (1 - w_qual) * quant_moat.score + w_qual * qual_score
  new_breakdown = dict(quant_moat.breakdown)
  new_breakdown["qualitative_score"] = float(qual_score)
  new_breakdown["fused_weight_qual"] = w_qual
  return FactorScoreDetail(
    score=float(min(1.0, max(0.0, combined))),
    breakdown=new_breakdown,
    data_completeness=quant_moat.data_completeness,
  )


def composite_score(
  factors: dict[str, FactorScoreDetail],
  weights: dict[str, float],
) -> float:
  """Weighted sum of factor scores → 0-100."""
  total_weight = sum(weights.values()) or 1.0
  s = sum(weights[k] * factors[k].score for k in weights if k in factors)
  return float(min(100.0, max(0.0, s / total_weight * 100.0)))


def compute_confidence(
  factors: dict[str, FactorScoreDetail], stage2_confidence: float,
) -> float:
  """Combined confidence: avg(factor completeness) × stage2 confidence."""
  if not factors:
    return 0.0
  avg_complete = sum(f.data_completeness for f in factors.values()) / len(factors)
  return float(min(1.0, avg_complete * 0.5 + stage2_confidence * 0.5))


def apply_segment_median_fallback(
  scored: list[tuple[str, dict[str, FactorScoreDetail]]],
) -> list[tuple[str, dict[str, FactorScoreDetail]]]:
  """For low-completeness factors, substitute with segment-peer median.

  `scored` items: (segment_key, factor_dict)
  """
  cfg = get_stage_config("stage3")["missing_data"]
  if not cfg.get("use_segment_median", True):
    return scored
  min_peers = int(cfg.get("min_peers_for_median", 3))
  fallback_default = float(cfg.get("global_fallback_score", 0.40))

  by_segment: dict[str, list[dict[str, FactorScoreDetail]]] = defaultdict(list)
  for seg_key, factor_dict in scored:
    by_segment[seg_key].append(factor_dict)

  # compute medians per (segment, factor_name)
  segment_medians: dict[str, dict[str, float]] = {}
  for seg, items in by_segment.items():
    if len(items) < min_peers:
      continue
    medians: dict[str, float] = {}
    for fname in items[0].keys():
      values = [it[fname].score for it in items if it[fname].data_completeness >= 0.6]
      if values:
        medians[fname] = median(values)
    segment_medians[seg] = medians

  patched: list[tuple[str, dict[str, FactorScoreDetail]]] = []
  for seg_key, factor_dict in scored:
    new_dict: dict[str, FactorScoreDetail] = {}
    for fname, fd in factor_dict.items():
      if fd.data_completeness < 0.5:
        med = segment_medians.get(seg_key, {}).get(fname, fallback_default)
        new_dict[fname] = FactorScoreDetail(
          score=med,
          breakdown={**fd.breakdown, "fallback_used": True, "median_score": med},
          data_completeness=max(0.5, fd.data_completeness),
        )
      else:
        new_dict[fname] = fd
    patched.append((seg_key, new_dict))
  return patched
