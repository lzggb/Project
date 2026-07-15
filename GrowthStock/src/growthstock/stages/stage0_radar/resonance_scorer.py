"""Multi-source resonance scoring — emerging industries from interpreted signals.

Industry score =
    Σ (strength × source_reliability × time_decay)
  + resonance_bonus_for_multi_source_combos
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date

from growthstock.config import get_stage_config
from growthstock.schemas import EmergingIndustry
from growthstock.schemas.signal import InterpretedSignal, SignalSource
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import exp_time_decay, to_date


SOURCE_RELIABILITY: dict[str, float] = {
  SignalSource.POLICY.value: 0.85,
  SignalSource.RESEARCH_VISIT.value: 0.70,
  SignalSource.OVERSEAS.value: 0.65,
  SignalSource.TENDER.value: 0.75,
  SignalSource.CUSTOMS.value: 0.75,
  SignalSource.HIRING.value: 0.65,
  SignalSource.PATENT.value: 0.55,
  SignalSource.SOCIAL.value: 0.45,
  SignalSource.CAPITAL.value: 0.70,
}


def _resonance_bonus(source_types: set[str], combos: dict[str, float]) -> float:
  bonus = 0.0
  if {"policy", "capital", "tender"}.issubset(source_types):
    bonus = max(bonus, combos.get("policy_capital_industry", 1.5))
  if {"policy", "research_visit"}.issubset(source_types):
    bonus = max(bonus, combos.get("policy_research", 1.3))
  if {"overseas", "capital"}.issubset(source_types):
    bonus = max(bonus, combos.get("overseas_capital", 1.2))
  return bonus


def _independence_discounts(
  items: list[tuple[InterpretedSignal, float, float]],
  echo_pairs: set[frozenset[str]],
  window_days: int,
  discount: float,
) -> list[float]:
  """For each item, return a multiplier <1.0 when it echoes an earlier signal.

  Echo definition: same industry bucket, source pair belongs to ``echo_pairs``,
  and the later signal's ``as_of_date`` falls within ``window_days`` after the
  earlier one. The earlier signal is kept at full weight (it's the source of
  novelty); subsequent echoes are discounted.
  """
  if not echo_pairs or window_days <= 0:
    return [1.0] * len(items)

  ordered = sorted(enumerate(items), key=lambda x: x[1][0].as_of_date)
  multipliers = [1.0] * len(items)
  for j_pos in range(1, len(ordered)):
    j_idx, (sig_j, _, _) = ordered[j_pos]
    for k_pos in range(j_pos):
      k_idx, (sig_k, _, _) = ordered[k_pos]
      delta = (sig_j.as_of_date - sig_k.as_of_date).days
      if delta > window_days:
        continue
      pair = frozenset((sig_j.source.value, sig_k.source.value))
      if pair in echo_pairs:
        multipliers[j_idx] = min(multipliers[j_idx], discount)
        break                                          # one discount is enough
  return multipliers


def score_emerging_industries(
  interpreted: list[InterpretedSignal],
  *,
  as_of: str | date,
) -> list[EmergingIndustry]:
  cfg = get_stage_config("stage0")
  res_cfg = cfg["resonance"]
  min_sources = int(res_cfg.get("min_sources_required", 2))
  half_life = float(res_cfg.get("time_decay_half_life_days", 30))
  combos = dict(res_cfg.get("source_combo_bonus", {}))
  min_conf = float(cfg["output"].get("min_confidence", 0.5))
  min_resonance = float(cfg["output"].get("min_resonance_score", 0.0))
  top_n = int(cfg["output"].get("top_n_emerging_industries", 8))
  as_of_d = to_date(as_of)

  ind_cfg = res_cfg.get("independence_check", {}) or {}
  ind_enabled = bool(ind_cfg.get("enabled", True))
  ind_window = int(ind_cfg.get("window_days", 7))
  ind_discount = float(ind_cfg.get("discount_factor", 0.7))
  ind_pairs = frozenset(
    frozenset(pair) for pair in (ind_cfg.get("echo_pairs", []) or [])
  )

  # bucket signals per industry across first/second order
  buckets: dict[str, list[tuple[InterpretedSignal, float, float]]] = defaultdict(list)
  for sig in interpreted:
    if sig.confidence < min_conf:
      continue
    for imp in sig.first_order:
      buckets[imp.industry].append((sig, imp.strength, imp.lag_months))
    for imp in sig.second_order:
      buckets[imp.industry].append((sig, imp.strength * 0.5, imp.lag_months))

  results: list[EmergingIndustry] = []
  total_discounted = 0
  for industry, items in buckets.items():
    sources = {it[0].source.value for it in items}
    if len(sources) < min_sources:
      continue

    multipliers = (
      _independence_discounts(items, ind_pairs, ind_window, ind_discount)
      if ind_enabled else [1.0] * len(items)
    )

    base = 0.0
    for i, (sig, strength, _lag) in enumerate(items):
      rel = SOURCE_RELIABILITY.get(sig.source.value, 0.5)
      decay = exp_time_decay(sig.as_of_date, as_of_d, half_life)
      base += strength * rel * decay * multipliers[i]
      if multipliers[i] < 1.0:
        total_discounted += 1

    bonus = _resonance_bonus(sources, combos)
    total = base + bonus

    near, mid, long = [], [], []
    for sig, _s, lag in items:
      if lag <= 3:
        near.append(sig)
      elif lag <= 12:
        mid.append(sig)
      else:
        long.append(sig)

    analogs = sorted({sig.historical_analog for sig, _, _ in items if sig.historical_analog})
    avg_conf = sum(sig.confidence for sig, _, _ in items) / len(items)

    thesis_parts = [sig.summary for sig, _, _ in sorted(
      items, key=lambda x: -x[0].confidence
    )[:2]]
    thesis = " || ".join(thesis_parts)

    results.append(EmergingIndustry(
      industry=industry,
      resonance_score=float(total),
      near_term_signals=list({s.signal_id: s for s in near}.values()),
      mid_term_signals=list({s.signal_id: s for s in mid}.values()),
      long_term_signals=list({s.signal_id: s for s in long}.values()),
      signal_source_counts={src: sum(1 for it in items if it[0].source.value == src)
                            for src in sources},
      historical_analogs=list(analogs),
      thesis=thesis[:200],
      confidence=avg_conf,
    ))

  results.sort(key=lambda x: -x.resonance_score)
  before_floor = len(results)
  results = [r for r in results if r.resonance_score >= min_resonance]
  # Attach rationale for each emerging industry
  from growthstock.explain import emerging_industry_rationale
  for ei in results:
    text, drivers = emerging_industry_rationale(ei)
    ei.rationale = text
    ei.rationale_drivers = drivers
  logger.info(
    f"resonance: {before_floor} pass {min_sources}-source bar → "
    f"{len(results)} survive resonance≥{min_resonance} → top_n={top_n}"
    + (f" | echo-discount applied to {total_discounted} signal(s)"
       if total_discounted else "")
  )
  return results[:top_n]
