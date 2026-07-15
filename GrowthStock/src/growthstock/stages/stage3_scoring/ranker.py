"""Dual-rank ranker: per-industry Top-N + global Top-N (decision 8C)."""

from __future__ import annotations

from collections import defaultdict

from growthstock.config import get_stage_config
from growthstock.schemas import ScoredUpstream


def rank_dual(scored: list[ScoredUpstream]) -> list[ScoredUpstream]:
  """Assign `rank_in_industry` and `rank_global` in-place. Returns same list."""
  cfg = get_stage_config("stage3")["output"]
  min_conf = float(cfg.get("min_confidence", 0.45))
  min_score = float(cfg.get("min_total_score", 30.0))

  # Filter
  surviving = [
    s for s in scored
    if s.confidence >= min_conf and s.total_score >= min_score
  ]

  # Industry ranks
  by_industry: dict[str, list[ScoredUpstream]] = defaultdict(list)
  for s in surviving:
    by_industry[s.downstream_industry].append(s)
  for items in by_industry.values():
    items.sort(key=lambda x: -x.total_score)
    for i, s in enumerate(items, 1):
      s.rank_in_industry = i

  # Global ranks
  surviving.sort(key=lambda x: -x.total_score)
  for i, s in enumerate(surviving, 1):
    s.rank_global = i

  # Attach rationale (depends on rank_in_industry being set)
  from growthstock.explain import scored_upstream_rationale
  for s in surviving:
    text, drivers = scored_upstream_rationale(s)
    s.rationale = text
    s.rationale_drivers = drivers

  return surviving


def top_per_industry(
  scored: list[ScoredUpstream], n: int | None = None,
) -> dict[str, list[ScoredUpstream]]:
  cfg = get_stage_config("stage3")["output"]
  n = n or int(cfg.get("top_n_per_industry", 5))
  by_industry: dict[str, list[ScoredUpstream]] = defaultdict(list)
  for s in scored:
    if s.rank_in_industry and s.rank_in_industry <= n:
      by_industry[s.downstream_industry].append(s)
  for items in by_industry.values():
    items.sort(key=lambda x: x.rank_in_industry)
  return by_industry


def top_global(scored: list[ScoredUpstream], n: int | None = None) -> list[ScoredUpstream]:
  cfg = get_stage_config("stage3")["output"]
  n = n or int(cfg.get("top_n_global", 20))
  return sorted(
    [s for s in scored if s.rank_global > 0],
    key=lambda x: x.rank_global,
  )[:n]
