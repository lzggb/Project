"""Health score synthesis (geometric mean for short-board sensitivity)."""

from __future__ import annotations

import math

from growthstock.config import get_stage_config
from growthstock.schemas import DimensionScore


def geometric_mean(dims: dict[str, DimensionScore], weights: dict[str, float]) -> float:
  """Weighted geometric mean across non-empty dimensions. Returns 0-1."""
  total_w = sum(weights.get(name, 0.0) for name in dims) or 1.0
  log_sum = 0.0
  for name, ds in dims.items():
    w = weights.get(name, 0.0) / total_w
    s = max(ds.score, 1e-3)        # avoid log(0)
    log_sum += w * math.log(s)
  return float(math.exp(log_sum))


def synthesize_health(
  dims: dict[str, DimensionScore], n_warnings: int = 0,
) -> float:
  """Returns health_score 0-100."""
  cfg = get_stage_config("stage4")["health_synthesis"]
  weights = cfg["weights"]
  discount = float(cfg.get("warning_discount", 0.05))

  method = cfg.get("method", "geometric_mean")
  if method == "geometric_mean":
    raw = geometric_mean(dims, weights)
  else:
    total_w = sum(weights.values()) or 1.0
    raw = sum(weights.get(n, 0.0) * d.score for n, d in dims.items()) / total_w

  # subtract warning discounts (multiplicative)
  raw *= max(0.10, 1.0 - discount * n_warnings)
  return float(min(100.0, max(0.0, raw * 100.0)))
