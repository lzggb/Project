"""Industry → weight profile router.

Reads configs/stage3.yaml `weight_profiles` and picks the best-matching
profile by industry name. Falls back to `default` when unmapped.
"""

from __future__ import annotations

from functools import lru_cache

from growthstock.config import get_stage_config


@lru_cache(maxsize=1)
def _industry_to_profile() -> dict[str, str]:
  cfg = get_stage_config("stage3")["weight_profiles"]
  out: dict[str, str] = {}
  for name, profile in cfg.items():
    for ind in profile.get("industries") or []:
      out[ind] = name
  return out


def select_profile(industry: str) -> tuple[str, dict[str, float]]:
  """Return (profile_name, weights_dict). Falls back to default.

  P1.2 — when configs/stage3.yaml `dynamic_weights.enabled = true` AND the
  IC history has ≥ N samples, apply Bayesian update so factors with strong
  recent IC get more weight. Otherwise return the static yaml weights.
  """
  cfg = get_stage_config("stage3")["weight_profiles"]
  name = _industry_to_profile().get(industry, "default")
  weights = dict(cfg[name]["weights"])

  dyn_cfg = get_stage_config("stage3").get("dynamic_weights") or {}
  if not dyn_cfg.get("enabled", False):
    return name, weights
  min_samples = int(dyn_cfg.get("min_samples", 3))
  lookback = int(dyn_cfg.get("lookback_periods", 6))
  horizon = int(dyn_cfg.get("horizon_days", 90))
  prior_w = float(dyn_cfg.get("prior_weight", 0.65))
  ic_scale = float(dyn_cfg.get("ic_scale", 4.0))

  try:
    from growthstock.tools.factor_ic_tracker import (
      bayesian_weight_update, load_recent_ic_summary,
    )
    summary = load_recent_ic_summary(
      lookback_periods=lookback, horizon_days=horizon,
    )
    if not summary:
      return name, weights
    eligible = all(
      summary.get(f, {}).get("n_samples", 0) >= min_samples for f in weights.keys()
    )
    if not eligible:
      return name, weights
    weights = bayesian_weight_update(
      weights, summary, prior_weight=prior_w, ic_scale=ic_scale,
    )
  except Exception:
    pass
  return name, weights
