"""Four-factor library for Stage 3 upstream scoring."""

from growthstock.stages.stage3_scoring.factors.elasticity import compute_elasticity
from growthstock.stages.stage3_scoring.factors.exposure import compute_exposure
from growthstock.stages.stage3_scoring.factors.growth import compute_growth
from growthstock.stages.stage3_scoring.factors.moat import compute_moat

FACTOR_REGISTRY = {
  "exposure": compute_exposure,
  "elasticity": compute_elasticity,
  "moat": compute_moat,
  "growth": compute_growth,
}

__all__ = ["FACTOR_REGISTRY"]
