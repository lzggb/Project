"""Five risk dimensions — each emits a DimensionScore + structured details."""

from growthstock.stages.stage4_risk.dimensions.financial_health import (
  compute_financial_health,
)
from growthstock.stages.stage4_risk.dimensions.liquidity import compute_liquidity
from growthstock.stages.stage4_risk.dimensions.tail_risk import compute_tail_risk
from growthstock.stages.stage4_risk.dimensions.technical_risk import (
  compute_technical_risk,
)
from growthstock.stages.stage4_risk.dimensions.valuation_safety import (
  compute_valuation_safety,
)


DIMENSION_REGISTRY = {
  "financial": compute_financial_health,
  "valuation": compute_valuation_safety,
  "liquidity": compute_liquidity,
  "tail_risk": compute_tail_risk,
  "technical": compute_technical_risk,
}


__all__ = ["DIMENSION_REGISTRY"]
