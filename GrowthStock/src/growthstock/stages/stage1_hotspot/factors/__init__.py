"""Factor library — each factor is a pure function (DataFrame in, DataFrame out)."""

from growthstock.stages.stage1_hotspot.factors.capital import compute_capital
from growthstock.stages.stage1_hotspot.factors.earnings import compute_earnings
from growthstock.stages.stage1_hotspot.factors.institution import compute_institution
from growthstock.stages.stage1_hotspot.factors.momentum import compute_momentum
from growthstock.stages.stage1_hotspot.factors.reversal import compute_reversal
from growthstock.stages.stage1_hotspot.factors.sentiment import compute_sentiment
from growthstock.stages.stage1_hotspot.factors.technical import compute_technical
from growthstock.stages.stage1_hotspot.factors.volprice import compute_volprice

FACTOR_REGISTRY = {
  "momentum": compute_momentum,
  "reversal": compute_reversal,
  "capital": compute_capital,
  "earnings": compute_earnings,
  "sentiment": compute_sentiment,
  "institution": compute_institution,
  "volprice": compute_volprice,
  "technical": compute_technical,
}

__all__ = ["FACTOR_REGISTRY"]
