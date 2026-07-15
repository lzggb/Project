"""Technical risk: Beta + volatility + MaxDD + VaR.

Lower beta/vol/MaxDD/VaR → higher score (less risky from market-risk lens).
"""

from __future__ import annotations

import numpy as np

from growthstock.config import get_stage_config
from growthstock.schemas import DimensionScore
from growthstock.stages.stage4_risk.data_prep import RiskBundle


def _beta(returns: np.ndarray, bench: np.ndarray) -> float:
  if returns.size < 30 or bench.size < 30 or float(np.var(bench)) < 1e-9:
    return 1.0
  # Stock may have shorter history (recent IPO) than the benchmark. Align
  # both series to the most-recent N overlapping points before covariance,
  # otherwise np.cov raises a shape-mismatch ValueError.
  n = min(returns.size, bench.size)
  if n < 30:
    return 1.0
  r = returns[-n:]
  b = bench[-n:]
  cov = float(np.cov(r, b, bias=True)[0, 1])
  var = float(np.var(b))
  return cov / var


def _max_drawdown(returns: np.ndarray) -> float:
  if returns.size == 0:
    return 0.0
  prices = np.cumprod(1 + returns)
  peak = np.maximum.accumulate(prices)
  drawdown = (prices - peak) / peak
  return float(abs(drawdown.min()))


def _value_at_risk(returns: np.ndarray, q: float = 0.05) -> float:
  if returns.size == 0:
    return 0.0
  return float(abs(np.quantile(returns, q)))


def compute_technical_risk(b: RiskBundle) -> tuple[DimensionScore, dict]:
  cfg = get_stage_config("stage4")["market_risk"]
  window = int(cfg.get("window_days", 252))

  rets = np.asarray(b.price_returns_252d)[-window:]
  bench = np.asarray(b.benchmark_returns_252d)[-window:]

  beta = _beta(rets, bench)
  vol_annual = float(np.std(rets) * np.sqrt(252)) if rets.size else 0.0
  mdd = _max_drawdown(rets)
  var = _value_at_risk(rets, q=0.05)

  beta_score = float(max(0.0, 1.0 - abs(beta - 1.0) * 0.4))      # |β−1|=0 → 1.0
  vol_score = float(max(0.0, 1.0 - vol_annual / 1.0))            # 100% vol → 0
  mdd_score = float(max(0.0, 1.0 - mdd / 0.6))                   # 60% drawdown → 0
  var_score = float(max(0.0, 1.0 - var / 0.10))                  # 10% daily → 0

  score = 0.30 * beta_score + 0.30 * vol_score + 0.25 * mdd_score + 0.15 * var_score

  raw_metrics = {
    "beta_252d": float(beta),
    "vol_252d": float(vol_annual),
    "max_drawdown_252d": float(mdd),
    "var_95_1d": float(var),
  }
  return (
    DimensionScore(
      dimension="technical",
      score=float(max(0.0, min(1.0, score))),
      breakdown={
        "beta_score": beta_score,
        "vol_score": vol_score,
        "mdd_score": mdd_score,
        "var_score": var_score,
      },
      data_completeness=b.data_completeness,
    ),
    raw_metrics,
  )
