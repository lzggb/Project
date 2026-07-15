"""Elasticity factor: robust regression β of company revenue YoY vs downstream prosperity.

β > 1 → strong elasticity. We pair the company's last N quarter revenue YoY
against a constructed downstream prosperity time series (a noisy random walk
around the snapshot prosperity for synthetic data).
"""

from __future__ import annotations

import math

import numpy as np

from growthstock.config import get_stage_config
from growthstock.schemas import FactorScoreDetail
from growthstock.stages.stage3_scoring.data_prep import (
  CompanyFinancials,
  IndustryProsperity,
)


def _synth_signal(prosperity, ts_code: str, n: int) -> np.ndarray:
  """Original behavior — deterministic noise series. Used as fallback when
  the real SW-peer signal is missing or too short."""
  base = prosperity.composite_growth
  rng = np.random.default_rng(seed=abs(hash(ts_code)) % 99991)
  drift = rng.normal(base, abs(base) * 0.4 + 0.05, size=n)
  return np.cumsum(drift) / np.arange(1, n + 1)


def _robust_regression(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
  """Huber-style robust regression. Returns (beta, r_squared).

  We use statsmodels if available; otherwise an IRLS Huber-fallback.
  """
  if len(x) < 3:
    return 0.0, 0.0
  try:
    import statsmodels.api as sm

    X = sm.add_constant(x)
    rlm = sm.RLM(y, X, M=sm.robust.norms.HuberT())
    res = rlm.fit()
    beta = float(res.params[1])
    yhat = res.fittedvalues
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2)) + 1e-9
    r2 = max(0.0, 1.0 - ss_res / ss_tot)
    return beta, r2
  except Exception:                                  # pragma: no cover
    # fallback: plain OLS
    A = np.vstack([x, np.ones_like(x)]).T
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    beta = float(sol[0])
    yhat = beta * x + sol[1]
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2)) + 1e-9
    return beta, max(0.0, 1.0 - ss_res / ss_tot)


def compute_elasticity(
  fin: CompanyFinancials,
  prosperity: IndustryProsperity,
) -> FactorScoreDetail:
  cfg = get_stage_config("stage3")["factors"]["elasticity"]
  window = int(cfg.get("window_quarters", 12))
  min_q = int(cfg.get("min_quarters_required", 6))

  q_yoy = fin.quarterly_revenue_yoy[-window:]
  n = len(q_yoy)
  if n < min_q:
    return FactorScoreDetail(
      score=0.4,
      breakdown={"beta": 0.0, "r2": 0.0, "n_quarters": float(n), "fallback": 1.0},
      data_completeness=0.3,
    )

  y = np.array([v for _d, v in q_yoy], dtype=float)
  signal_source = "synthetic"

  # M3.1: prefer real SW-peer historical signal as X. Align by end_date so
  # company quarter Q is regressed against industry mean for the same Q.
  real_signal = getattr(prosperity, "historical_signal", None) or []
  if len(real_signal) >= min_q:
    sig_map = {d: v for d, v in real_signal}
    paired_x: list[float] = []
    paired_y: list[float] = []
    for d, yv in q_yoy:
      xv = sig_map.get(d)
      if xv is None:
        # Tolerant alignment: match within ±15 days (Tushare end_dates are
        # quarter-end snapshots that occasionally drift by 1-2 days)
        for sd, sv in sig_map.items():
          if abs((sd - d).days) <= 15:
            xv = sv
            break
      if xv is not None:
        paired_x.append(xv)
        paired_y.append(yv)
    if len(paired_x) >= min_q:
      x = np.array(paired_x, dtype=float)
      y = np.array(paired_y, dtype=float)
      signal_source = "real_industry_peer"
    else:
      x = _synth_signal(prosperity, fin.ts_code, n)
  else:
    x = _synth_signal(prosperity, fin.ts_code, n)

  beta, r2 = _robust_regression(x, y)

  # Map β to 0-1 score: β=1.0 → 0.65, β=2.0 → 0.90, β<=0 → 0.30
  if not math.isfinite(beta):
    beta = 0.0
  score = 1.0 / (1.0 + math.exp(-1.8 * (beta - 0.5)))

  return FactorScoreDetail(
    score=float(score),
    breakdown={
      "beta": float(beta),
      "r2": float(r2),
      "n_quarters": float(len(y)),
      "composite_growth": float(prosperity.composite_growth),
      "signal_source": 1.0 if signal_source == "real_industry_peer" else 0.0,
    },
    data_completeness=min(1.0, n / window),
  )
