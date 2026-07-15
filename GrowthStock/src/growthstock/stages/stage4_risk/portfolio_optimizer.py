"""Portfolio optimizer: three methods (equal / risk_parity / black_litterman).

Each produces a Portfolio object with weights, expected return/vol/sharpe,
industry distribution, and concentration HHI.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import minimize

from growthstock.config import get_stage_config
from growthstock.schemas import FinalPick, Portfolio
from growthstock.stages.stage4_risk.data_prep import RiskBundle
from growthstock.utils.logger import logger


def _covariance_matrix(bundles: list[RiskBundle]) -> np.ndarray:
  """Compute annualized covariance from 252d returns.

  Recent IPOs may have fewer than 252 days of history. We trim ALL series
  to the shortest overlapping window so np.vstack doesn't blow up. If the
  shortest series is too short to be useful (<30 days), we degrade to an
  identity covariance with a 20% vol assumption.
  """
  n = len(bundles)
  if n == 0:
    return np.zeros((0, 0))
  raw_series = [np.asarray(b.price_returns_252d, dtype=float) for b in bundles]
  if not raw_series:
    return np.eye(n) * 0.04
  min_len = min((s.size for s in raw_series), default=0)
  if min_len < 30:
    return np.eye(n) * 0.04          # 20% annualized vol assumption
  aligned = np.vstack([s[-min_len:] for s in raw_series])
  return np.cov(aligned) * 252.0


def _expected_returns(picks: list[FinalPick]) -> np.ndarray:
  """S4.P0.1 — Multi-source expected return fusion.

  Previously only composite_score drove BL views. Now we fuse 5 independent
  signals so the BL posterior reflects the full information advantage:

    - composite_score      (Stage 4 health-adjusted ranking)    weight 0.40
    - growth_score         (Stage 2 业务质量 + tender lift)         weight 0.20
    - multi_theme_bonus    (M4 通吃型卖铲人 0-15)                    weight 0.10
    - qualitative_moat     (Stage 3 LLM 7 维 0-1)                    weight 0.15
    - elasticity_score     (Stage 3 M3.1 真实 Huber β 转分 0-1)       weight 0.15

  Each component is independently min-max normalized across the pick pool
  to prevent any single signal from dominating the fusion.
  """
  if not picks:
    return np.zeros(0)
  n = len(picks)

  def _norm(values: list[float]) -> np.ndarray:
    arr = np.array(values, dtype=float)
    rng = arr.max() - arr.min() + 1e-9
    return (arr - arr.min()) / rng

  comp = _norm([p.composite_score for p in picks])
  grow = _norm([float(getattr(p, "growth_score", 0.0) or 0.0) for p in picks])
  mtb = _norm([float(getattr(p, "multi_theme_bonus", 0.0) or 0.0) for p in picks])
  qm = _norm([float(getattr(p, "qualitative_moat_score", 0.0) or 0.0) for p in picks])
  el = _norm([float(getattr(p, "elasticity_score", 0.0) or 0.0) for p in picks])

  cfg = get_stage_config("stage4").get("bl_views", {}) or {}
  w_comp = float(cfg.get("composite_weight", 0.40))
  w_grow = float(cfg.get("growth_weight", 0.20))
  w_mtb = float(cfg.get("multi_theme_weight", 0.10))
  w_qm = float(cfg.get("qualitative_weight", 0.15))
  w_el = float(cfg.get("elasticity_weight", 0.15))

  fused = w_comp * comp + w_grow * grow + w_mtb * mtb + w_qm * qm + w_el * el
  # Map fused 0-1 → 5%-30% annualized expected return
  return 0.05 + fused * 0.25


def _clip_weights(w: np.ndarray, lo: float, hi: float) -> np.ndarray:
  w = np.clip(w, lo, hi)
  return w / w.sum() if w.sum() > 0 else np.ones_like(w) / len(w)


def equal_weight(picks: list[FinalPick]) -> np.ndarray:
  cfg = get_stage_config("stage4")["portfolio"]
  lo, hi = float(cfg["min_position"]), float(cfg["max_position"])
  n = len(picks)
  return _clip_weights(np.ones(n) / n, lo, hi)


def risk_parity(picks: list[FinalPick], cov: np.ndarray) -> np.ndarray:
  """Approximate risk parity via inverse-variance weighting."""
  cfg = get_stage_config("stage4")["portfolio"]
  lo, hi = float(cfg["min_position"]), float(cfg["max_position"])
  vols = np.sqrt(np.diag(cov)) + 1e-6
  inv = 1.0 / vols
  w = inv / inv.sum()
  return _clip_weights(w, lo, hi)


def _industry_tilt_prior(
  picks: list[FinalPick], industry_tilt: dict[str, float] | None,
) -> np.ndarray:
  """S4.P0.3 — Build a per-pick prior weight vector reflecting industry views.

  industry_tilt: {industry: tilt}, where tilt in [-1, +1].
    -1 → strong under-weight (50% of equal-weight)
    +1 → strong over-weight (200% of equal-weight)
     0 → neutral (equal-weight)

  Returns normalized weight vector summing to 1.0.
  """
  n = len(picks)
  if not industry_tilt:
    return np.ones(n) / n
  multipliers = np.array([
    1.0 + 1.0 * float(industry_tilt.get(p.downstream_industry, 0.0))
    for p in picks
  ], dtype=float)
  multipliers = np.clip(multipliers, 0.5, 2.0)
  total = multipliers.sum() or 1.0
  return multipliers / total


def black_litterman(
  picks: list[FinalPick], cov: np.ndarray,
  market_caps: np.ndarray | None = None,
  industry_tilt: dict[str, float] | None = None,
) -> np.ndarray:
  """BL with views = composite scores; prior = equal-weighted market (caps proxy).

  S4.P0.3 — industry_tilt re-weights the prior to bake in macro/theme views
  (Stage 0 resonance highest emerging industries → over-weight).
  """
  cfg = get_stage_config("stage4")["portfolio"]
  bl_cfg = cfg.get("black_litterman", {})
  tau = float(bl_cfg.get("tau", 0.05))
  view_conf = float(bl_cfg.get("view_confidence", 0.5))
  risk_aversion = float(bl_cfg.get("risk_aversion", 2.5))
  lo, hi = float(cfg["min_position"]), float(cfg["max_position"])

  n = len(picks)
  if market_caps is None:
    if industry_tilt:
      w_market = _industry_tilt_prior(picks, industry_tilt)
    else:
      w_market = np.ones(n) / n
  else:
    w_market = market_caps / market_caps.sum()

  # Prior: implied equilibrium returns π = δ Σ w_market
  pi = risk_aversion * cov @ w_market

  # Views: each pick has a personal expected return P=I, Q=expected_returns
  Q = _expected_returns(picks)
  P = np.eye(n)
  # Omega: diagonal, uncertainty inversely proportional to view_conf
  omega = np.diag((1.0 - view_conf + 1e-6) * np.diag(cov))

  tau_cov = tau * cov
  try:
    middle = np.linalg.inv(np.linalg.inv(tau_cov) + P.T @ np.linalg.inv(omega) @ P)
    bl_returns = middle @ (np.linalg.inv(tau_cov) @ pi + P.T @ np.linalg.inv(omega) @ Q)
  except np.linalg.LinAlgError:
    logger.warning("BL inversion failed; falling back to inverse-vol")
    return risk_parity(picks, cov)

  # Mean-variance optimal weights with these returns
  def neg_utility(w):
    port_ret = float(w @ bl_returns)
    port_var = float(w @ cov @ w)
    return -(port_ret - 0.5 * risk_aversion * port_var)

  w0 = np.ones(n) / n
  bounds = [(lo, hi)] * n
  cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
  try:
    res = minimize(neg_utility, w0, method="SLSQP", bounds=bounds, constraints=cons)
    w = res.x if res.success else w0
  except Exception as exc:
    logger.warning(f"SLSQP failed: {exc}; falling back to equal")
    w = w0
  return _clip_weights(w, lo, hi)


def _industry_constraint_postprocess(
  picks: list[FinalPick], weights: np.ndarray, max_w: float,
) -> np.ndarray:
  """Cap per-industry weight; redistribute overflow proportionally."""
  by_industry: dict[str, list[int]] = defaultdict(list)
  for i, p in enumerate(picks):
    by_industry[p.downstream_industry].append(i)
  w = weights.copy()
  for _industry, idxs in by_industry.items():
    total = w[idxs].sum()
    if total > max_w:
      factor = max_w / total
      w[idxs] *= factor
  if w.sum() > 0:
    w /= w.sum()
  return w


def _portfolio_stats(
  weights: np.ndarray, picks: list[FinalPick], cov: np.ndarray,
) -> tuple[float, float, float]:
  exp_ret = float(weights @ _expected_returns(picks))
  exp_vol = float(np.sqrt(weights @ cov @ weights))
  rf = float(get_stage_config("stage4")["market_risk"].get("risk_free_annual", 0.025))
  sharpe = (exp_ret - rf) / (exp_vol + 1e-9)
  return exp_ret, exp_vol, float(sharpe)


def _industry_distribution(
  weights: np.ndarray, picks: list[FinalPick],
) -> dict[str, float]:
  dist: dict[str, float] = defaultdict(float)
  for w, p in zip(weights, picks, strict=False):
    dist[p.downstream_industry] += float(w)
  return dict(dist)


def _hhi(weights: np.ndarray) -> float:
  return float(np.sum(weights ** 2))


def _compute_cash_buffer(
  picks: list[FinalPick], cov: np.ndarray, *, regime_score: float = 1.0,
) -> float:
  """S4.P0.2 — Adaptive cash buffer based on aggregate portfolio risk signals.

  Returns target equity exposure ∈ [floor, 1.0]. Lower = more cash.

  S4.P0.4.8 — adds regime-aware override. The 2-year backtest revealed
  47% MaxDD in 2023 bear/sideways periods where existing health/vol
  signals weren't enough to trigger cash buffer fast enough. Market
  regime (price vs MA200) provides an upstream macro filter:
    bear regime (≤ 0.30) → forces equity_exposure ≤ regime_max_bear
    neutral regime (≤ 0.55) → caps at regime_max_neutral
    bull regime → no override (existing risk signals decide)

  Config keys (stage4.yaml cash_buffer):
    enabled, floor, base_exposure, health_threshold, vol_threshold,
    regime_bear_threshold, regime_neutral_threshold,
    regime_max_bear, regime_max_neutral
  """
  cfg = get_stage_config("stage4").get("cash_buffer", {}) or {}
  if not cfg.get("enabled", True):
    return 1.0
  floor = float(cfg.get("floor", 0.60))
  base = float(cfg.get("base_exposure", 1.0))
  health_threshold = float(cfg.get("health_threshold", 50.0))
  vol_threshold = float(cfg.get("vol_threshold", 0.40))

  if not picks:
    return base

  # Signal 1: portfolio-level health
  avg_health = float(np.mean([p.health_score for p in picks]))
  health_deficit = max(0.0, (health_threshold - avg_health) / health_threshold)

  # Signal 2: portfolio realized vol (equal-weighted approximation)
  if cov.size > 0:
    n = cov.shape[0]
    eq_w = np.ones(n) / n
    port_vol = float(np.sqrt(eq_w @ cov @ eq_w))
  else:
    port_vol = 0.20
  vol_deficit = max(0.0, (port_vol - vol_threshold) / vol_threshold)

  # Signal 3: warning density (technical_risk + tail_risk + valuation)
  warn_density_vals: list[float] = []
  for p in picks:
    warns = len(getattr(p.risk_flags, "warnings", []) or [])
    warn_density_vals.append(min(1.0, warns / 3.0))
  warn_density = float(np.mean(warn_density_vals)) if warn_density_vals else 0.0

  # Combine: each signal contributes up to 0.15 to cash buffer reduction
  reduction = (
    0.15 * health_deficit
    + 0.15 * vol_deficit
    + 0.10 * warn_density
  )
  exposure = base - reduction

  # S4.P0.4.8 — Regime macro override. Caps exposure when broad-market
  # regime is unfavourable, regardless of bottom-up health signals.
  bear_thr = float(cfg.get("regime_bear_threshold", 0.30))
  neutral_thr = float(cfg.get("regime_neutral_threshold", 0.55))
  regime_cap_bear = float(cfg.get("regime_max_bear", 0.50))
  regime_cap_neutral = float(cfg.get("regime_max_neutral", 0.75))
  if regime_score <= bear_thr:
    exposure = min(exposure, regime_cap_bear)
  elif regime_score <= neutral_thr:
    exposure = min(exposure, regime_cap_neutral)

  # S4.P0.4.9 — Per-pick drawdown brake. Each pick's own 60d return is
  # in the corresponding RiskBundle; aggregate the equal-weight portfolio
  # 60d return as a synthetic proxy for the strategy's recent drawdown.
  # When the strategy has been bleeding (proxy ≤ −10%), force tighter
  # cap regardless of regime. The 2-year backtest showed 5 consecutive
  # months of −5%+ losses in 2023 that no regime signal caught fast
  # enough — this DD brake reacts directly to the realised loss path.
  dd_brake_cap = float(cfg.get("drawdown_brake_cap", 0.60))
  dd_brake_threshold = float(cfg.get("drawdown_brake_threshold", -0.10))
  ret60_vals: list[float] = []
  for p in picks:
    # picks → bundle lookup happens upstream; we approximate by combining
    # pick.dimensions["technical"].breakdown["mdd_score"] which is 1-mdd.
    tech = (p.dimensions or {}).get("technical")
    if tech and tech.breakdown.get("mdd_score") is not None:
      # mdd_score = 1.0 - mdd/0.60; invert to get rough recent dd
      mdd_score = float(tech.breakdown["mdd_score"])
      est_dd = (1.0 - mdd_score) * 0.60                   # invert
      ret60_vals.append(-est_dd)                          # negative = loss
  if ret60_vals:
    avg_recent = float(np.mean(ret60_vals))
    if avg_recent <= dd_brake_threshold:
      exposure = min(exposure, dd_brake_cap)

  return float(max(floor, min(base, exposure)))


def build_portfolio(
  picks: list[FinalPick],
  bundles: dict[str, RiskBundle],
  *,
  method: str,
  industry_tilt: dict[str, float] | None = None,
  regime_score: float = 1.0,
) -> Portfolio:
  """Build a portfolio using one of equal / risk_parity / black_litterman.

  industry_tilt (S4.P0.3): {industry_name: [-1.0, +1.0]} biases per-industry
  prior weight. Currently only Black-Litterman consumes this argument.

  regime_score (S4.P0.4.8): market regime [0=bear, 1=bull] used by
  `_compute_cash_buffer` to override exposure cap in bear regimes.
  """
  cfg = get_stage_config("stage4")["portfolio"]
  size = int(cfg.get("size", 20))
  picks = picks[:size]
  if not picks:
    return Portfolio(picks=[], optimization_method=method,
                     expected_return=0, expected_volatility=0, sharpe=0)

  bundle_list = [bundles[p.ts_code] for p in picks]
  cov = _covariance_matrix(bundle_list)

  if method == "equal":
    w = equal_weight(picks)
  elif method == "risk_parity":
    w = risk_parity(picks, cov)
  elif method == "black_litterman":
    w = black_litterman(picks, cov, industry_tilt=industry_tilt)
  else:
    raise ValueError(f"unknown method: {method}")

  w = _industry_constraint_postprocess(picks, w, float(cfg.get("max_industry_weight", 0.30)))

  # S4.P0.2 — Scale weights by adaptive cash buffer (≤ 1.0 means hold cash)
  equity_exposure = _compute_cash_buffer(picks, cov, regime_score=regime_score)
  w = w * equity_exposure

  for i, p in enumerate(picks):
    p.target_weight = float(w[i])
    p.position_band = (float(cfg["min_position"]), float(cfg["max_position"]))

  exp_ret, exp_vol, sharpe = _portfolio_stats(w, picks, cov)
  return Portfolio(
    picks=list(picks),
    optimization_method=method,                  # type: ignore[arg-type]
    expected_return=exp_ret,
    expected_volatility=exp_vol,
    sharpe=sharpe,
    industry_distribution=_industry_distribution(w, picks),
    concentration_hhi=_hhi(w),
    diagnostic={
      "n_picks": float(len(picks)),
      "equity_exposure": float(equity_exposure),
      "cash_buffer_pct": float(1.0 - equity_exposure),
      "avg_pair_correlation": float(np.mean(
        cov / (np.sqrt(np.outer(np.diag(cov), np.diag(cov))) + 1e-9)
      )),
    },
  )
