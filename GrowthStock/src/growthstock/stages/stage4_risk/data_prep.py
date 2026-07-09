"""Stage 4 data preparation — Tushare-backed RiskBundle with synthetic fallback.

Strategy:
  - Try real Tushare APIs (fina_indicator / balancesheet / income / cashflow /
    daily / daily_basic / fina_audit / pledge_stat) in parallel.
  - Fill remaining gaps with deterministic synthetic data so the pipeline
    stays runnable offline.
"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import polars as pl

from growthstock.tools.financials import (
  fetch_audit,
  fetch_balancesheet,
  fetch_benchmark_prices,
  fetch_cashflow,
  fetch_daily_basic,
  fetch_daily_prices,
  fetch_fina_indicator,
  fetch_income,
  fetch_pledge_ratio,
  percentile_rank,
)
from growthstock.tools.tushare_client import get_tushare_client
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


@dataclass
class RiskBundle:
  ts_code: str

  price_returns_252d: np.ndarray = field(default_factory=lambda: np.array([]))
  benchmark_returns_252d: np.ndarray = field(default_factory=lambda: np.array([]))
  adv_20d: float = 0.0
  turnover_20d: float = 0.0
  amihud_60d: float = 0.0

  total_assets: float = 0.0
  total_liabilities: float = 0.0
  equity: float = 0.0
  goodwill: float = 0.0
  retained_earnings: float = 0.0
  working_capital: float = 0.0
  market_cap: float = 0.0
  total_revenue: float = 0.0

  ebit: float = 0.0
  net_income: float = 0.0
  net_income_prev: float = 0.0
  gross_margin: float = 0.0
  gross_margin_prev: float = 0.0

  operating_cashflow: float = 0.0
  free_cashflow: float = 0.0
  capex: float = 0.0

  pe_ttm: float = 20.0
  pb_lf: float = 2.0
  ps_ttm: float = 2.0
  pe_history_5y: np.ndarray = field(default_factory=lambda: np.array([]))
  pb_history_5y: np.ndarray = field(default_factory=lambda: np.array([]))
  ps_history_5y: np.ndarray = field(default_factory=lambda: np.array([]))
  dividend_yield: float = 0.0
  expected_growth: float = 0.10

  pledge_ratio: float = 0.0
  audit_opinion: str = "标准"
  related_party_tx_ratio: float = 0.0
  shares_issued_yoy: float = 0.0
  long_term_debt_ratio_yoy: float = 0.0

  # P0 — expose reporting period + last 4-8 quarterly cumulative figures
  # so thesis_writer can anchor the LLM on real data instead of training
  # memory. Values are YTD cumulative (Tushare's n_income_attr_p convention);
  # ordered newest-first.
  latest_report_period: date | None = None
  quarterly_net_income: list[tuple[date, float]] = field(default_factory=list)
  quarterly_revenue: list[tuple[date, float]] = field(default_factory=list)

  # S4.P0.5 — working-capital YoY signals for context-aware red lines.
  # Compare latest disclosed period against same period one year prior:
  #   receivable_days = AR / (revenue / days_in_period)
  #   inventory_days  = INV / (oper_cost / days_in_period)   [COGS-based]
  #   yoy = (current - prior) / abs(prior)
  # Positive YoY means WORSE (days grew). Missing data → 0.0 (rule silently
  # skipped by red_line_engine when metric is missing).
  revenue_yoy: float = 0.0
  receivable_days_yoy: float = 0.0
  inventory_days_yoy: float = 0.0

  data_completeness: float = 0.85
  source: str = "synthetic"           # 'real' | 'synthetic'


# ── synthetic ────────────────────────────────────────────────
def _seed_hash(*parts: str) -> int:
  return int(hashlib.sha1("::".join(parts).encode()).hexdigest()[:8], 16)


def _synth_bundle(ts_code: str, as_of: date) -> RiskBundle:
  rng = np.random.default_rng(_seed_hash("stage4", ts_code, as_of.isoformat()))
  drift = rng.normal(0.0003, 0.0003)
  vol = abs(rng.normal(0.022, 0.006))
  rets = rng.normal(drift, vol, 252)
  shock_idx = rng.choice(252, size=2, replace=False)
  rets[shock_idx] -= 0.05
  bench_rets = 0.4 * rets + 0.6 * rng.normal(0.0004, 0.012, 252)

  total_assets = float(rng.lognormal(22.5, 1.2))
  equity = total_assets * float(np.clip(rng.beta(3, 4), 0.20, 0.85))
  market_cap = equity * float(rng.lognormal(0.3, 0.5))
  revenue = total_assets * float(np.clip(rng.beta(2.5, 5), 0.10, 0.90))
  ebit = revenue * float(rng.normal(0.10, 0.08))
  ni = ebit * float(np.clip(rng.normal(0.7, 0.3), 0.1, 1.5))
  ocf = ni * float(np.clip(rng.normal(1.0, 0.4), -0.5, 3.0))
  pe = float(np.clip(rng.lognormal(3.0, 0.6), 5, 200))
  pb = float(np.clip(rng.lognormal(0.6, 0.6), 0.3, 25))
  ps = float(np.clip(rng.lognormal(0.5, 0.7), 0.3, 30))
  audit = rng.choice(["标准", "标准", "标准", "标准", "保留意见"], p=[0.92, 0, 0, 0, 0.08]).item()

  return RiskBundle(
    ts_code=ts_code,
    price_returns_252d=rets, benchmark_returns_252d=bench_rets,
    adv_20d=float(rng.lognormal(18, 1.0)),
    turnover_20d=float(np.clip(rng.beta(2.5, 50), 0.001, 0.10)),
    amihud_60d=float(rng.lognormal(-15, 0.5)),
    total_assets=total_assets, total_liabilities=total_assets - equity,
    equity=equity, goodwill=total_assets * float(np.clip(rng.beta(2, 8), 0, 0.7)),
    retained_earnings=equity * float(np.clip(rng.beta(3, 3), 0.2, 0.9)),
    working_capital=total_assets * float(np.clip(rng.beta(2.5, 5), 0.05, 0.50)),
    market_cap=market_cap, total_revenue=revenue,
    ebit=ebit, net_income=ni, net_income_prev=ni * float(rng.normal(0.85, 0.2)),
    gross_margin=float(np.clip(rng.normal(0.30, 0.12), 0.05, 0.75)),
    gross_margin_prev=float(np.clip(rng.normal(0.28, 0.12), 0.05, 0.75)),
    operating_cashflow=ocf, free_cashflow=ocf * float(rng.normal(0.7, 0.3)),
    capex=ocf * float(rng.normal(0.4, 0.3)),
    pe_ttm=pe, pb_lf=pb, ps_ttm=ps,
    pe_history_5y=pe * np.exp(rng.normal(0, 0.3, 60)),
    pb_history_5y=pb * np.exp(rng.normal(0, 0.3, 60)),
    ps_history_5y=ps * np.exp(rng.normal(0, 0.3, 60)),
    dividend_yield=float(np.clip(rng.beta(1.5, 12), 0.0, 0.10)),
    expected_growth=float(np.clip(rng.normal(0.15, 0.20), -0.30, 0.80)),
    pledge_ratio=float(np.clip(rng.beta(2, 6), 0.0, 0.95)),
    audit_opinion=str(audit),
    related_party_tx_ratio=float(np.clip(rng.beta(2, 7), 0.0, 0.6)),
    shares_issued_yoy=float(rng.normal(0.0, 0.1)),
    long_term_debt_ratio_yoy=float(rng.normal(0.0, 0.15)),
    data_completeness=0.50, source="synthetic",
  )


# ── real-data helpers ─────────────────────────────────────────
def _first_value(df: pl.DataFrame, col: str, default: float = 0.0) -> float:
  if df.is_empty() or col not in df.columns:
    return default
  s = df[col].drop_nulls()
  if len(s) == 0:
    return default
  try:
    return float(s[0])
  except Exception:
    return default


def _extract_quarterly_series(
  ic: pl.DataFrame, n: int = 6,
) -> tuple[date | None, list[tuple[date, float]], list[tuple[date, float]]]:
  """Return (latest_end_date, [(end_date, n_income_attr_p)…], [(end_date, total_revenue)…]).

  Ordered newest-first. Values are YTD cumulative (Tushare convention).
  Empty inputs yield (None, [], []).
  """
  if ic.is_empty() or "end_date" not in ic.columns:
    return None, [], []
  df = ic.sort("end_date", descending=True).head(n)
  ni_series: list[tuple[date, float]] = []
  rev_series: list[tuple[date, float]] = []
  latest: date | None = None
  for row in df.iter_rows(named=True):
    ed_raw = row.get("end_date")
    if not ed_raw:
      continue
    try:
      ed_str = str(ed_raw).replace("-", "")           # "20260331" or "2026-03-31"
      d = date(int(ed_str[:4]), int(ed_str[4:6]), int(ed_str[6:8]))
    except (ValueError, TypeError, IndexError):
      continue
    latest = latest or d
    ni_val = row.get("n_income_attr_p")
    rev_val = row.get("total_revenue")
    if ni_val is not None:
      try:
        ni_series.append((d, float(ni_val)))
      except (TypeError, ValueError):
        pass
    if rev_val is not None:
      try:
        rev_series.append((d, float(rev_val)))
      except (TypeError, ValueError):
        pass
  return latest, ni_series, rev_series


def _returns_from_daily(df: pl.DataFrame, n_days: int = 252) -> np.ndarray:
  if df.is_empty() or "pct_chg" not in df.columns:
    return np.array([])
  chrono = df.sort("trade_date", descending=False).tail(n_days)
  return chrono["pct_chg"].to_numpy() / 100.0


def _row_by_end_date(df: pl.DataFrame, target: date) -> dict | None:
  """Return the first row whose end_date matches ``target``, or None.

  Handles both '20260331' and '2026-03-31' string variants that Tushare
  APIs return depending on endpoint. Uses the LATEST filing per period
  (multiple filings can share end_date when a company restates prior
  results); assumes upstream sort by f_ann_date desc has already been
  applied by financials._filter_by_disclosure.
  """
  if df.is_empty() or "end_date" not in df.columns:
    return None
  target_norm = target.strftime("%Y%m%d")
  for row in df.iter_rows(named=True):
    ed = row.get("end_date")
    if not ed:
      continue
    if str(ed).replace("-", "") == target_norm:
      return row
  return None


def _days_in_period(end: date) -> int:
  """Cumulative days from start-of-year to ``end`` — matches Tushare YTD
  income convention (Q1=90, H1=181, Q3=273, Y=365)."""
  return (end - date(end.year, 1, 1)).days + 1


def _compute_working_capital_yoy(
  ic: pl.DataFrame, bs: pl.DataFrame, latest: date | None,
) -> tuple[float, float, float]:
  """Return (revenue_yoy, receivable_days_yoy, inventory_days_yoy).

  Requires TWO periods of aligned income + balancesheet data: the latest
  disclosed period and the same period one year earlier. Returns 0.0 for
  any metric that can't be computed (missing prior-year row, zero denom,
  etc.) — red_line_engine will skip rules referencing missing metrics.

  Days convention: cumulative days from start-of-year to period-end
  (matches Tushare YTD income statement). Comparing Q1 vs Q1 both use ~90
  days so the ratio is comparable.
  """
  if latest is None:
    return 0.0, 0.0, 0.0
  try:
    prev = date(latest.year - 1, latest.month, latest.day)
  except ValueError:
    # e.g. Feb 29 → Feb 28 previous year
    prev = date(latest.year - 1, latest.month, 28)

  ic_cur = _row_by_end_date(ic, latest)
  ic_prev = _row_by_end_date(ic, prev)
  bs_cur = _row_by_end_date(bs, latest)
  bs_prev = _row_by_end_date(bs, prev)
  if not (ic_cur and ic_prev and bs_cur and bs_prev):
    return 0.0, 0.0, 0.0

  def _f(row: dict, key: str) -> float | None:
    v = row.get(key)
    if v is None:
      return None
    try:
      return float(v)
    except (TypeError, ValueError):
      return None

  rev_cur = _f(ic_cur, "total_revenue")
  rev_prev = _f(ic_prev, "total_revenue")
  cogs_cur = _f(ic_cur, "oper_cost")
  cogs_prev = _f(ic_prev, "oper_cost")
  ar_cur = _f(bs_cur, "accounts_receiv")
  ar_prev = _f(bs_prev, "accounts_receiv")
  inv_cur = _f(bs_cur, "inventories")
  inv_prev = _f(bs_prev, "inventories")

  d_cur = _days_in_period(latest)
  d_prev = _days_in_period(prev)

  # revenue YoY (Tushare YTD, so periods are comparable)
  rev_yoy = 0.0
  if rev_cur is not None and rev_prev and rev_prev > 0:
    rev_yoy = (rev_cur - rev_prev) / abs(rev_prev)

  # receivable days YoY
  ar_days_yoy = 0.0
  if ar_cur is not None and ar_prev is not None and rev_cur and rev_prev and rev_cur > 0 and rev_prev > 0:
    ar_days_cur = ar_cur * d_cur / rev_cur
    ar_days_prev = ar_prev * d_prev / rev_prev
    if ar_days_prev > 0:
      ar_days_yoy = (ar_days_cur - ar_days_prev) / ar_days_prev

  # inventory days YoY — prefer COGS denom, fall back to revenue if COGS missing.
  # Using revenue as fallback biases toward showing IMPROVEMENT (larger denom),
  # so if it still trips 30% threshold that's a strong signal.
  inv_days_yoy = 0.0
  if inv_cur is not None and inv_prev is not None:
    denom_cur = cogs_cur if (cogs_cur and cogs_cur > 0) else rev_cur
    denom_prev = cogs_prev if (cogs_prev and cogs_prev > 0) else rev_prev
    if denom_cur and denom_prev and denom_cur > 0 and denom_prev > 0:
      inv_days_cur = inv_cur * d_cur / denom_cur
      inv_days_prev = inv_prev * d_prev / denom_prev
      if inv_days_prev > 0:
        inv_days_yoy = (inv_days_cur - inv_days_prev) / inv_days_prev

  return float(rev_yoy), float(ar_days_yoy), float(inv_days_yoy)


async def _build_from_tushare(ts_code: str, as_of: date, fallback: RiskBundle) -> RiskBundle:
  client = get_tushare_client()
  if not client.is_ready():
    return fallback

  fi, bs, ic, cf, daily, bench, basic, audit, pledge = await asyncio.gather(
    fetch_fina_indicator(ts_code, as_of, lookback_years=3),
    fetch_balancesheet(ts_code, as_of),
    fetch_income(ts_code, as_of),
    fetch_cashflow(ts_code, as_of),
    fetch_daily_prices(ts_code, as_of, lookback_days=400),
    fetch_benchmark_prices("000300.SH", as_of, lookback_days=400),
    fetch_daily_basic(ts_code, as_of, lookback_years=5),
    fetch_audit(ts_code, as_of),
    fetch_pledge_ratio(ts_code, as_of),
    return_exceptions=True,
  )
  fi = fi if isinstance(fi, pl.DataFrame) else pl.DataFrame()
  bs = bs if isinstance(bs, pl.DataFrame) else pl.DataFrame()
  ic = ic if isinstance(ic, pl.DataFrame) else pl.DataFrame()
  cf = cf if isinstance(cf, pl.DataFrame) else pl.DataFrame()
  daily = daily if isinstance(daily, pl.DataFrame) else pl.DataFrame()
  bench = bench if isinstance(bench, pl.DataFrame) else pl.DataFrame()
  basic = basic if isinstance(basic, pl.DataFrame) else pl.DataFrame()
  audit = audit if isinstance(audit, str) else "标准"
  pledge = float(pledge) if isinstance(pledge, (int, float)) else 0.0

  rets = _returns_from_daily(daily, 252)
  bench_rets = _returns_from_daily(bench, 252)

  if not daily.is_empty() and "amount" in daily.columns:
    adv_20 = float(daily.head(20)["amount"].mean() or 0.0) * 1000.0     # 千元 → ¥
  else:
    adv_20 = fallback.adv_20d
  if not basic.is_empty() and "turnover_rate" in basic.columns:
    turn_20 = float(basic.head(20)["turnover_rate"].mean() or 0.0) / 100.0
  else:
    turn_20 = fallback.turnover_20d

  total_assets = _first_value(bs, "total_assets", fallback.total_assets)
  total_liab = _first_value(bs, "total_liab", fallback.total_liabilities)
  equity = _first_value(bs, "total_hldr_eqy_inc_min_int", fallback.equity)
  goodwill = _first_value(bs, "goodwill", fallback.goodwill)
  retained = _first_value(bs, "undistr_porfit", fallback.retained_earnings)
  working_capital = _first_value(fi, "working_capital", fallback.working_capital)

  revenue = _first_value(ic, "total_revenue", fallback.total_revenue)
  ebit = _first_value(fi, "ebit", fallback.ebit)
  ni = _first_value(ic, "n_income_attr_p", fallback.net_income)
  ni_rows = ic["n_income_attr_p"].drop_nulls().to_list() if "n_income_attr_p" in ic.columns else []
  ni_prev = float(ni_rows[1]) if len(ni_rows) > 1 else fallback.net_income_prev

  # P0 — series of (end_date, cumulative_value) for the last up to 8 reports.
  # Used by thesis_writer to give LLM concrete recent-period numbers.
  latest_period, q_ni_series, q_rev_series = _extract_quarterly_series(ic)

  # S4.P0.5 — working-capital YoY for context-aware red lines. All 0.0
  # when prior-year data is unavailable → red_line_engine skips those rules.
  rev_yoy, ar_days_yoy, inv_days_yoy = _compute_working_capital_yoy(
    ic, bs, latest_period,
  )
  gm_rows = fi["gross_margin"].drop_nulls().to_list() if "gross_margin" in fi.columns else []
  gm = float(gm_rows[0]) / 100.0 if gm_rows else fallback.gross_margin
  gm_prev = float(gm_rows[1]) / 100.0 if len(gm_rows) > 1 else fallback.gross_margin_prev

  ocf = _first_value(cf, "n_cashflow_act", fallback.operating_cashflow)
  fcf = _first_value(fi, "free_cashflow", fallback.free_cashflow)
  capex = _first_value(cf, "c_pay_acq_const_fiolta", fallback.capex)

  pe_now = _first_value(basic, "pe_ttm", fallback.pe_ttm)
  pb_now = _first_value(basic, "pb", fallback.pb_lf)
  ps_now = _first_value(basic, "ps_ttm", fallback.ps_ttm)
  pe_hist = basic["pe_ttm"].drop_nulls().to_numpy() if "pe_ttm" in basic.columns else np.array([])
  pb_hist = basic["pb"].drop_nulls().to_numpy() if "pb" in basic.columns else np.array([])
  ps_hist = basic["ps_ttm"].drop_nulls().to_numpy() if "ps_ttm" in basic.columns else np.array([])
  div_yield = _first_value(basic, "dv_ttm", 0.0) / 100.0
  market_cap = _first_value(basic, "total_mv", fallback.market_cap) * 10000.0

  expected_growth = (ni - ni_prev) / max(abs(ni_prev), 1.0) if ni_prev else 0.15

  used_any_real = any([
    not bs.is_empty(), not fi.is_empty(), not ic.is_empty(),
    not cf.is_empty(), not basic.is_empty(), rets.size > 0,
  ])
  return RiskBundle(
    ts_code=ts_code,
    price_returns_252d=rets if rets.size else fallback.price_returns_252d,
    benchmark_returns_252d=bench_rets if bench_rets.size else fallback.benchmark_returns_252d,
    adv_20d=adv_20, turnover_20d=turn_20, amihud_60d=fallback.amihud_60d,
    total_assets=total_assets, total_liabilities=total_liab,
    equity=equity, goodwill=goodwill, retained_earnings=retained,
    working_capital=working_capital, market_cap=market_cap, total_revenue=revenue,
    ebit=ebit, net_income=ni, net_income_prev=ni_prev,
    gross_margin=gm, gross_margin_prev=gm_prev,
    operating_cashflow=ocf, free_cashflow=fcf, capex=capex,
    pe_ttm=pe_now, pb_lf=pb_now, ps_ttm=ps_now,
    pe_history_5y=pe_hist, pb_history_5y=pb_hist, ps_history_5y=ps_hist,
    dividend_yield=div_yield, expected_growth=expected_growth,
    pledge_ratio=pledge, audit_opinion=audit,
    related_party_tx_ratio=fallback.related_party_tx_ratio,
    shares_issued_yoy=fallback.shares_issued_yoy,
    long_term_debt_ratio_yoy=fallback.long_term_debt_ratio_yoy,
    latest_report_period=latest_period,
    quarterly_net_income=q_ni_series,
    quarterly_revenue=q_rev_series,
    revenue_yoy=rev_yoy,
    receivable_days_yoy=ar_days_yoy,
    inventory_days_yoy=inv_days_yoy,
    data_completeness=0.92 if used_any_real else 0.5,
    source="real" if used_any_real else "synthetic",
  )


async def fetch_risk_bundle(ts_code: str, as_of: str | date) -> RiskBundle:
  as_of_d = to_date(as_of)
  fallback = _synth_bundle(ts_code, as_of_d)
  return await _build_from_tushare(ts_code, as_of_d, fallback)


async def batch_fetch(ts_codes: list[str], as_of: str | date) -> dict[str, RiskBundle]:
  sem = asyncio.Semaphore(6)

  async def _one(t):
    async with sem:
      return t, await fetch_risk_bundle(t, as_of)

  pairs = await asyncio.gather(*[_one(t) for t in ts_codes])
  out = dict(pairs)
  real = sum(1 for b in out.values() if b.source == "real")
  logger.info(f"stage4 risk bundles: {len(out)} ({real} real, {len(out) - real} synthetic)")
  return out


_ = percentile_rank
