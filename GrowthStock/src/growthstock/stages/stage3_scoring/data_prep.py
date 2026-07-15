"""Data preparation layer for Stage 3.

Centralizes fetching of:
  - Downstream industry prosperity (research consensus + monthly PMI + futures)
  - Company financials detail (revenue mix, gross margin, R&D, patents,
    customer concentration, orders, capex, capacity utilization)

Defensive: returns deterministic synthetic data when Tushare token is missing
so the pipeline stays runnable offline. Each function returns a Pydantic-
serializable dict for clean state propagation.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


@dataclass
class IndustryProsperity:
  """Mixed downstream prosperity signal — combines 3 sources."""

  industry: str
  as_of: date
  consensus_growth_yoy: float = 0.0         # 卖方一致预期 EPS YoY
  pmi_yoy: float = 0.0                      # 行业月度 PMI 增速
  futures_price_yoy: float = 0.0            # 期货价格 YoY (resource industries)
  composite_growth: float = 0.0             # weighted combo
  data_completeness: float = 0.0
  # M3.1: real quarterly industry signal — SW peer pool mean revenue_yoy
  # over the last 8-12 quarters. Used as the X variable in elasticity Huber
  # regression, replacing the synthetic noise series. Empty list = fallback.
  historical_signal: list[tuple[date, float]] = field(default_factory=list)
  # P2 — forward-looking nowcast from high-frequency indicators
  nowcast_growth: float = 0.0               # next-quarter growth surprise (-0.5..1.0)
  nowcast_components: dict[str, float] = field(default_factory=dict)
  nowcast_confidence: float = 0.0


@dataclass
class CompanyFinancials:
  """Per-company detail fetched for factor calculation."""

  ts_code: str
  industry: str | None = None

  # for Exposure
  segment_revenue_pct: dict[str, float] = field(default_factory=dict)
  total_revenue: float = 0.0

  # for Elasticity (12 quarters of revenue YoY)
  quarterly_revenue_yoy: list[tuple[date, float]] = field(default_factory=list)

  # for Moat
  gross_margin_ttm: float = 0.0
  gross_margin_peer_percentile: float = 0.5     # 0-1
  rd_ratio_ttm: float = 0.0
  patent_count_3y: int = 0
  top5_customer_pct: float = 0.30
  market_share_in_segment: float = 0.1
  hhi_segment: float = 0.25

  # for Growth
  revenue_cagr_3y: float = 0.0
  np_cagr_3y: float = 0.0
  orders_to_revenue: float = 0.0
  capex_growth_yoy: float = 0.0
  capacity_utilization: float = 0.0

  # for ValuationRoom (P0.3 — Stage 3 valuation gate, not the Stage 4 risk gate)
  # Stage 4 reads its own RiskBundle; we keep a parallel slim copy here so
  # Stage 3 can refuse to crown overheated names without round-tripping.
  pe_ttm: float | None = None
  pb_lf: float | None = None
  pe_history_5y: list[float] = field(default_factory=list)
  pb_history_5y: list[float] = field(default_factory=list)
  peer_pe_median: float | None = None       # filled in stage3_graph from peer pool
  # S3.P0.5 — recent price momentum used to dodge value traps in
  # valuation_room (low PE + falling price = trap, not opportunity).
  # Populated lazily in stage3_graph data_prep_node from Tushare daily.
  recent_return_60d: float | None = None

  data_completeness: float = 0.0


def _seed_hash(*parts: str) -> int:
  blob = "::".join(parts).encode()
  return int(hashlib.sha1(blob).hexdigest()[:8], 16)


def _synth_prosperity(industry: str, as_of: date) -> IndustryProsperity:
  """Deterministic synthetic — same industry+as_of → same value."""
  rng = np.random.default_rng(_seed_hash("prosperity", industry, as_of.isoformat()))
  consensus = float(rng.normal(0.18, 0.20))
  pmi = float(rng.normal(0.05, 0.10))
  futures = float(rng.normal(0.10, 0.25))
  composite = 0.5 * consensus + 0.3 * pmi + 0.2 * futures
  return IndustryProsperity(
    industry=industry, as_of=as_of,
    consensus_growth_yoy=consensus,
    pmi_yoy=pmi,
    futures_price_yoy=futures,
    composite_growth=composite,
    data_completeness=0.8,
  )


def _synth_financials(ts_code: str, industry: str | None, as_of: date) -> CompanyFinancials:
  """Deterministic per (ts_code, as_of) so all factors see consistent values."""
  rng = np.random.default_rng(_seed_hash("fin", ts_code, as_of.isoformat()))
  # revenue mix
  segs = ["核心业务", "次要业务", "其他"]
  raw = np.abs(rng.normal(loc=[0.55, 0.30, 0.15], scale=0.15))
  raw /= raw.sum()
  rev_mix = {s: float(p) for s, p in zip(segs, raw, strict=False)}

  # quarterly revenue YoY: trend + noise
  trend = float(rng.normal(0.15, 0.20))
  noise = rng.normal(0.0, 0.08, 12).tolist()
  q_dates = [date(as_of.year - 3, 1, 1)] * 12
  q_yoy = [(q_dates[i], trend + noise[i]) for i in range(12)]

  # Synthetic PE/PB: log-normal with bound, history is multiplicative noise around now
  pe_now = float(np.clip(rng.lognormal(3.2, 0.45), 5.0, 200.0))
  pb_now = float(np.clip(rng.lognormal(0.7, 0.55), 0.4, 25.0))
  pe_hist = (pe_now * np.exp(rng.normal(0, 0.30, 60))).tolist()
  pb_hist = (pb_now * np.exp(rng.normal(0, 0.30, 60))).tolist()

  return CompanyFinancials(
    ts_code=ts_code, industry=industry,
    segment_revenue_pct=rev_mix,
    total_revenue=float(rng.lognormal(20, 1.0)),
    quarterly_revenue_yoy=q_yoy,
    gross_margin_ttm=float(np.clip(rng.normal(0.30, 0.12), 0.05, 0.75)),
    gross_margin_peer_percentile=float(np.clip(rng.beta(2.5, 2.5), 0.05, 0.95)),
    rd_ratio_ttm=float(np.clip(rng.lognormal(-3.0, 0.8), 0.005, 0.30)),
    patent_count_3y=int(rng.poisson(40)),
    top5_customer_pct=float(np.clip(rng.beta(3, 3), 0.1, 0.85)),
    market_share_in_segment=float(np.clip(rng.beta(2, 5), 0.01, 0.6)),
    hhi_segment=float(np.clip(rng.uniform(0.10, 0.45), 0.05, 0.6)),
    revenue_cagr_3y=trend,
    np_cagr_3y=float(rng.normal(0.20, 0.30)),
    orders_to_revenue=float(np.clip(rng.lognormal(0.0, 0.6), 0.1, 4.0)),
    capex_growth_yoy=float(rng.normal(0.15, 0.30)),
    capacity_utilization=float(np.clip(rng.beta(5, 2), 0.3, 0.99)),
    pe_ttm=pe_now, pb_lf=pb_now,
    pe_history_5y=pe_hist, pb_history_5y=pb_hist,
    data_completeness=0.85,
  )


# ── public API ─────────────────────────────────────────────────
async def fetch_downstream_prosperity(
  industry: str, as_of: str | date, *, peers: list[str] | None = None,
) -> IndustryProsperity:
  """Mixed-source prosperity. Real via Tushare; synthetic fallback."""
  as_of_d = to_date(as_of)
  try:
    from growthstock.tools.industry_prosperity import (
      fetch_industry_prosperity as _real,
    )

    real = await _real(industry, as_of_d, peers=peers)
    if real.data_completeness >= 0.30:
      return IndustryProsperity(
        industry=real.industry, as_of=real.as_of,
        consensus_growth_yoy=real.consensus_growth_yoy,
        pmi_yoy=real.pmi_yoy,
        futures_price_yoy=real.futures_price_yoy,
        composite_growth=real.composite_growth,
        data_completeness=real.data_completeness,
      )
  except Exception as exc:
    logger.debug(f"prosperity real fetch failed for {industry}: {exc}")
  return _synth_prosperity(industry, as_of_d)


async def fetch_company_financials(
  ts_code: str, *, industry: str | None = None, as_of: str | date,
) -> CompanyFinancials:
  """Per-company financials. Real via Tushare; synthetic fills the rest."""
  as_of_d = to_date(as_of)
  fallback = _synth_financials(ts_code, industry, as_of_d)
  try:
    from growthstock.tools.financials import (
      fetch_balancesheet,
      fetch_daily_basic,
      fetch_fina_indicator,
      fetch_income,
    )

    fi, bs, ic, basic = await asyncio.gather(
      fetch_fina_indicator(ts_code, as_of_d, lookback_years=3),
      fetch_balancesheet(ts_code, as_of_d),
      fetch_income(ts_code, as_of_d),
      fetch_daily_basic(ts_code, as_of_d, lookback_years=3),
      return_exceptions=True,
    )

    def _ok(df):
      return hasattr(df, "is_empty") and not df.is_empty()

    if not _ok(fi) and not _ok(bs) and not _ok(ic):
      return fallback                       # all empty → keep synthetic

    # Override the most impactful fields
    rev = fallback.total_revenue
    if _ok(ic) and "total_revenue" in ic.columns:
      vals = ic["total_revenue"].drop_nulls().to_list()
      if vals:
        rev = float(vals[0])

    # Quarterly revenue YoY (most recent first → keep order natural)
    q_yoy_pairs: list[tuple[date, float]] = []
    if _ok(fi) and "or_yoy" in fi.columns and "end_date" in fi.columns:
      for r in fi.iter_rows(named=True):
        d_raw = r.get("end_date")
        v = r.get("or_yoy")
        if d_raw and v is not None and v == v:
          try:
            d = date(int(str(d_raw)[:4]), int(str(d_raw)[4:6]), int(str(d_raw)[6:8]))
            q_yoy_pairs.append((d, float(v) / 100.0))
          except Exception:
            continue
      q_yoy_pairs.sort(key=lambda x: x[0])
    if not q_yoy_pairs:
      q_yoy_pairs = fallback.quarterly_revenue_yoy

    gm = fallback.gross_margin
    rd = fallback.rd_ratio_ttm
    if _ok(fi):
      gm_rows = fi["gross_margin"].drop_nulls().to_list() if "gross_margin" in fi.columns else []
      if gm_rows:
        gm = float(gm_rows[0]) / 100.0
      rd_rows = fi["rd_exp"].drop_nulls().to_list() if "rd_exp" in fi.columns else []
      if rd_rows and rev > 0:
        rd = float(rd_rows[0]) / rev

    rev_cagr = fallback.revenue_cagr_3y
    np_cagr = fallback.np_cagr_3y
    if _ok(fi):
      or_yoy_rows = fi["or_yoy"].drop_nulls().to_list() if "or_yoy" in fi.columns else []
      if or_yoy_rows:
        rev_cagr = float(or_yoy_rows[0]) / 100.0
      np_yoy_rows = fi["q_profit_yoy"].drop_nulls().to_list() if "q_profit_yoy" in fi.columns else []
      if np_yoy_rows:
        np_cagr = float(np_yoy_rows[0]) / 100.0

    # Valuation pull from daily_basic (Tushare gives pe_ttm + pb history daily)
    pe_now = fallback.pe_ttm
    pb_now = fallback.pb_lf
    pe_hist: list[float] = fallback.pe_history_5y
    pb_hist: list[float] = fallback.pb_history_5y
    if _ok(basic):
      if "pe_ttm" in basic.columns:
        pe_vals = basic["pe_ttm"].drop_nulls().to_list()
        if pe_vals:
          pe_now = float(pe_vals[0])
          pe_hist = [float(x) for x in pe_vals if x is not None and x > 0]
      if "pb" in basic.columns:
        pb_vals = basic["pb"].drop_nulls().to_list()
        if pb_vals:
          pb_now = float(pb_vals[0])
          pb_hist = [float(x) for x in pb_vals if x is not None and x > 0]

    return CompanyFinancials(
      ts_code=ts_code, industry=industry,
      segment_revenue_pct=fallback.segment_revenue_pct,
      total_revenue=rev,
      quarterly_revenue_yoy=q_yoy_pairs,
      gross_margin_ttm=gm,
      gross_margin_peer_percentile=fallback.gross_margin_peer_percentile,
      rd_ratio_ttm=rd,
      patent_count_3y=fallback.patent_count_3y,
      top5_customer_pct=fallback.top5_customer_pct,
      market_share_in_segment=fallback.market_share_in_segment,
      hhi_segment=fallback.hhi_segment,
      revenue_cagr_3y=rev_cagr, np_cagr_3y=np_cagr,
      orders_to_revenue=fallback.orders_to_revenue,
      capex_growth_yoy=fallback.capex_growth_yoy,
      capacity_utilization=fallback.capacity_utilization,
      pe_ttm=pe_now, pb_lf=pb_now,
      pe_history_5y=pe_hist, pb_history_5y=pb_hist,
      data_completeness=0.90,
    )
  except Exception as exc:
    logger.debug(f"company fin real fetch failed for {ts_code}: {exc}")
    return fallback


async def batch_fetch_financials(
  pairs: list[tuple[str, str | None]], as_of: str | date,
) -> dict[str, CompanyFinancials]:
  """Batched lookup keyed by ts_code."""
  out: dict[str, CompanyFinancials] = {}
  for ts_code, industry in pairs:
    out[ts_code] = await fetch_company_financials(
      ts_code, industry=industry, as_of=as_of
    )
  logger.debug(f"fetched financials for {len(out)} companies")
  return out
