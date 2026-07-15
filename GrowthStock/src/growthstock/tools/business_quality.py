"""Business-quality data layer for Stage 2 growth scoring.

Pulls four real Tushare-backed metrics per A-share ticker:

  - capex_growth_yoy : YoY change in capital expenditure (cashflow)
  - rd_intensity     : R&D expense / revenue ratio (income statement)
  - revenue_growth_yoy : top-line growth (fina_indicator)
  - roe              : trailing return on equity (fina_indicator)

These feed Stage 2's `growth_score` composite so candidates are not just
"is this an upstream supplier" but "is this a growing upstream supplier".

Caching strategy:
  - per-ticker parquet keyed by (ts_code, as_of-quarter)
  - results merged into one wide parquet for sync reads
  - 24h TTL — quarterly data does not change intraday
"""

from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

from growthstock.config import DATA_DIR, get_settings
from growthstock.utils.logger import logger


_CACHE_DIR = DATA_DIR / "cache"
_CACHE_TTL = 24 * 3600


@dataclass(frozen=True)
class BusinessQuality:
  ts_code: str
  capex_growth_yoy: float | None = None
  rd_intensity: float | None = None
  revenue_growth_yoy: float | None = None
  roe: float | None = None
  data_completeness: float = 0.0       # 0-1: how many of the 4 fields had data


def _cache_path(as_of: date) -> Path:
  k = hashlib.sha1(f"bq::{as_of}".encode()).hexdigest()[:16]
  return _CACHE_DIR / f"bq_{k}.parquet"


def _initialize_pro():
  import tushare as ts
  ts.set_token(get_settings().tushare_token)
  return ts.pro_api()


def _pull_one(pro, ts_code: str, as_of: date) -> dict:
  """Pull capex, rd, revenue YoY, ROE for one ticker. Best-effort — any field
  may be None if the underlying endpoint returns empty.
  """
  start = f"{as_of.year - 2}0101"
  end = as_of.strftime("%Y%m%d")
  out: dict = {"ts_code": ts_code}

  # 1. fina_indicator — or_yoy, np_yoy, roe
  try:
    fi = pro.fina_indicator(
      ts_code=ts_code, start_date=start, end_date=end,
      fields="ts_code,end_date,or_yoy,netprofit_yoy,roe",
    )
    if fi is not None and not fi.empty:
      latest = fi.sort_values("end_date", ascending=False).iloc[0]
      out["revenue_growth_yoy"] = (
        float(latest["or_yoy"]) if latest.get("or_yoy") is not None else None
      )
      out["roe"] = float(latest["roe"]) if latest.get("roe") is not None else None
  except Exception as exc:
    logger.debug(f"fina_indicator fail {ts_code}: {exc}")

  # 2. cashflow — capex (购建固定资产)
  try:
    cf = pro.cashflow(
      ts_code=ts_code, start_date=start, end_date=end,
      fields="ts_code,end_date,c_pay_acq_const_fiolta",
    )
    if cf is not None and not cf.empty:
      cf = cf.drop_duplicates(subset=["end_date"]).sort_values("end_date", ascending=False)
      # We need YoY: compare the latest annual or trailing 4Q to same period prior year
      vals = cf["c_pay_acq_const_fiolta"].dropna().to_list()
      if len(vals) >= 5:                                # at least 5 periods → can do YoY
        # Pair latest TTM with year-prior TTM (rough — uses 4 consecutive periods)
        recent = sum(vals[:4]) if len(vals) >= 4 else 0
        prior = sum(vals[4:8]) if len(vals) >= 8 else (vals[4] if len(vals) > 4 else 0)
        if prior and prior > 0:
          out["capex_growth_yoy"] = (recent / prior - 1.0) * 100.0
  except Exception as exc:
    logger.debug(f"cashflow fail {ts_code}: {exc}")

  # 3. income — rd_exp / total_revenue
  try:
    inc = pro.income(
      ts_code=ts_code, start_date=start, end_date=end,
      fields="ts_code,end_date,total_revenue,rd_exp",
    )
    if inc is not None and not inc.empty:
      inc = inc.drop_duplicates(subset=["end_date"]).sort_values("end_date", ascending=False).head(1)
      row = inc.iloc[0]
      rev = float(row.get("total_revenue") or 0.0)
      rd = float(row.get("rd_exp") or 0.0)
      if rev > 0 and rd > 0:
        out["rd_intensity"] = rd / rev               # 0-1 ratio
  except Exception as exc:
    logger.debug(f"income fail {ts_code}: {exc}")

  return out


def fetch_business_quality(
  ts_codes: list[str], as_of: date | str, *, force_refresh: bool = False,
) -> pl.DataFrame:
  """Batch-fetch business-quality metrics for a list of tickers.

  Returns a Polars DataFrame with columns:
    ts_code, capex_growth_yoy, rd_intensity, revenue_growth_yoy, roe
  Caches to data/cache/bq_<hash>.parquet for 24h. Concurrency=8 stays well
  under Tushare's ~500/min limit on these endpoints.
  """
  if isinstance(as_of, str):
    as_of = date.fromisoformat(as_of)
  cache = _cache_path(as_of)

  if cache.exists() and not force_refresh:
    age = time.time() - cache.stat().st_mtime
    if age < _CACHE_TTL:
      try:
        cached = pl.read_parquet(cache)
        wanted = set(ts_codes)
        cached_codes = set(cached["ts_code"].to_list())
        missing = wanted - cached_codes
        if not missing:
          logger.info(f"business_quality cache hit: {cached.height} rows")
          return cached.filter(pl.col("ts_code").is_in(list(wanted)))
        # Partial: refetch missing only
        logger.info(f"business_quality cache partial — fetching {len(missing)} missing")
      except Exception as exc:
        logger.debug(f"bq cache read fail: {exc}")

  pro = _initialize_pro()

  rows: list[dict] = []
  with ThreadPoolExecutor(max_workers=8) as pool:
    for r in pool.map(lambda t: _pull_one(pro, t, as_of), ts_codes):
      if r is not None:
        rows.append(r)

  if not rows:
    return pl.DataFrame(schema={
      "ts_code": pl.Utf8,
      "capex_growth_yoy": pl.Float64, "rd_intensity": pl.Float64,
      "revenue_growth_yoy": pl.Float64, "roe": pl.Float64,
    })

  df = pl.from_dicts(rows, schema_overrides={
    "ts_code": pl.Utf8,
    "capex_growth_yoy": pl.Float64, "rd_intensity": pl.Float64,
    "revenue_growth_yoy": pl.Float64, "roe": pl.Float64,
  })
  # Guard against Tushare API returning subset of fields (schema drift): if
  # every row was empty except `ts_code`, `from_dicts` skips absent columns.
  for col_name in ("capex_growth_yoy", "rd_intensity", "revenue_growth_yoy", "roe"):
    if col_name not in df.columns:
      df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias(col_name))
  df = df.with_columns(
    pl.col("capex_growth_yoy").fill_null(strategy="zero"),
    pl.col("rd_intensity").fill_null(strategy="zero"),
    pl.col("revenue_growth_yoy").fill_null(strategy="zero"),
    pl.col("roe").fill_null(strategy="zero"),
  )

  cache.parent.mkdir(parents=True, exist_ok=True)
  try:
    df.write_parquet(cache)
  except Exception as exc:
    logger.debug(f"bq cache write fail: {exc}")
  logger.info(f"business_quality fetched: {df.height}/{len(ts_codes)} tickers")
  return df


def _winsorize(series: pl.Expr, q_lo: float = 0.05, q_hi: float = 0.95) -> pl.Expr:
  """Cap extreme values to robust quantile range to avoid outlier dominance."""
  return series.clip(
    lower_bound=series.quantile(q_lo),
    upper_bound=series.quantile(q_hi),
  )


def compute_growth_score_table(df: pl.DataFrame) -> pl.DataFrame:
  """Compute a composite 0-100 growth_score per ticker from a BQ DataFrame.

  Weights (sum to 1.0):
    - revenue_growth_yoy : 0.30 (top-line momentum)
    - roe                : 0.25 (capital efficiency)
    - rd_intensity       : 0.20 (forward investment intensity)
    - capex_growth_yoy   : 0.25 (capacity expansion intent)
  Each component is winsorized + minmax-normalized across the input cohort,
  so the score is RELATIVE within the candidate pool, not absolute.
  """
  if df.is_empty():
    return df.with_columns(pl.lit(0.0).alias("growth_score"))

  w_rev, w_roe, w_rd, w_capex = 0.30, 0.25, 0.20, 0.25
  scored = df.with_columns(
    _winsorize(pl.col("revenue_growth_yoy")).alias("_rev"),
    _winsorize(pl.col("roe")).alias("_roe"),
    _winsorize(pl.col("rd_intensity")).alias("_rd"),
    _winsorize(pl.col("capex_growth_yoy")).alias("_cap"),
  )

  def _minmax(col: str) -> pl.Expr:
    lo = pl.col(col).min()
    hi = pl.col(col).max()
    span = (hi - lo)
    return pl.when(span > 1e-9).then((pl.col(col) - lo) / span).otherwise(0.5)

  scored = scored.with_columns(
    (
      w_rev * _minmax("_rev")
      + w_roe * _minmax("_roe")
      + w_rd * _minmax("_rd")
      + w_capex * _minmax("_cap")
    ).alias("growth_score_01"),
  )
  scored = scored.with_columns(
    (pl.col("growth_score_01") * 100.0).alias("growth_score"),
  ).drop(["_rev", "_roe", "_rd", "_cap", "growth_score_01"])
  return scored
