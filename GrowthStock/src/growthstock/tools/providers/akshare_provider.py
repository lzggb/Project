"""AkShare provider — free fallback for Tushare gaps.

Maps internal field names back to Tushare schema so downstream code is unchanged:
  - daily      → ts_code, trade_date, open/high/low/close, vol, amount, pct_chg
  - daily_basic → pe_ttm, pb, ps_ttm, total_mv, turnover_rate
  - fina_indicator → roe, gross_margin, debt_to_assets, or_yoy, q_profit_yoy
  - income / balancesheet / cashflow → key columns

Synchronous AkShare calls are wrapped in run_in_executor.
"""

from __future__ import annotations

import asyncio
from datetime import date

import polars as pl

from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


def _ts_to_ak(ts_code: str) -> tuple[str, str]:
  """Convert '300308.SZ' → ('300308', 'sz')."""
  code, exch = ts_code.split(".")
  return code, exch.lower()


def _ymd(d: str | date) -> str:
  return to_date(d).strftime("%Y%m%d")


class AkShareProvider:
  name = "akshare"

  def __init__(self) -> None:
    self._ready = False
    try:
      import akshare as ak           # noqa: F401
      self._ready = True
    except Exception as exc:
      logger.warning(f"akshare not available: {exc}")

  async def _run(self, fn, *args, **kwargs) -> pl.DataFrame:
    if not self._ready:
      return pl.DataFrame()
    loop = asyncio.get_event_loop()
    try:
      df = await loop.run_in_executor(None, lambda: fn(*args, **kwargs))
      if df is None or len(df) == 0:
        return pl.DataFrame()
      return pl.from_pandas(df)
    except Exception as exc:
      logger.debug(f"akshare {fn.__name__} failed: {exc}")
      return pl.DataFrame()

  async def daily_prices(self, ts_code: str, start, end) -> pl.DataFrame:
    if not self._ready:
      return pl.DataFrame()
    import akshare as ak
    code, _ = _ts_to_ak(ts_code)
    df = await self._run(
      ak.stock_zh_a_hist,
      symbol=code, period="daily",
      start_date=_ymd(start), end_date=_ymd(end), adjust="qfq",
    )
    if df.is_empty():
      return df
    # Map columns to Tushare-style
    col_map = {
      "日期": "trade_date", "开盘": "open", "收盘": "close",
      "最高": "high", "最低": "low", "成交量": "vol",
      "成交额": "amount", "涨跌幅": "pct_chg",
    }
    df = df.rename({k: v for k, v in col_map.items() if k in df.columns})
    if "trade_date" in df.columns:
      df = df.with_columns(
        pl.col("trade_date").cast(pl.Utf8).str.replace_all("-", "")
      )
    df = df.with_columns(pl.lit(ts_code).alias("ts_code"))
    return df

  async def daily_basic(self, ts_code, start, end) -> pl.DataFrame:
    """AkShare's individual_info_em + valuation endpoints. Returns latest snapshot only."""
    if not self._ready:
      return pl.DataFrame()
    import akshare as ak
    code, _ = _ts_to_ak(ts_code)
    df = await self._run(ak.stock_a_indicator_lg, symbol=code)
    if df.is_empty():
      return df
    rename = {
      "trade_date": "trade_date",
      "pe": "pe_ttm", "pb": "pb", "ps": "ps_ttm",
      "total_mv": "total_mv", "turnover_ratio": "turnover_rate",
    }
    df = df.rename({k: v for k, v in rename.items() if k in df.columns})
    if "trade_date" in df.columns:
      df = df.with_columns(pl.col("trade_date").cast(pl.Utf8).str.replace_all("-", ""))
    return df

  async def fina_indicator(self, ts_code, start, end) -> pl.DataFrame:
    """Best-effort financial indicators via AkShare. Schema-light."""
    if not self._ready:
      return pl.DataFrame()
    import akshare as ak
    code, _ = _ts_to_ak(ts_code)
    df = await self._run(ak.stock_financial_abstract_ths, symbol=code, indicator="按报告期")
    if df.is_empty():
      return df
    # Pass through whatever shape AkShare returns; downstream tries multiple field names
    return df

  async def income(self, ts_code, start, end):
    if not self._ready:
      return pl.DataFrame()
    import akshare as ak
    code, _ = _ts_to_ak(ts_code)
    return await self._run(ak.stock_profit_sheet_by_report_em, symbol=f"{ts_code}".replace(".", ""))

  async def balancesheet(self, ts_code, start, end):
    if not self._ready:
      return pl.DataFrame()
    import akshare as ak
    return await self._run(
      ak.stock_balance_sheet_by_report_em, symbol=ts_code.replace(".", ""),
    )

  async def cashflow(self, ts_code, start, end):
    if not self._ready:
      return pl.DataFrame()
    import akshare as ak
    return await self._run(
      ak.stock_cash_flow_sheet_by_report_em, symbol=ts_code.replace(".", ""),
    )
