"""Tushare provider — wraps the existing TushareClient."""

from __future__ import annotations

from datetime import date

import polars as pl

from growthstock.tools.tushare_client import date_to_str, get_tushare_client


class TushareProvider:
  name = "tushare"

  def _client(self):
    return get_tushare_client()

  async def daily_prices(self, ts_code: str, start: str | date, end: str | date) -> pl.DataFrame:
    if not self._client().is_ready():
      return pl.DataFrame()
    return await self._client().call(
      "daily", ts_code=ts_code, start_date=date_to_str(start), end_date=date_to_str(end),
    )

  async def daily_basic(self, ts_code, start, end):
    if not self._client().is_ready():
      return pl.DataFrame()
    return await self._client().call(
      "daily_basic", ts_code=ts_code,
      start_date=date_to_str(start), end_date=date_to_str(end),
    )

  async def fina_indicator(self, ts_code, start, end):
    if not self._client().is_ready():
      return pl.DataFrame()
    return await self._client().call(
      "fina_indicator", ts_code=ts_code,
      start_date=date_to_str(start), end_date=date_to_str(end),
    )

  async def income(self, ts_code, start, end):
    if not self._client().is_ready():
      return pl.DataFrame()
    return await self._client().call(
      "income", ts_code=ts_code,
      start_date=date_to_str(start), end_date=date_to_str(end),
    )

  async def balancesheet(self, ts_code, start, end):
    if not self._client().is_ready():
      return pl.DataFrame()
    return await self._client().call(
      "balancesheet", ts_code=ts_code,
      start_date=date_to_str(start), end_date=date_to_str(end),
    )

  async def cashflow(self, ts_code, start, end):
    if not self._client().is_ready():
      return pl.DataFrame()
    return await self._client().call(
      "cashflow", ts_code=ts_code,
      start_date=date_to_str(start), end_date=date_to_str(end),
    )
