"""Enterprise data provider stubs.

These are intentionally empty — wire them up if you have credentials. Each one
already satisfies the `DataProvider` Protocol so you can drop them into
`ProviderChain` immediately after filling in the real API calls.
"""

from __future__ import annotations

from datetime import date

import polars as pl

from growthstock.utils.logger import logger


class DataYesProvider:
  """通联数据 — 企业级金融数据服务。需要付费 token + SDK。"""
  name = "datayes"

  def __init__(self, token: str | None = None) -> None:
    self.token = token
    if not token:
      logger.debug("DataYesProvider: no token; returning empty results")

  async def daily_prices(self, ts_code, start, end) -> pl.DataFrame:
    # TODO: implement via uqer / DataYes Mercury REST API.
    # endpoint example: https://api.wmcloud.com/data/v1/api/market/getMktEqud.json
    return pl.DataFrame()

  async def daily_basic(self, ts_code, start, end): return pl.DataFrame()
  async def fina_indicator(self, ts_code, start, end): return pl.DataFrame()
  async def income(self, ts_code, start, end): return pl.DataFrame()
  async def balancesheet(self, ts_code, start, end): return pl.DataFrame()
  async def cashflow(self, ts_code, start, end): return pl.DataFrame()


class WindProvider:
  """万得 Wind — 国内主流金融终端。需要本地 WindPy SDK 授权。"""
  name = "wind"

  def __init__(self) -> None:
    self._ready = False
    try:
      from WindPy import w                          # type: ignore
      w.start()
      self._ready = w.isconnected()
    except Exception:
      self._ready = False
      logger.debug("WindProvider: WindPy not available")

  async def daily_prices(self, ts_code, start, end) -> pl.DataFrame:
    # TODO: w.wsd(ts_code, "OPEN,HIGH,LOW,CLOSE,VOLUME,AMT,PCT_CHG", start, end)
    return pl.DataFrame()

  async def daily_basic(self, ts_code, start, end): return pl.DataFrame()
  async def fina_indicator(self, ts_code, start, end): return pl.DataFrame()
  async def income(self, ts_code, start, end): return pl.DataFrame()
  async def balancesheet(self, ts_code, start, end): return pl.DataFrame()
  async def cashflow(self, ts_code, start, end): return pl.DataFrame()


class IFinDProvider:
  """同花顺 iFinD — 同花顺金融数据服务。需要付费授权。"""
  name = "ifind"

  def __init__(self) -> None:
    self._ready = False
    try:
      from iFinDPy import THS_iFinDLogin             # type: ignore
      logger.debug("IFinDProvider: SDK detected")
      self._ready = True
    except Exception:
      logger.debug("IFinDProvider: iFinDPy not available")

  async def daily_prices(self, ts_code, start, end) -> pl.DataFrame:
    # TODO: THS_HistoryQuotes(ts_code, "open;high;low;close;volume;amount;changeRatio", ...)
    return pl.DataFrame()

  async def daily_basic(self, ts_code, start, end): return pl.DataFrame()
  async def fina_indicator(self, ts_code, start, end): return pl.DataFrame()
  async def income(self, ts_code, start, end): return pl.DataFrame()
  async def balancesheet(self, ts_code, start, end): return pl.DataFrame()
  async def cashflow(self, ts_code, start, end): return pl.DataFrame()
