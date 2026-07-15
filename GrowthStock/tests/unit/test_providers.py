"""Unit tests for provider abstraction + chain ordering."""

from __future__ import annotations

import polars as pl
import pytest

from growthstock.tools.providers.base import DataProvider, ProviderChain


class _DummyEmpty:
  name = "dummy_empty"
  async def daily_prices(self, *a, **k): return pl.DataFrame()
  async def daily_basic(self, *a, **k): return pl.DataFrame()
  async def fina_indicator(self, *a, **k): return pl.DataFrame()
  async def income(self, *a, **k): return pl.DataFrame()
  async def balancesheet(self, *a, **k): return pl.DataFrame()
  async def cashflow(self, *a, **k): return pl.DataFrame()


class _DummyOk:
  name = "dummy_ok"
  async def daily_prices(self, *a, **k):
    return pl.DataFrame({"ts_code": ["x"], "close": [10.0]})
  async def daily_basic(self, *a, **k): return pl.DataFrame()
  async def fina_indicator(self, *a, **k):
    return pl.DataFrame({"end_date": ["20251231"], "roe": [12.5]})
  async def income(self, *a, **k): return pl.DataFrame()
  async def balancesheet(self, *a, **k): return pl.DataFrame()
  async def cashflow(self, *a, **k): return pl.DataFrame()


@pytest.mark.asyncio
async def test_provider_chain_uses_first_non_empty():
  chain = ProviderChain([_DummyEmpty(), _DummyOk()])
  df = await chain.fina_indicator("x", "20240101", "20251231")
  assert not df.is_empty()
  assert "roe" in df.columns


@pytest.mark.asyncio
async def test_provider_chain_stats_track_hits():
  chain = ProviderChain([_DummyEmpty(), _DummyOk()])
  await chain.fina_indicator("x", "s", "e")
  s = chain.stats()
  assert s["dummy_empty"]["calls"] == 1
  assert s["dummy_empty"]["hits"] == 0
  assert s["dummy_ok"]["calls"] == 1
  assert s["dummy_ok"]["hits"] == 1


def test_protocol_isinstance_check():
  assert isinstance(_DummyOk(), DataProvider)


def test_enterprise_stubs_load_and_satisfy_protocol():
  from growthstock.tools.providers.enterprise_stubs import (
    DataYesProvider, IFinDProvider, WindProvider,
  )
  for cls in (DataYesProvider, IFinDProvider, WindProvider):
    inst = cls() if cls is not DataYesProvider else cls(token=None)
    assert hasattr(inst, "daily_prices")
    assert hasattr(inst, "fina_indicator")
