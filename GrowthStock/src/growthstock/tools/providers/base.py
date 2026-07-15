"""Provider Protocol + chain orchestrator."""

from __future__ import annotations

from datetime import date
from typing import Protocol, runtime_checkable

import polars as pl

from growthstock.utils.logger import logger


@runtime_checkable
class DataProvider(Protocol):
  """Unified data interface. Implementations may return empty DF when API fails."""

  name: str

  async def daily_prices(
    self, ts_code: str, start: str | date, end: str | date,
  ) -> pl.DataFrame: ...

  async def daily_basic(
    self, ts_code: str, start: str | date, end: str | date,
  ) -> pl.DataFrame: ...

  async def fina_indicator(
    self, ts_code: str, start: str | date, end: str | date,
  ) -> pl.DataFrame: ...

  async def income(
    self, ts_code: str, start: str | date, end: str | date,
  ) -> pl.DataFrame: ...

  async def balancesheet(
    self, ts_code: str, start: str | date, end: str | date,
  ) -> pl.DataFrame: ...

  async def cashflow(
    self, ts_code: str, start: str | date, end: str | date,
  ) -> pl.DataFrame: ...


class ProviderChain:
  """Try providers in order. First non-empty result wins; logs which one served."""

  def __init__(self, providers: list[DataProvider]) -> None:
    self._providers = providers
    self._call_count: dict[str, int] = {p.name: 0 for p in providers}
    self._hit_count: dict[str, int] = {p.name: 0 for p in providers}

  async def _try(self, method: str, *args, **kwargs) -> pl.DataFrame:
    for p in self._providers:
      self._call_count[p.name] = self._call_count.get(p.name, 0) + 1
      try:
        fn = getattr(p, method)
        df = await fn(*args, **kwargs)
        if df is not None and not df.is_empty():
          self._hit_count[p.name] = self._hit_count.get(p.name, 0) + 1
          return df
      except Exception as exc:
        logger.debug(f"provider {p.name}.{method} error: {exc}")
    return pl.DataFrame()

  # ── facade methods ──────────────────────────────────────────
  async def daily_prices(self, ts_code, start, end):
    return await self._try("daily_prices", ts_code, start, end)

  async def daily_basic(self, ts_code, start, end):
    return await self._try("daily_basic", ts_code, start, end)

  async def fina_indicator(self, ts_code, start, end):
    return await self._try("fina_indicator", ts_code, start, end)

  async def income(self, ts_code, start, end):
    return await self._try("income", ts_code, start, end)

  async def balancesheet(self, ts_code, start, end):
    return await self._try("balancesheet", ts_code, start, end)

  async def cashflow(self, ts_code, start, end):
    return await self._try("cashflow", ts_code, start, end)

  def stats(self) -> dict[str, dict[str, int]]:
    return {
      p.name: {
        "calls": self._call_count.get(p.name, 0),
        "hits": self._hit_count.get(p.name, 0),
        "hit_rate": (self._hit_count.get(p.name, 0) / max(1, self._call_count.get(p.name, 0))),
      }
      for p in self._providers
    }


_chain: ProviderChain | None = None


def get_provider_chain() -> ProviderChain:
  """Default chain: Tushare primary, AkShare fallback."""
  global _chain
  if _chain is None:
    from growthstock.tools.providers.akshare_provider import AkShareProvider
    from growthstock.tools.providers.tushare_provider import TushareProvider

    _chain = ProviderChain([TushareProvider(), AkShareProvider()])
    logger.info(
      f"ProviderChain initialized: {' → '.join(p.name for p in _chain._providers)}"   # noqa: SLF001
    )
  return _chain
