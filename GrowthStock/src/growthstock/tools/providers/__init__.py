"""Pluggable data provider layer.

Each provider implements the `DataProvider` Protocol. The `ProviderChain`
tries them in order — first one returning non-empty data wins. This lets us:
  - Default to Tushare (good coverage, paid)
  - Fall back to AkShare (free) when Tushare quota is exhausted
  - Plug in DataYes / Wind / iFinD for enterprise deployments
"""

from growthstock.tools.providers.base import DataProvider, ProviderChain
from growthstock.tools.providers.akshare_provider import AkShareProvider
from growthstock.tools.providers.tushare_provider import TushareProvider

__all__ = ["DataProvider", "ProviderChain", "AkShareProvider", "TushareProvider"]
