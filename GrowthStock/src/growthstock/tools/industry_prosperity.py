"""Industry prosperity — composite of (consensus EPS revisions, PMI, futures).

For MVP we approximate by aggregating Tushare data:
  - Consensus EPS YoY: average of revenue YoY across listed peers in same SW L2
  - "PMI-like": derived from same peer aggregate (proxy)
  - Futures: not via Tushare default — placeholder synthetic
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date

import numpy as np

from growthstock.tools.cache import get_cache
from growthstock.tools.financials import fetch_fina_indicator
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


@dataclass
class IndustryProsperity:
  industry: str
  as_of: date
  consensus_growth_yoy: float = 0.0
  pmi_yoy: float = 0.0
  futures_price_yoy: float = 0.0
  composite_growth: float = 0.0
  data_completeness: float = 0.0


def _hash(*parts: str) -> int:
  return int(hashlib.sha1("::".join(parts).encode()).hexdigest()[:8], 16)


async def fetch_industry_prosperity(
  industry: str, as_of: str | date, *, peers: list[str] | None = None,
) -> IndustryProsperity:
  """Real or synthetic prosperity. `peers` is a list of representative ts_codes."""
  as_of_d = to_date(as_of)
  cache = get_cache()
  key = {"industry": industry, "as_of": str(as_of_d), "n_peers": len(peers or [])}
  cached = await cache.get_obj("prosperity", key, ttl=24 * 3600)
  if cached is not None:
    return cached

  consensus = 0.0
  completeness = 0.0
  if peers:
    # Aggregate revenue YoY across peers from fina_indicator
    yoy_values = []
    for code in peers[:8]:
      df = await fetch_fina_indicator(code, as_of_d, lookback_years=2)
      if df.is_empty() or "or_yoy" not in df.columns:
        continue
      values = df["or_yoy"].drop_nulls().to_list()
      if values:
        yoy_values.append(float(values[0]) / 100.0)
    if yoy_values:
      consensus = float(np.median(yoy_values))
      completeness = min(1.0, len(yoy_values) / 5)

  # Synthetic for PMI / futures (no public free source via Tushare)
  rng = np.random.default_rng(_hash("prosperity", industry, as_of_d.isoformat()))
  pmi = float(rng.normal(0.05, 0.10))
  futures = float(rng.normal(0.10, 0.25))

  composite = 0.6 * consensus + 0.25 * pmi + 0.15 * futures
  result = IndustryProsperity(
    industry=industry, as_of=as_of_d,
    consensus_growth_yoy=consensus,
    pmi_yoy=pmi,
    futures_price_yoy=futures,
    composite_growth=composite,
    data_completeness=max(completeness, 0.3),
  )
  await cache.set_obj("prosperity", key, result)
  logger.debug(f"prosperity {industry}: composite={composite:.3f} (peers={len(peers or [])})")
  return result
