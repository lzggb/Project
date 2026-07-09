"""Verify TushareClient enforces global concurrency limit.

Regression test for the connection-storm bug fixed on 2026-07-09 where
concurrent asyncio.gather over 21+ industries × 8 threads/industry led to
60+ simultaneous SYN_SENT TCP connections, hanging pipeline runs mid-Stage 3.
"""

from __future__ import annotations

import asyncio
import time

import polars as pl
import pytest

from growthstock.tools import tushare_client as tc_mod
from growthstock.tools.tushare_client import TushareClient


class _FakePro:
  """Mock tushare pro_api that records concurrent in-flight calls."""

  def __init__(self, tracker: dict) -> None:
    self.tracker = tracker

  def __getattr__(self, name: str):
    def _fn(**params):
      self.tracker["in_flight"] += 1
      self.tracker["peak"] = max(self.tracker["peak"], self.tracker["in_flight"])
      time.sleep(0.2)                               # simulate network latency
      self.tracker["in_flight"] -= 1
      import pandas as pd
      return pd.DataFrame({"x": [1]})
    return _fn


def _make_client(max_concurrent: int, tracker: dict) -> TushareClient:
  client = TushareClient(
    tokens=["tok"],
    _max_concurrent=max_concurrent,
    _min_interval=0.0,                              # disable per-call throttle so
                                                    # semaphore is the sole gate
  )
  # bypass real tushare SDK init
  fake = _FakePro(tracker)
  client._pro_clients = {"tok": fake}
  import itertools
  client._round_robin = itertools.cycle(["tok"])
  return client


@pytest.mark.asyncio
async def test_semaphore_caps_concurrent_calls():
  """50 concurrent .call() invocations must not exceed max_concurrent inflight."""
  tracker = {"in_flight": 0, "peak": 0}
  client = _make_client(max_concurrent=8, tracker=tracker)

  await asyncio.gather(*[client.call("daily", ts_code=f"{i}.SH") for i in range(50)])

  assert tracker["peak"] <= 8, f"peak concurrent {tracker['peak']} exceeded 8"
  assert tracker["peak"] >= 4, "expected some real concurrency, got sequential"


@pytest.mark.asyncio
async def test_semaphore_default_env_override():
  """TUSHARE_MAX_CONCURRENT env var should override default."""
  import os
  os.environ["TUSHARE_MAX_CONCURRENT"] = "3"
  try:
    tracker = {"in_flight": 0, "peak": 0}
    # rely on env-driven default (client created without _max_concurrent arg)
    client = TushareClient(tokens=["tok"], _min_interval=0.0)
    assert client._max_concurrent == 3
    client._pro_clients = {"tok": _FakePro(tracker)}
    import itertools
    client._round_robin = itertools.cycle(["tok"])

    await asyncio.gather(*[client.call("daily") for _ in range(15)])
    assert tracker["peak"] <= 3
  finally:
    os.environ.pop("TUSHARE_MAX_CONCURRENT", None)


@pytest.mark.asyncio
async def test_rate_lock_no_deadlock_on_retry():
  """Retry path (rate-limit exception) must not deadlock the rate_lock."""
  tracker = {"in_flight": 0, "peak": 0, "calls": 0}

  class _RateLimitedThenOK:
    def __getattr__(self, name):
      def _fn(**params):
        tracker["calls"] += 1
        if tracker["calls"] == 1:
          raise RuntimeError("抽取频率过快")            # matches rate-limit branch
        import pandas as pd
        return pd.DataFrame({"x": [1]})
      return _fn

  client = TushareClient(tokens=["tok"], _max_concurrent=4, _min_interval=0.0)
  client._pro_clients = {"tok": _RateLimitedThenOK()}
  import itertools
  client._round_robin = itertools.cycle(["tok"])

  # Should retry once and succeed — must NOT hang.
  result = await asyncio.wait_for(client.call("daily", retries=3), timeout=30.0)
  assert not result.is_empty()
  assert tracker["calls"] == 2                       # 1 failure + 1 success


def test_load_max_concurrent_clamps_bounds(monkeypatch):
  """Ensure env var parsing enforces [1, 64] range."""
  monkeypatch.setenv("TUSHARE_MAX_CONCURRENT", "0")
  assert tc_mod._load_max_concurrent() == 1

  monkeypatch.setenv("TUSHARE_MAX_CONCURRENT", "1000")
  assert tc_mod._load_max_concurrent() == 64

  monkeypatch.setenv("TUSHARE_MAX_CONCURRENT", "not-an-int")
  assert tc_mod._load_max_concurrent() == tc_mod.DEFAULT_MAX_CONCURRENT

  monkeypatch.delenv("TUSHARE_MAX_CONCURRENT", raising=False)
  assert tc_mod._load_max_concurrent() == tc_mod.DEFAULT_MAX_CONCURRENT
