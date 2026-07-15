"""Unit tests for SQLite LLM cache + batch_complete_json."""

from __future__ import annotations

import os

import pytest

from growthstock.tools.llm_cache_sqlite import SqliteLLMCache, make_key
from growthstock.tools.llm_provider import reset_llm_provider


def test_make_key_deterministic():
  a = make_key("haiku", "sys A", "user A")
  b = make_key("haiku", "sys A", "user A")
  c = make_key("haiku", "sys A", "user B")
  assert a == b
  assert a != c


def test_set_get_roundtrip(tmp_path):
  cache = SqliteLLMCache(path=tmp_path / "test.db")
  k = make_key("haiku", "s", "u")
  cache.set(k, tier="haiku", model="claude-haiku", response="hello",
            input_tokens=10, output_tokens=5, cost_usd=0.01)
  hit = cache.get(k)
  assert hit is not None
  assert hit.response == "hello"
  assert hit.input_tokens == 10
  assert hit.cost_usd == 0.01


def test_ttl_expiration(tmp_path):
  cache = SqliteLLMCache(path=tmp_path / "test.db")
  k = make_key("haiku", "s", "u2")
  cache.set(k, tier="haiku", model="m", response="x")
  assert cache.get(k, ttl_seconds=60) is not None
  # Force expiry by setting ttl to 0
  assert cache.get(k, ttl_seconds=0) is None


def test_purge_expired(tmp_path):
  cache = SqliteLLMCache(path=tmp_path / "test.db")
  for i in range(5):
    cache.set(make_key("h", "s", f"u{i}"), tier="h", model="m", response="x")
  n = cache.purge_expired(ttl_seconds=0)
  assert n == 5


def test_stats_grouped_by_tier(tmp_path):
  cache = SqliteLLMCache(path=tmp_path / "test.db")
  cache.set(make_key("haiku", "s", "u1"), tier="haiku", model="m", response="x",
            input_tokens=10, output_tokens=5, cost_usd=0.01)
  cache.set(make_key("sonnet", "s", "u2"), tier="sonnet", model="m", response="y",
            input_tokens=100, output_tokens=20, cost_usd=0.30)
  stats = cache.stats()
  assert stats["total_rows"] == 2
  assert "haiku" in stats["by_tier"]
  assert stats["by_tier"]["sonnet"]["cost_usd"] > 0


@pytest.mark.asyncio
async def test_batch_complete_json_uses_concurrency():
  reset_llm_provider()
  os.environ["LLM_MOCK"] = "true"
  from growthstock.tools.llm_provider import get_llm_provider

  provider = get_llm_provider()
  requests = [
    {"system": "s", "user": f"bull_score core_theses confidence stock-{i}"}
    for i in range(6)
  ]
  results = await provider.batch_complete_json(requests, tier="haiku")
  assert len(results) == 6
  for data, stats in results:
    assert "bull_score" in data
  os.environ.pop("LLM_MOCK", None)
  reset_llm_provider()
