"""Unit tests for EntityResolver."""

from __future__ import annotations

import pytest

from growthstock.tools.entity_resolver import EntityResolver, cheap_normalize


@pytest.fixture
async def resolver():
  r = EntityResolver()
  await r.ensure_loaded()
  return r


@pytest.mark.asyncio
async def test_alias_table_resolves_BOE_to_jingdongfang(resolver):
  c = await resolver.resolve("BOE")
  assert c is not None
  assert c.ts_code == "000725.SZ"


@pytest.mark.asyncio
async def test_alias_table_resolves_alternative_spellings(resolver):
  c1 = await resolver.resolve("京东方")
  c2 = await resolver.resolve("京东方A")
  c3 = await resolver.resolve("京东方科技集团")
  for c in (c1, c2, c3):
    assert c is not None and c.ts_code == "000725.SZ"


@pytest.mark.asyncio
async def test_returns_none_for_unknown(resolver):
  c = await resolver.resolve("某不存在公司名XYZ123")
  assert c is None


@pytest.mark.asyncio
async def test_caches_resolution(resolver):
  c1 = await resolver.resolve("中兴")
  c2 = await resolver.resolve("中兴")
  assert c1 is c2                          # same object — cache hit


def test_cheap_normalize_strips_suffixes():
  assert cheap_normalize("某公司股份有限公司") == "某公司"
  assert cheap_normalize("某集团") == "某"
