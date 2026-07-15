"""Unit tests for LLM mock fallback layer."""

from __future__ import annotations

import json
import os

import pytest

from growthstock.tools.llm_mock import generate_mock
from growthstock.tools.llm_provider import LLMProvider, reset_llm_provider


def test_mock_supply_chain_returns_valid_json():
  prompt = "【公司】中际旭创 (300308.SZ) 【行业】光模块 ... upstream_segments ... key_companies"
  text = generate_mock("you are analyst", prompt)
  data = json.loads(text)
  assert "upstream_segments" in data
  assert len(data["upstream_segments"]) >= 1


def test_mock_council_bull_returns_score():
  prompt = "你是顶级券商首席分析师... bull_score core_theses confidence"
  text = generate_mock("sys", prompt)
  data = json.loads(text)
  assert 0 <= data["bull_score"] <= 100


def test_mock_supervisor_returns_llm_score_and_thesis():
  prompt = "综合 5 位研究员... llm_score thesis disagreement_score"
  text = generate_mock("sys", prompt)
  data = json.loads(text)
  assert "llm_score" in data
  assert "thesis" in data


def test_mock_is_deterministic():
  prompt = "bull_score core_theses 公司A"
  a = generate_mock("s", prompt)
  b = generate_mock("s", prompt)
  assert a == b


@pytest.mark.asyncio
async def test_llm_provider_mock_mode_works_without_key():
  reset_llm_provider()
  os.environ["LLM_MOCK"] = "true"
  from growthstock.tools.llm_provider import get_llm_provider

  provider = get_llm_provider()
  assert provider.mock_mode is True
  text, stats = await provider.complete(
    system="you are analyst",
    user="bull_score core_theses confidence ...",
    tier="haiku",
  )
  data = json.loads(text)
  assert "bull_score" in data
  assert stats.model.startswith("mock::")
  os.environ.pop("LLM_MOCK", None)
  reset_llm_provider()
