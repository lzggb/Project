"""Shared pytest fixtures."""

from __future__ import annotations

import asyncio
import os
from datetime import date
from pathlib import Path

import pytest

# Ensure offline-safe defaults before any growthstock imports
os.environ.setdefault("ANTHROPIC_API_KEY", "")
os.environ.setdefault("TUSHARE_TOKEN", "")


@pytest.fixture(scope="session")
def event_loop():
  loop = asyncio.new_event_loop()
  yield loop
  loop.close()


@pytest.fixture
def as_of() -> str:
  return "2026-06-10"


@pytest.fixture
def synthetic_snapshot(as_of: str):
  """Pre-built MarketSnapshot via the offline path."""
  from growthstock.tools.market_data import get_market_service

  svc = get_market_service()
  return asyncio.get_event_loop().run_until_complete(
    svc.fetch_universe_snapshot(as_of, universe_size_cap=60)
  )
