"""Unit tests for factor library."""

from __future__ import annotations

import asyncio

import polars as pl
import pytest

from growthstock.stages.stage1_hotspot.factors import FACTOR_REGISTRY
from growthstock.stages.stage1_hotspot.factor_synthesis import (
  compute_dynamic_weights,
  softmax_positive,
  synthesize_hot_score,
)
from growthstock.tools.market_data import get_market_service


@pytest.fixture
def snapshot():
  svc = get_market_service()
  return asyncio.run(svc.fetch_universe_snapshot("2026-06-10", universe_size_cap=40))


def test_all_factors_return_two_column_df(snapshot):
  for name, fn in FACTOR_REGISTRY.items():
    df = fn(snapshot)
    assert isinstance(df, pl.DataFrame), f"{name} not a DataFrame"
    assert "ts_code" in df.columns, f"{name} missing ts_code"
    assert name in df.columns, f"{name} missing self column"
    if not df.is_empty():
      values = df[name].to_list()
      assert all(isinstance(v, (int, float)) for v in values), f"{name} non-numeric"


def test_softmax_positive_basic():
  res = softmax_positive({"a": 0.1, "b": -0.05, "c": 0.2})
  assert pytest.approx(sum(res.values()), abs=1e-6) == 1.0
  assert res["b"] == 0.0


def test_dynamic_weights_fallback_to_static_when_no_history():
  static = {"momentum": 0.5, "earnings": 0.5}
  w = compute_dynamic_weights(ic_history=None,
                              enabled_factors=["momentum", "earnings"],
                              static_weights=static)
  assert pytest.approx(sum(w.values()), abs=1e-6) == 1.0


def test_synthesize_hot_score_min_max(snapshot):
  panels = {n: f(snapshot) for n, f in FACTOR_REGISTRY.items()}
  panels = {k: v for k, v in panels.items() if not v.is_empty()}
  if not panels:
    pytest.skip("empty panels — likely missing tushare token")
  weights = {k: 1.0 / len(panels) for k in panels}
  out = synthesize_hot_score(panels, weights, snapshot.universe)
  assert "hot_score" in out.columns
  vals = out["hot_score"].drop_nulls().to_list()
  if vals:
    assert min(vals) >= 0.0 - 1e-6
    assert max(vals) <= 100.0 + 1e-6
