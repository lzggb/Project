"""Unit tests for market regime detection (S3.P0.5)."""

from __future__ import annotations

from datetime import date

import pytest

from growthstock.tools.market_regime import (
  MarketRegime,
  _compute_score,
  _piecewise,
)


def test_piecewise_clamps_below_first_breakpoint():
  assert _piecewise(-1.0, [(-0.05, 0.20), (0.0, 0.50), (0.05, 0.80)]) == 0.20


def test_piecewise_clamps_above_last_breakpoint():
  assert _piecewise(1.0, [(-0.05, 0.20), (0.0, 0.50), (0.05, 0.80)]) == 0.80


def test_piecewise_interpolates_linearly():
  # mid-segment value
  assert _piecewise(0.025, [(0.0, 0.50), (0.05, 0.80)]) == pytest.approx(0.65)


def test_regime_score_bull():
  # price 10% above MA200 + MA200 trending up 5% over 60d → strong bull
  s = _compute_score(price_vs_ma200=0.10, slope_60d=0.05)
  assert s >= 0.80


def test_regime_score_bear():
  # price 10% below MA200 + MA200 falling 5% over 60d → bear
  s = _compute_score(price_vs_ma200=-0.10, slope_60d=-0.05)
  assert s <= 0.20


def test_regime_score_neutral():
  # exactly at MA200 + flat slope → neutral
  s = _compute_score(price_vs_ma200=0.0, slope_60d=0.0)
  assert 0.45 <= s <= 0.55


def test_regime_label_thresholds():
  bull = MarketRegime(
    as_of=date(2026, 1, 1), benchmark="000300.SH",
    regime_score=0.85, price_vs_ma200=0.10, ma200_slope_60d=0.05,
    data_completeness=0.95,
  )
  bear = MarketRegime(
    as_of=date(2026, 1, 1), benchmark="000300.SH",
    regime_score=0.15, price_vs_ma200=-0.10, ma200_slope_60d=-0.05,
    data_completeness=0.95,
  )
  neutral = MarketRegime(
    as_of=date(2026, 1, 1), benchmark="000300.SH",
    regime_score=0.50, price_vs_ma200=0.0, ma200_slope_60d=0.0,
    data_completeness=0.95,
  )
  assert bull.label == "bull"
  assert bear.label == "bear"
  assert neutral.label == "neutral"
