"""Unit tests for backtest engine + Brinson attribution."""

from __future__ import annotations

from datetime import date

from growthstock.backtest.brinson import brinson_attribution


def test_brinson_sums_to_total_active():
  pw = {"光模块": 0.4, "电池": 0.3, "其他": 0.3}
  bw = {"光模块": 0.2, "电池": 0.2, "其他": 0.6}
  pr = {"光模块": 0.20, "电池": 0.10, "其他": 0.05}
  br = {"光模块": 0.15, "电池": 0.08, "其他": 0.04}
  res = brinson_attribution(pw, pr, bw, br)

  # Total active = port_ret - bench_ret
  port_ret = sum(pw[k] * pr[k] for k in pw)
  bench_ret = sum(bw[k] * br[k] for k in bw)
  assert abs((port_ret - bench_ret) - res.total_active) < 1e-9
  assert abs(res.total_active - (res.allocation + res.selection + res.interaction)) < 1e-9


def test_brinson_allocation_positive_when_overweight_hot_industry():
  # 光模块 涨得多,我们超配了 → allocation 应该正贡献
  pw = {"光模块": 0.6, "其他": 0.4}
  bw = {"光模块": 0.2, "其他": 0.8}
  pr = {"光模块": 0.20, "其他": 0.05}
  br = {"光模块": 0.20, "其他": 0.05}        # same picks → no selection
  res = brinson_attribution(pw, pr, bw, br)
  assert res.allocation > 0
  assert abs(res.selection) < 1e-9


def test_brinson_selection_when_picking_winners():
  # 同行业权重,但选股选到了更好的标的
  pw = {"光模块": 0.5, "其他": 0.5}
  bw = {"光模块": 0.5, "其他": 0.5}
  pr = {"光模块": 0.30, "其他": 0.05}
  br = {"光模块": 0.10, "其他": 0.05}
  res = brinson_attribution(pw, pr, bw, br)
  assert res.selection > 0
  assert abs(res.allocation) < 1e-9


def test_engine_module_imports():
  """Lightweight import-only smoke (network IO not exercised in unit tests)."""
  from growthstock.backtest.engine import BacktestEngine, BacktestResult
  engine = BacktestEngine(benchmark_ts_code="000300.SH")
  assert engine.benchmark == "000300.SH"
  result = BacktestResult(
    start_date=date(2024, 1, 1), end_date=date(2024, 6, 1),
    rebalance_dates=[date(2024, 1, 1)],
  )
  assert result.start_date == date(2024, 1, 1)
