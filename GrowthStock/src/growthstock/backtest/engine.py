"""Rolling rebalance backtest engine.

Inputs:
  - Series of as_of dates (rebalance days)
  - For each date: a Portfolio (from Stage 4) with weights + ts_codes

Computes:
  - Daily NAV between rebalance dates using real Tushare daily prices
  - Benchmark NAV (沪深300 by default)
  - Total return / Annual return / Sharpe / Max drawdown / Information ratio
  - Turnover per rebalance

Outputs a BacktestResult — JSON-serializable.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl

from growthstock.schemas import Portfolio
from growthstock.tools.financials import (
  fetch_benchmark_prices,
  fetch_daily_prices,
)
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


@dataclass
class BacktestResult:
  start_date: date
  end_date: date
  rebalance_dates: list[date]

  portfolio_nav: list[tuple[date, float]] = field(default_factory=list)
  benchmark_nav: list[tuple[date, float]] = field(default_factory=list)

  total_return: float = 0.0
  benchmark_return: float = 0.0
  annual_return: float = 0.0
  annual_vol: float = 0.0
  sharpe: float = 0.0
  max_drawdown: float = 0.0
  information_ratio: float = 0.0
  hit_rate_vs_benchmark: float = 0.0       # % rebalance periods beating benchmark
  avg_turnover: float = 0.0

  per_period_returns: list[dict[str, Any]] = field(default_factory=list)


async def _load_prices(ts_codes: list[str], start: date, end: date) -> dict[str, pl.DataFrame]:
  """Pull daily prices for each code within window."""
  pad_end = end + timedelta(days=5)
  out: dict[str, pl.DataFrame] = {}
  sem = asyncio.Semaphore(6)

  async def _one(t):
    async with sem:
      lookback = max(60, (pad_end - start).days + 30)
      df = await fetch_daily_prices(t, pad_end.isoformat(), lookback_days=lookback)
      out[t] = df

  await asyncio.gather(*[_one(t) for t in ts_codes])
  return out


def _parsed_dates(df: pl.DataFrame, start: date, end: date) -> pl.DataFrame:
  """Lazy: select (d:Date, pct_chg:Float64) within window; sorted ascending."""
  return (
    df.lazy()
      .select([
        pl.col("trade_date").cast(pl.Utf8).str.strptime(
          pl.Date, "%Y%m%d", strict=False
        ).alias("d"),
        pl.col("pct_chg").cast(pl.Float64),
      ])
      .drop_nulls("d")
      .filter((pl.col("d") >= start) & (pl.col("d") <= end))
      .sort("d")
      .collect()
  )


def _daily_nav_for_portfolio(
  weights: dict[str, float],
  prices: dict[str, pl.DataFrame],
  start: date,
  end: date,
) -> list[tuple[date, float]]:
  """Compound the weighted daily returns into a NAV series (start NAV=1.0).

  Vectorized: one strptime + group_by per portfolio segment instead of
  ``iter_rows`` per row. Date axis derived from the first non-empty stock to
  match the original behavior (a stock with no row on a given date contributes
  zero to that day's return).
  """
  # 1. Anchor date axis on the first stock with data within the window.
  date_axis: pl.Series | None = None
  for _t, df in prices.items():
    if df.is_empty() or "trade_date" not in df.columns:
      continue
    parsed = _parsed_dates(df, start, end)
    if not parsed.is_empty():
      date_axis = parsed["d"]
      break
  if date_axis is None or date_axis.is_empty():
    return []

  # 2. Per-stock weighted return contribution, stacked tall.
  pieces: list[pl.LazyFrame] = []
  for t, w in weights.items():
    df = prices.get(t)
    if df is None or df.is_empty() or "pct_chg" not in df.columns:
      continue
    pieces.append(
      df.lazy()
        .select([
          pl.col("trade_date").cast(pl.Utf8).str.strptime(
            pl.Date, "%Y%m%d", strict=False
          ).alias("d"),
          (pl.col("pct_chg").cast(pl.Float64).fill_null(0.0) / 100.0 * w).alias("contrib"),
        ])
        .drop_nulls("d")
        .filter((pl.col("d") >= start) & (pl.col("d") <= end))
    )
  if not pieces:
    return []

  daily = (
    pl.concat(pieces)
      .group_by("d")
      .agg(pl.col("contrib").sum().alias("daily_ret"))
      .collect()
  )

  # 3. Align onto canonical axis; missing dates → 0 return.
  aligned = (
    pl.DataFrame({"d": date_axis})
      .join(daily, on="d", how="left")
      .with_columns(pl.col("daily_ret").fill_null(0.0))
      .sort("d")
  )

  rets = aligned["daily_ret"].to_numpy()
  nav = np.cumprod(1.0 + rets)
  return list(zip(aligned["d"].to_list(), nav.tolist()))


def _benchmark_nav(bench_df: pl.DataFrame, start: date, end: date) -> list[tuple[date, float]]:
  if bench_df.is_empty():
    return []
  df = _parsed_dates(bench_df, start, end)
  if df.is_empty():
    return []
  rets = (df["pct_chg"].fill_null(0.0).to_numpy()) / 100.0
  nav = np.cumprod(1.0 + rets)
  return list(zip(df["d"].to_list(), nav.tolist()))


def _stats(nav: list[tuple[date, float]], bench: list[tuple[date, float]]) -> dict[str, float]:
  if len(nav) < 2:
    return {"total_return": 0.0, "annual_return": 0.0, "annual_vol": 0.0,
            "sharpe": 0.0, "max_drawdown": 0.0, "information_ratio": 0.0,
            "benchmark_return": 0.0}
  prices = np.array([v for _, v in nav])
  rets = np.diff(prices) / prices[:-1]
  total_ret = prices[-1] / prices[0] - 1.0
  years = max(len(rets) / 252.0, 0.01)
  annual_ret = (1 + total_ret) ** (1 / years) - 1
  annual_vol = float(np.std(rets) * np.sqrt(252))
  sharpe = (annual_ret - 0.025) / (annual_vol + 1e-9)
  peak = np.maximum.accumulate(prices)
  dd = np.min((prices - peak) / peak)
  bench_ret = bench[-1][1] / bench[0][1] - 1.0 if len(bench) >= 2 else 0.0

  # IR = (port_ret - bench_ret) / tracking_error
  if len(bench) == len(nav):
    bench_arr = np.array([v for _, v in bench])
    bench_rets = np.diff(bench_arr) / bench_arr[:-1]
    excess = rets - bench_rets
    ir = float(np.mean(excess) / (np.std(excess) + 1e-9) * np.sqrt(252))
  else:
    ir = 0.0

  return {
    "total_return": float(total_ret),
    "annual_return": float(annual_ret),
    "annual_vol": float(annual_vol),
    "sharpe": float(sharpe),
    "max_drawdown": float(abs(dd)),
    "information_ratio": ir,
    "benchmark_return": float(bench_ret),
  }


def _turnover(prev: dict[str, float], curr: dict[str, float]) -> float:
  keys = set(prev) | set(curr)
  return float(sum(abs(curr.get(k, 0) - prev.get(k, 0)) for k in keys) / 2.0)


class BacktestEngine:
  """Lightweight rolling backtest. One Portfolio per rebalance date."""

  def __init__(self, benchmark_ts_code: str = "000300.SH") -> None:
    self.benchmark = benchmark_ts_code

  async def run(
    self,
    portfolio_per_date: list[tuple[date, Portfolio]],
    *,
    end_date: date | None = None,
  ) -> BacktestResult:
    if not portfolio_per_date:
      raise ValueError("no rebalance dates provided")
    portfolio_per_date = sorted(portfolio_per_date, key=lambda x: x[0])
    start = portfolio_per_date[0][0]
    end = end_date or (portfolio_per_date[-1][0] + timedelta(days=90))

    # Gather all unique ts_codes across all portfolios
    all_codes: set[str] = set()
    for _d, port in portfolio_per_date:
      for p in port.picks:
        all_codes.add(p.ts_code)
    logger.info(f"backtest: {len(all_codes)} unique codes, "
                f"{len(portfolio_per_date)} rebalance dates, {start} → {end}")

    prices = await _load_prices(list(all_codes), start, end)
    bench = await fetch_benchmark_prices(
      self.benchmark, end.isoformat(),
      lookback_days=max(60, (end - start).days + 30),
    )

    full_nav: list[tuple[date, float]] = []
    per_period: list[dict[str, Any]] = []
    prev_weights: dict[str, float] = {}
    rebalance_dates = [d for d, _ in portfolio_per_date]

    for i, (rb_date, port) in enumerate(portfolio_per_date):
      weights = {p.ts_code: p.target_weight for p in port.picks}
      seg_end = (
        portfolio_per_date[i + 1][0] if i + 1 < len(portfolio_per_date)
        else end
      )
      segment = _daily_nav_for_portfolio(weights, prices, rb_date, seg_end)
      if segment:
        # Stitch NAV: scale segment to continue from previous full_nav tail
        if full_nav:
          base = full_nav[-1][1]
          first_val = segment[0][1]
          adjusted = [(d, v / first_val * base) for d, v in segment]
          full_nav.extend(adjusted[1:])
        else:
          full_nav.extend(segment)
        period_ret = segment[-1][1] / segment[0][1] - 1.0
      else:
        period_ret = 0.0

      turnover = _turnover(prev_weights, weights)
      per_period.append({
        "rebalance_date": rb_date.isoformat(),
        "period_return": period_ret,
        "turnover": turnover,
        "n_holdings": len(weights),
      })
      prev_weights = weights

    bench_nav = _benchmark_nav(bench, start, end)
    stats = _stats(full_nav, bench_nav)

    hits = sum(1 for p in per_period if p["period_return"] > 0)
    hit_rate = hits / len(per_period) if per_period else 0.0
    avg_turnover = float(np.mean([p["turnover"] for p in per_period])) if per_period else 0.0

    return BacktestResult(
      start_date=start, end_date=end,
      rebalance_dates=rebalance_dates,
      portfolio_nav=full_nav,
      benchmark_nav=bench_nav,
      total_return=stats["total_return"],
      benchmark_return=stats["benchmark_return"],
      annual_return=stats["annual_return"],
      annual_vol=stats["annual_vol"],
      sharpe=stats["sharpe"],
      max_drawdown=stats["max_drawdown"],
      information_ratio=stats["information_ratio"],
      hit_rate_vs_benchmark=hit_rate,
      avg_turnover=avg_turnover,
      per_period_returns=per_period,
    )


# Keep an importable type marker
_ = to_date
