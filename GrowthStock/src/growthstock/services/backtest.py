"""Backtest service — rolling rebalance driver shared by CLI and API.

Owns the rebalance-date generation, per-period pipeline invocation, and
``BacktestEngine`` wiring so CLI ``growthstock backtest`` and POST
``/api/v1/backtest`` differ only in how they present results.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from growthstock.backtest.engine import BacktestEngine, BacktestResult
from growthstock.graph import build_main_graph
from growthstock.schemas import Portfolio
from growthstock.services.pipeline import PipelineConfig, run_pipeline


# Frequency → calendar-day step. Aligned with prior CLI/API behavior.
_FREQ_STEP_DAYS: dict[str, int] = {
  "monthly": 30,
  "quarterly": 91,
}


@dataclass(frozen=True)
class BacktestConfig:
  start: date
  end: date
  frequency: str = "monthly"
  include_industries: tuple[str, ...] = ()
  top_industry: int = 3
  top_final: int = 10
  enable_council: bool = False
  enable_stage0: bool = True
  benchmark_ts_code: str = "000300.SH"

  def step_days(self) -> int:
    return _FREQ_STEP_DAYS.get(self.frequency, _FREQ_STEP_DAYS["monthly"])

  def rebalance_dates(self) -> list[date]:
    out: list[date] = []
    cur, step = self.start, self.step_days()
    while cur <= self.end:
      out.append(cur)
      cur = cur + timedelta(days=step)
    return out


# (rebalance_date, n_picks) — n_picks=0 means "no portfolio at this date".
OnPeriod = Callable[[date, int], None]


@dataclass
class BacktestRun:
  """Output of a backtest run including IC-tracking inputs.

  ``scored_per_date`` is the per-period factor table needed for IC persistence
  (used by ``backtest.ic_persist.persist_ic_from_backtest``).
  """

  result: BacktestResult
  scored_per_date: list[tuple[date, list[Any]]]


async def run_backtest(
  cfg: BacktestConfig,
  *,
  on_period: OnPeriod | None = None,
) -> BacktestRun:
  """Drive the rolling rebalance backtest.

  Raises ``ValueError`` when no portfolio could be generated across all
  rebalance dates so callers can surface a 422/aborted state cleanly.
  """
  graph = build_main_graph(use_checkpointer=False)
  portfolios_per_date: list[tuple[date, Portfolio]] = []
  scored_per_date: list[tuple[date, list[Any]]] = []

  for d in cfg.rebalance_dates():
    pipe_cfg = PipelineConfig(
      as_of_date=d.isoformat(),
      top_industry=cfg.top_industry,
      top_final=cfg.top_final,
      force_include_industries=tuple(cfg.include_industries),
      enable_council=cfg.enable_council,
      enable_stage0=cfg.enable_stage0,
      run_id=f"bt-{d.isoformat()}",
    )
    out = await run_pipeline(pipe_cfg, graph=graph)
    portfolios = out.get("portfolios") or {}
    port = portfolios.get("black_litterman") or portfolios.get("equal")
    n_picks = len(port.picks) if port and port.picks else 0
    if n_picks > 0:
      portfolios_per_date.append((d, port))
      scored_per_date.append((d, out.get("scored_upstreams") or []))
    if on_period is not None:
      on_period(d, n_picks)

  if not portfolios_per_date:
    raise ValueError("no portfolios generated")

  engine = BacktestEngine(benchmark_ts_code=cfg.benchmark_ts_code)
  result = await engine.run(portfolios_per_date, end_date=cfg.end)
  return BacktestRun(result=result, scored_per_date=scored_per_date)
