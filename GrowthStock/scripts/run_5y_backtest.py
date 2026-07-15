#!/usr/bin/env python
"""5-year backtest (2020-01 → 2025-12) with monthly rebalance.

Outputs:
  reports/backtest_5y/<timestamp>/result.json
  reports/backtest_5y/<timestamp>/report.html
  reports/backtest_5y/<timestamp>/brinson.json

Usage:
  .venv/bin/python scripts/run_5y_backtest.py \\
      --start 2020-01-01 --end 2025-12-31 \\
      --industries 光模块 储能 电池 人形机器人 半导体
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

# Allow running directly via `python scripts/run_5y_backtest.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from growthstock.backtest.brinson import brinson_attribution
from growthstock.backtest.engine import BacktestEngine
from growthstock.backtest.reporter import render_html_report, save_json_report
from growthstock.graph import build_main_graph
from growthstock.utils.logger import logger


def _parse_args() -> argparse.Namespace:
  ap = argparse.ArgumentParser()
  ap.add_argument("--start", default="2020-01-01")
  ap.add_argument("--end", default="2025-12-31")
  ap.add_argument("--freq", choices=["monthly", "quarterly"], default="monthly")
  ap.add_argument("--industries", nargs="*",
                  default=["光模块", "储能", "电池", "人形机器人", "半导体"])
  ap.add_argument("--mock-llm", action="store_true", default=True)
  ap.add_argument("--output-dir", default=None)
  return ap.parse_args()


async def _generate_portfolios(
  rebalance_dates: list, force_inds: list[str],
) -> list[tuple]:
  graph = build_main_graph(use_checkpointer=False)
  portfolios: list[tuple] = []
  total = len(rebalance_dates)
  for i, d in enumerate(rebalance_dates, 1):
    t0 = time.time()
    state = {
      "as_of_date": d.isoformat(),
      "top_n_industry": 3, "top_n_final": 10,
      "user_constraints": {},
      "enable_council": False, "enable_stage0": False,
      "enable_stage2": True, "enable_stage3": True, "enable_stage4": True,
      "force_include_industries": list(force_inds),
      "raw_signals": [], "interpreted_signals": [], "messages": [], "costs": [],
    }
    try:
      out = await graph.ainvoke(state, config={"recursion_limit": 200})
    except Exception as exc:
      logger.warning(f"[{i}/{total}] {d}: pipeline failed: {exc}")
      continue
    ports = out.get("portfolios") or {}
    port = ports.get("black_litterman") or ports.get("equal")
    if port and port.picks:
      portfolios.append((d, port))
      elapsed = time.time() - t0
      print(f"[{i:>3}/{total}] {d.isoformat()} → {len(port.picks)} picks "
            f"({elapsed:.1f}s, E[r]={port.expected_return:.2%})")
    else:
      print(f"[{i:>3}/{total}] {d.isoformat()} → no picks")
  return portfolios


def _industry_brinson(
  port_state: list[tuple], engine_result,
):
  """Aggregate cross-period industry weights/returns for Brinson."""
  # Aggregate portfolio weights × actual returns per industry (period-averaged proxy)
  by_industry_port: dict[str, list[float]] = {}
  by_industry_w_port: dict[str, list[float]] = {}
  bench_proxy_industries = {"沪深300": 1.0}

  for d, port in port_state:
    for p in port.picks:
      by_industry_w_port.setdefault(p.downstream_industry, []).append(p.target_weight)
      # use composite_score as proxy return (since we don't track per-stock returns)
      by_industry_port.setdefault(p.downstream_industry, []).append(p.composite_score / 100.0)

  pw = {k: sum(v) / len(v) for k, v in by_industry_w_port.items()}
  pr = {k: sum(v) / len(v) for k, v in by_industry_port.items()}
  # Normalize portfolio weights
  s = sum(pw.values()) or 1.0
  pw = {k: v / s for k, v in pw.items()}

  bw = {ind: 1.0 / len(pw) for ind in pw}                       # equal-weight benchmark
  br = {ind: engine_result.benchmark_return / max(1, len(pw)) for ind in pw}

  return brinson_attribution(pw, pr, bw, br)


async def main() -> None:
  args = _parse_args()
  if args.mock_llm:
    os.environ.setdefault("LLM_MOCK", "true")

  d_start = datetime.strptime(args.start, "%Y-%m-%d").date()
  d_end = datetime.strptime(args.end, "%Y-%m-%d").date()
  step = 30 if args.freq == "monthly" else 91
  rebalance: list = []
  cur = d_start
  while cur <= d_end:
    rebalance.append(cur)
    cur = cur + timedelta(days=step)

  print(f"\n📊 5-Year Backtest")
  print(f"   {d_start} → {d_end} ({args.freq}, {len(rebalance)} rebalances)")
  print(f"   Industries: {args.industries}\n")

  t0 = time.time()
  portfolios = await _generate_portfolios(rebalance, args.industries)
  print(f"\n✓ {len(portfolios)}/{len(rebalance)} portfolios generated in {time.time()-t0:.1f}s")

  if not portfolios:
    print("❌ no portfolios — abort")
    sys.exit(1)

  engine = BacktestEngine()
  result = await engine.run(portfolios, end_date=d_end)
  print(f"\n✓ backtest complete")
  print(f"   Total: {result.total_return:+.2%}  Bench: {result.benchmark_return:+.2%}")
  print(f"   Sharpe: {result.sharpe:.2f}  MaxDD: {result.max_drawdown:.2%}  IR: {result.information_ratio:.2f}")

  brinson = _industry_brinson(portfolios, result)
  print(f"   Brinson — total active: {brinson.total_active:+.2%}  "
        f"alloc {brinson.allocation:+.2%} / sel {brinson.selection:+.2%} / "
        f"interaction {brinson.interaction:+.2%}")

  ts = datetime.now().strftime("%Y%m%d_%H%M%S")
  out_root = Path(args.output_dir or Path(__file__).resolve().parents[1] / "reports" / "backtest_5y")
  out_dir = out_root / ts
  out_dir.mkdir(parents=True, exist_ok=True)
  save_json_report(result, out_dir / "result.json", brinson)
  render_html_report(result, brinson, out_dir / "report.html")
  print(f"\n📄 Reports saved to {out_dir.resolve()}")


if __name__ == "__main__":
  asyncio.run(main())
