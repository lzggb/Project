#!/usr/bin/env python
"""Evaluation backtest — runs the pipeline and captures per-pick rotation +
valuation_room breakdowns so we can measure the system's ability to spot
laggard catch-up candidates in hot sectors.

Output:
  reports/eval_backtest/<ts>/result.json
  reports/eval_backtest/<ts>/picks_audit.json      ← per-rebalance pick details
  reports/eval_backtest/<ts>/forward_returns.json  ← actual 20d returns per pick
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from growthstock.backtest.engine import BacktestEngine
from growthstock.graph import build_main_graph
from growthstock.tools.financials import fetch_daily_prices
from growthstock.utils.logger import logger


def _parse_args() -> argparse.Namespace:
  ap = argparse.ArgumentParser()
  ap.add_argument("--start", default="2024-06-01")
  ap.add_argument("--end", default="2024-12-31")
  ap.add_argument("--freq", choices=["monthly", "quarterly"], default="monthly")
  ap.add_argument(
    "--industries", nargs="*",
    default=["光模块", "储能", "电池", "人形机器人", "半导体"],
  )
  ap.add_argument("--output-dir", default=None)
  return ap.parse_args()


def _serialise_pick(pick) -> dict:
  """Capture the fields needed to evaluate rotation/valuation behaviour."""
  vr_score = None
  vr_breakdown: dict = {}
  rotation_breakdown = dict(getattr(pick, "rotation_breakdown", {}) or {})
  continuation_breakdown = dict(getattr(pick, "continuation_breakdown", {}) or {})
  return {
    "ts_code": pick.ts_code,
    "name": pick.name,
    "downstream_industry": pick.downstream_industry,
    "stage3_total_score": float(pick.stage3_total_score),
    "stage3_confidence": float(pick.stage3_confidence),
    "health_score": float(pick.health_score),
    "composite_score": float(pick.composite_score),
    "target_weight": float(pick.target_weight),
    "rotation_score": float(getattr(pick, "rotation_score", 0.0)),
    "rotation_breakdown": rotation_breakdown,
    "continuation_score": float(getattr(pick, "continuation_score", 0.0)),
    "continuation_breakdown": continuation_breakdown,
    "valuation_room_score": vr_score,
    "valuation_room_breakdown": vr_breakdown,
    "discovered_from": [],
    "n_warnings": len(pick.risk_flags.warnings) if pick.risk_flags else 0,
  }


def _serialise_scored(scored) -> dict:
  """Capture Stage 3 ScoredUpstream — has valuation_room detail."""
  vr = getattr(scored, "valuation_room", None)
  return {
    "ts_code": scored.ts_code,
    "name": scored.name,
    "downstream_industry": scored.downstream_industry,
    "stage3_total_score": float(scored.total_score),
    "valuation_room_score": float(vr.score) if vr else 0.0,
    "valuation_room_breakdown": dict(vr.breakdown) if vr else {},
    "exposure_score": float(scored.exposure.score),
    "elasticity_score": float(scored.elasticity.score),
    "moat_score": float(scored.moat.score),
    "growth_score_factor": float(scored.growth.score),
    "discovered_from": list(getattr(scored, "discovered_from", [])),
    "rank_in_industry": int(getattr(scored, "rank_in_industry", 0)),
  }


async def _run_one(graph, d, industries):
  state = {
    "as_of_date": d.isoformat(),
    "top_n_industry": 3, "top_n_final": 10,
    "user_constraints": {},
    "enable_council": False, "enable_stage0": False,
    "enable_stage2": True, "enable_stage3": True, "enable_stage4": True,
    "force_include_industries": list(industries),
    "raw_signals": [], "interpreted_signals": [], "messages": [], "costs": [],
  }
  try:
    out = await graph.ainvoke(state, config={"recursion_limit": 200})
  except Exception as exc:
    logger.warning(f"{d}: pipeline failed: {exc}")
    return None
  return out


async def _forward_returns(
  picks: list[dict], rb_date, horizon_days: int,
) -> dict[str, float | None]:
  """Compute realised forward return per ts_code over horizon_days from rb_date.

  Returns None when prices missing. Capped at 200% to avoid corp-action noise.
  """
  end = rb_date + timedelta(days=int(horizon_days * 1.7))
  fwd: dict[str, float | None] = {}
  sem = asyncio.Semaphore(6)

  async def _one(ts_code: str):
    async with sem:
      try:
        df = await fetch_daily_prices(
          ts_code, end.isoformat(),
          lookback_days=int(horizon_days * 1.7) + 5,
        )
      except Exception:
        fwd[ts_code] = None
        return
      if df.is_empty() or "pct_chg" not in df.columns:
        fwd[ts_code] = None
        return
      ds = df.sort("trade_date", descending=False)
      ret = 1.0
      count = 0
      for row in ds.iter_rows(named=True):
        s = str(row["trade_date"])
        try:
          d = datetime.strptime(s, "%Y%m%d").date()
        except Exception:
          continue
        if d <= rb_date or d > end or row.get("pct_chg") is None:
          continue
        ret *= (1.0 + float(row["pct_chg"]) / 100.0)
        count += 1
        if count >= horizon_days:
          break
      fwd[ts_code] = float(min(3.0, max(0.05, ret)) - 1.0) if count else None

  await asyncio.gather(*[_one(p["ts_code"]) for p in picks])
  return fwd


async def main() -> None:
  args = _parse_args()
  os.environ.setdefault("LLM_MOCK", "true")             # cheap path

  d_start = datetime.strptime(args.start, "%Y-%m-%d").date()
  d_end = datetime.strptime(args.end, "%Y-%m-%d").date()
  step = 30 if args.freq == "monthly" else 91
  rebalance: list = []
  cur = d_start
  while cur <= d_end:
    rebalance.append(cur)
    cur = cur + timedelta(days=step)

  print(f"\n📊 Evaluation Backtest")
  print(f"   {d_start} → {d_end} ({args.freq}, {len(rebalance)} rebalances)")
  print(f"   Industries: {args.industries}\n")

  graph = build_main_graph(use_checkpointer=False)
  audit: list[dict] = []
  fwd_returns: list[dict] = []
  portfolios = []
  t0 = time.time()

  for i, d in enumerate(rebalance, 1):
    t1 = time.time()
    out = await _run_one(graph, d, args.industries)
    if out is None:
      continue
    scored = out.get("scored_upstreams") or []
    ports = out.get("portfolios") or {}
    port = ports.get("black_litterman") or ports.get("equal")
    if port and port.picks:
      portfolios.append((d, port))
    picks_out = [_serialise_pick(p) for p in (port.picks if port else [])]
    scored_out = [_serialise_scored(s) for s in scored]
    # Cross-link valuation_room from ScoredUpstream into pick records
    vr_by_ts = {
      s["ts_code"]: (s["valuation_room_score"], s["valuation_room_breakdown"])
      for s in scored_out
    }
    for p in picks_out:
      vr = vr_by_ts.get(p["ts_code"])
      if vr is not None:
        p["valuation_room_score"], p["valuation_room_breakdown"] = vr

    audit.append({
      "rebalance_date": d.isoformat(),
      "n_scored": len(scored_out),
      "n_picks": len(picks_out),
      "scored": scored_out,
      "picks": picks_out,
    })

    # Forward returns (20d short window + 60d long window so we can tell
    # whether rotation candidates need a longer horizon to play out)
    if picks_out:
      fr_20 = await _forward_returns(picks_out, d, horizon_days=20)
      fr_60 = await _forward_returns(picks_out, d, horizon_days=60)
      fwd_returns.append({
        "rebalance_date": d.isoformat(),
        "fwd_20d": fr_20,
        "fwd_60d": fr_60,
      })

    elapsed = time.time() - t1
    n_rot_strong = sum(1 for p in picks_out if p["rotation_score"] >= 0.65)
    n_vr_strong = sum(1 for p in picks_out if (p["valuation_room_score"] or 0) >= 0.65)
    print(
      f"[{i:>2}/{len(rebalance)}] {d.isoformat()} → "
      f"{len(picks_out)} picks, "
      f"rotation≥0.65: {n_rot_strong}, "
      f"valuation_room≥0.65: {n_vr_strong} ({elapsed:.1f}s)"
    )

  print(f"\n✓ {len(portfolios)}/{len(rebalance)} rebalances "
        f"in {time.time()-t0:.1f}s")

  ts = datetime.now().strftime("%Y%m%d_%H%M%S")
  out_root = Path(
    args.output_dir or Path(__file__).resolve().parents[1] / "reports" / "eval_backtest"
  )
  out_dir = out_root / ts
  out_dir.mkdir(parents=True, exist_ok=True)

  # Backtest engine for headline stats
  engine_result = None
  if portfolios:
    engine = BacktestEngine()
    engine_result = await engine.run(portfolios, end_date=d_end)
    print(f"\n✓ backtest stats")
    print(f"   Total: {engine_result.total_return:+.2%}  "
          f"Bench: {engine_result.benchmark_return:+.2%}")
    print(f"   Sharpe: {engine_result.sharpe:.2f}  "
          f"MaxDD: {engine_result.max_drawdown:.2%}  "
          f"IR: {engine_result.information_ratio:.2f}  "
          f"HitRate: {engine_result.hit_rate_vs_benchmark:.1%}")

  result_blob = {
    "config": {
      "start_date": args.start,
      "end_date": args.end,
      "freq": args.freq,
      "industries": args.industries,
    },
    "stats": (
      None if engine_result is None else {
        "total_return": engine_result.total_return,
        "benchmark_return": engine_result.benchmark_return,
        "annual_return": engine_result.annual_return,
        "sharpe": engine_result.sharpe,
        "max_drawdown": engine_result.max_drawdown,
        "information_ratio": engine_result.information_ratio,
        "hit_rate": engine_result.hit_rate_vs_benchmark,
        "avg_turnover": engine_result.avg_turnover,
        "per_period_returns": [
          {"rebalance_date": p["rebalance_date"],
           "period_return": p["period_return"]}
          for p in engine_result.per_period_returns
        ],
      }
    ),
  }

  (out_dir / "result.json").write_text(
    json.dumps(result_blob, ensure_ascii=False, indent=2), encoding="utf-8",
  )
  (out_dir / "picks_audit.json").write_text(
    json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8",
  )
  (out_dir / "forward_returns.json").write_text(
    json.dumps(fwd_returns, ensure_ascii=False, indent=2), encoding="utf-8",
  )

  print(f"\n📄 Reports saved → {out_dir.resolve()}")


if __name__ == "__main__":
  asyncio.run(main())
