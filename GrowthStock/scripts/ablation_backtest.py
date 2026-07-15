#!/usr/bin/env python
"""Ablation backtest: which group of features hurt OPTIMIZED in the 2026 bull market.

Profiles (each is a leave-one-group-out variant of OPTIMIZED):

  FILTERS_ONLY    keep filters (breadth, persistence, FDR, independence,
                  correlation_dedup); disable LLM-quality features
  LLM_ONLY        keep LLM-quality features (self-consistency, Platt, reversal,
                  council disagreement); disable filters

Combined with previously-cached BASELINE + OPTIMIZED runs we get a 4-way
comparison that isolates which group is responsible for the regime mismatch.

Usage:
  python scripts/ablation_backtest.py --start 2026-01-01 --end 2026-05-01 \
      --freq monthly --real-llm \
      --previous-report reports/ab_compare/compare_20260624_110237.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
  from dotenv import load_dotenv
  load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=True)
except ImportError:
  pass

if "--real-llm" in sys.argv:
  os.environ.pop("LLM_MOCK", None)
else:
  os.environ.setdefault("LLM_MOCK", "true")

from growthstock.config import get_stage_config                    # noqa: E402
from growthstock.services import BacktestConfig, run_backtest      # noqa: E402
from growthstock.stages.stage1_hotspot.persistence import (        # noqa: E402
  HISTORY_FILE,
)


def _disable_filters() -> None:
  """Turn OFF the conservative-filter group."""
  s0 = get_stage_config("stage0")
  s0["anomaly_detection"]["stl"]["enabled"] = False
  s0["anomaly_detection"]["fdr"]["enabled"] = False
  s0["resonance"]["independence_check"]["enabled"] = False

  s1 = get_stage_config("stage1")
  s1["industry"]["top10_weight"] = 1.0
  s1["industry"]["breadth_weight"] = 0.0
  s1["industry"]["min_breadth"] = 0.0
  s1["industry"]["persistence"]["enabled"] = False
  s1["factors"]["correlation_dedup"]["enabled"] = False


def _disable_llm_quality() -> None:
  """Turn OFF the LLM-quality group."""
  s0 = get_stage_config("stage0")
  s0["llm_interpretation"]["self_consistency"]["enabled"] = False
  s0["llm_interpretation"]["platt_calibration"]["enabled"] = False

  s1 = get_stage_config("stage1")
  # Drop reversal factor + council disagreement penalty.
  s1["factors"]["enabled"] = [
    f for f in s1["factors"]["enabled"] if f != "reversal"
  ]
  s1["llm_council"]["disagreement_penalty_threshold"] = 1.1


def _reset_persistence_history() -> None:
  try:
    if HISTORY_FILE.exists():
      HISTORY_FILE.unlink()
  except Exception:
    pass


def _stats_dict(result) -> dict:
  return {
    "total_return": float(result.total_return),
    "benchmark_return": float(result.benchmark_return),
    "annual_return": float(result.annual_return),
    "annual_vol": float(result.annual_vol),
    "sharpe": float(result.sharpe),
    "max_drawdown": float(result.max_drawdown),
    "information_ratio": float(result.information_ratio),
    "hit_rate": float(result.hit_rate_vs_benchmark),
    "avg_turnover": float(result.avg_turnover),
    "rebalance_count": len(result.rebalance_dates),
  }


async def _run_profile(label: str, cfg: BacktestConfig) -> dict:
  print(f"\n▶ Profile: {label}")
  t0 = time.time()

  def _on_period(d: date, n: int) -> None:
    print(f"   {d.isoformat()} → {n} picks")

  try:
    run = await run_backtest(cfg, on_period=_on_period)
  except ValueError as exc:
    print(f"   ⚠ {label} produced no portfolios: {exc}")
    return {"label": label, "stats": None, "elapsed": time.time() - t0}

  stats = _stats_dict(run.result)
  print(
    f"   ✓ {label}: total {stats['total_return']:+.2%} | "
    f"sharpe {stats['sharpe']:.2f} | MDD {stats['max_drawdown']:.2%} | "
    f"hit {stats['hit_rate']:.0%} | turnover {stats['avg_turnover']:.0%}"
  )
  return {
    "label": label, "stats": stats, "elapsed": time.time() - t0,
  }


def _render_compare(profiles: list[dict]) -> None:
  valid = [p for p in profiles if p.get("stats")]
  if not valid:
    print("\n⚠ All profiles failed.")
    return

  metrics = [
    ("total_return", "Total return", "{:+.2%}"),
    ("annual_return", "Annual return", "{:+.2%}"),
    ("annual_vol", "Annual vol", "{:.2%}"),
    ("sharpe", "Sharpe", "{:+.2f}"),
    ("max_drawdown", "Max drawdown", "{:.2%}"),
    ("hit_rate", "Hit rate", "{:.1%}"),
    ("avg_turnover", "Avg turnover", "{:.0%}"),
  ]

  header_cells = [f"{p['label'][:14]:>14}" for p in valid]
  print(f"\n{'Metric':<18} " + " ".join(header_cells))
  print("─" * (18 + len(header_cells) * 15 + len(header_cells)))
  for key, label, fmt in metrics:
    cells = [fmt.format(p["stats"].get(key, 0.0)) for p in valid]
    print(f"{label:<18} " + " ".join(f"{c:>14}" for c in cells))
  print("─" * (18 + len(header_cells) * 15 + len(header_cells)))


def _parse_args() -> argparse.Namespace:
  ap = argparse.ArgumentParser()
  ap.add_argument("--start", default="2026-01-01")
  ap.add_argument("--end", default="2026-05-01")
  ap.add_argument("--freq", choices=["monthly", "quarterly"], default="monthly")
  ap.add_argument("--industries", nargs="*", default=[
    "光模块", "储能", "电池", "人形机器人", "半导体",
  ])
  ap.add_argument("--real-llm", action="store_true")
  ap.add_argument(
    "--previous-report", default=None,
    help="JSON from prior compare_optimizations_backtest run to merge in",
  )
  return ap.parse_args()


def _load_previous(path: str | None) -> list[dict]:
  if not path:
    return []
  p = Path(path)
  if not p.exists():
    return []
  data = json.loads(p.read_text(encoding="utf-8"))
  out = []
  for key in ("baseline", "optimized"):
    rec = data.get(key)
    if rec and rec.get("stats"):
      out.append({
        "label": rec.get("label", key.upper()),
        "stats": rec["stats"],
        "elapsed": rec.get("elapsed", 0.0),
      })
  return out


async def main() -> None:
  args = _parse_args()
  d_start = datetime.strptime(args.start, "%Y-%m-%d").date()
  d_end = datetime.strptime(args.end, "%Y-%m-%d").date()

  print("📊 Ablation Backtest")
  print(f"   Window  : {d_start} → {d_end} ({args.freq})")
  print(f"   Industries: {args.industries}")
  llm_mode = "REAL (Anthropic API)" if args.real_llm else "MOCK"
  print(f"   LLM mode : {llm_mode}")

  cfg = BacktestConfig(
    start=d_start, end=d_end, frequency=args.freq,
    include_industries=tuple(args.industries),
    enable_council=False, enable_stage0=True,
  )

  # FILTERS_ONLY: keep filter group, disable LLM-quality group.
  _reset_persistence_history()
  _disable_llm_quality()
  filters_only = await _run_profile("FILTERS_ONLY", cfg)

  # Clear in-memory config cache + reload defaults for next profile.
  get_stage_config.cache_clear()

  # LLM_ONLY: keep LLM-quality group, disable filter group.
  _reset_persistence_history()
  _disable_filters()
  llm_only = await _run_profile("LLM_ONLY", cfg)

  cached = _load_previous(args.previous_report)
  all_profiles = cached + [filters_only, llm_only]

  _render_compare(all_profiles)

  out_dir = Path(__file__).resolve().parents[1] / "reports" / "ab_compare"
  out_dir.mkdir(parents=True, exist_ok=True)
  stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  out_path = out_dir / f"ablation_{stamp}.json"
  out_path.write_text(
    json.dumps({
      "config": {"start": args.start, "end": args.end, "freq": args.freq,
                 "industries": args.industries},
      "profiles": all_profiles,
    }, ensure_ascii=False, indent=2, default=str),
    encoding="utf-8",
  )
  print(f"\n📄 Saved → {out_path.relative_to(Path.cwd())}")


if __name__ == "__main__":
  asyncio.run(main())
