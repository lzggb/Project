#!/usr/bin/env python
"""A/B comparison backtest: baseline (all new features OFF) vs optimized.

Toggles every config flag introduced by the Stage 0/1 confidence optimization
batch (#1 #2 #3 #4 #5 #6 #7 #10 #11) and runs the backtest engine over the
same window twice so headline stats can be diffed apples-to-apples.

Usage:
  python scripts/compare_optimizations_backtest.py \
      --start 2024-06-01 --end 2024-12-01 --freq monthly

Notes:
  * Forces LLM_MOCK=true to keep cost predictable and deterministic.
  * Clears the industry rank history file between runs so the persistence
    factor doesn't carry state across profiles.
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

# Load .env with override so shell-leaked ANTHROPIC_BASE_URL / API_KEY don't
# silently win over the project-configured values.
try:
  from dotenv import load_dotenv
  load_dotenv(
    Path(__file__).resolve().parents[1] / ".env", override=True,
  )
except ImportError:
  pass

# Default to mock mode for cost predictability; --real-llm flips this BEFORE
# any growthstock import so LLMProvider picks up the right config.
if "--real-llm" in sys.argv:
  os.environ.pop("LLM_MOCK", None)
else:
  os.environ.setdefault("LLM_MOCK", "true")

from growthstock.config import get_stage_config                    # noqa: E402
from growthstock.services import BacktestConfig, run_backtest      # noqa: E402
from growthstock.stages.stage1_hotspot.persistence import (        # noqa: E402
  HISTORY_FILE,
)
from growthstock.tools.market_regime import (                      # noqa: E402
  clear_regime_cache, clear_regime_history,
)


def _disable_new_features() -> None:
  """Mutate the cached stage configs to simulate pre-optimization behavior."""
  s0 = get_stage_config("stage0")
  s0["anomaly_detection"]["stl"]["enabled"] = False
  s0["anomaly_detection"]["fdr"]["enabled"] = False
  s0["llm_interpretation"]["self_consistency"]["enabled"] = False
  s0["llm_interpretation"]["platt_calibration"]["enabled"] = False
  s0["resonance"]["independence_check"]["enabled"] = False

  s1 = get_stage_config("stage1")
  # Industry-side: revert to "top10 + 0.1 * concept_avg" formula.
  s1["industry"]["top10_weight"] = 1.0
  s1["industry"]["breadth_weight"] = 0.0
  s1["industry"]["concept_weight"] = 0.1
  s1["industry"]["min_breadth"] = 0.0
  s1["industry"]["persistence"]["enabled"] = False
  # Factor-side: drop the new reversal factor, disable correlation dedup.
  s1["factors"]["enabled"] = [
    f for f in s1["factors"]["enabled"] if f != "reversal"
  ]
  s1["factors"]["correlation_dedup"]["enabled"] = False
  # Council: lift the disagreement penalty threshold so it never fires.
  s1["llm_council"]["disagreement_penalty_threshold"] = 1.1
  # Regime-aware (added in deep-optimization round): keep BASELINE static.
  if "regime_aware" in s1["factors"]:
    s1["factors"]["regime_aware"]["enabled"] = False
  if "regime_aware" in s1["industry"]:
    s1["industry"]["regime_aware"]["enabled"] = False
  # Also disable regime-gated self-consistency override so baseline sees the
  # plain `enabled: false` semantics, not the new bull/neutral/bear map.
  if "enabled_by_regime" in s0["llm_interpretation"].get("self_consistency", {}):
    s0["llm_interpretation"]["self_consistency"].pop("enabled_by_regime", None)


def _reset_persistence_history() -> None:
  """Drop the JSONL rank + regime history so each profile starts from a clean
  slate. Without this, profile 2 inherits profile 1's hysteresis state."""
  try:
    if HISTORY_FILE.exists():
      HISTORY_FILE.unlink()
  except Exception:
    pass
  clear_regime_history()
  clear_regime_cache()                                  # also drop in-memory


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
    "label": label,
    "stats": stats,
    "elapsed": time.time() - t0,
    "per_period_returns": run.result.per_period_returns,
  }


def _render_compare(baseline: dict, optimized: dict) -> None:
  bs = baseline.get("stats") or {}
  op = optimized.get("stats") or {}
  if not bs or not op:
    print("\n⚠ Could not render comparison — one profile has no stats.")
    return

  metrics = [
    ("total_return", "Total return", "{:+.2%}"),
    ("benchmark_return", "Benchmark return", "{:+.2%}"),
    ("annual_return", "Annual return", "{:+.2%}"),
    ("annual_vol", "Annual vol", "{:.2%}"),
    ("sharpe", "Sharpe", "{:+.2f}"),
    ("max_drawdown", "Max drawdown", "{:.2%}"),
    ("information_ratio", "Information ratio", "{:+.2f}"),
    ("hit_rate", "Hit rate", "{:.1%}"),
    ("avg_turnover", "Avg turnover", "{:.0%}"),
  ]

  print(f"\n{'Metric':<22} {'Baseline':>14} {'Optimized':>14} {'Delta':>14}")
  print("─" * 68)
  for key, label, fmt in metrics:
    b = bs.get(key, 0.0)
    o = op.get(key, 0.0)
    delta = o - b
    delta_str = fmt.format(delta) if "%" in fmt else f"{delta:+.2f}"
    print(f"{label:<22} {fmt.format(b):>14} {fmt.format(o):>14} {delta_str:>14}")
  print("─" * 68)
  print(
    f"runtime: baseline {baseline['elapsed']:.1f}s, "
    f"optimized {optimized['elapsed']:.1f}s"
  )


def _parse_args() -> argparse.Namespace:
  ap = argparse.ArgumentParser()
  ap.add_argument("--start", default="2024-06-01")
  ap.add_argument("--end", default="2024-12-01")
  ap.add_argument("--freq", choices=["monthly", "quarterly"], default="monthly")
  ap.add_argument("--industries", nargs="*", default=[
    "光模块", "储能", "电池", "人形机器人", "半导体",
  ])
  ap.add_argument(
    "--real-llm", action="store_true",
    help="Use the real Anthropic API instead of mock (costs ~$0.5-1/rebalance)",
  )
  return ap.parse_args()


async def main() -> None:
  args = _parse_args()
  d_start = datetime.strptime(args.start, "%Y-%m-%d").date()
  d_end = datetime.strptime(args.end, "%Y-%m-%d").date()

  print("📊 A/B Comparison Backtest")
  print(f"   Window  : {d_start} → {d_end} ({args.freq})")
  print(f"   Industries: {args.industries}")
  llm_mode = "REAL (Anthropic API)" if args.real_llm else "MOCK (deterministic)"
  print(f"   LLM mode : {llm_mode}")

  cfg = BacktestConfig(
    start=d_start, end=d_end, frequency=args.freq,
    include_industries=tuple(args.industries),
    enable_council=False, enable_stage0=True,
  )

  # Run OPTIMIZED first (default YAML enables all new features).
  _reset_persistence_history()
  optimized = await _run_profile("OPTIMIZED", cfg)

  # Now mutate configs to simulate baseline, clear persistence history again.
  _reset_persistence_history()
  _disable_new_features()
  baseline = await _run_profile("BASELINE", cfg)

  _render_compare(baseline, optimized)

  # Persist the comparison artifact.
  out_dir = Path(__file__).resolve().parents[1] / "reports" / "ab_compare"
  out_dir.mkdir(parents=True, exist_ok=True)
  stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  out_path = out_dir / f"compare_{stamp}.json"
  out_path.write_text(
    json.dumps({
      "config": {"start": args.start, "end": args.end, "freq": args.freq,
                 "industries": args.industries},
      "baseline": baseline,
      "optimized": optimized,
    }, ensure_ascii=False, indent=2, default=str),
    encoding="utf-8",
  )
  print(f"\n📄 Saved → {out_path.relative_to(Path.cwd())}")


if __name__ == "__main__":
  asyncio.run(main())
