#!/usr/bin/env python
"""Evaluate the system's ability to spot laggard catch-up candidates.

Reads picks_audit.json + forward_returns.json from an eval_backtest run and
prints:
  1. Rotation_score distribution + how often it appears
  2. Valuation_room distribution + how often it appears
  3. Forward-return cohort comparison:
        a. picks with rotation_score >= 0.65 vs the rest
        b. picks with valuation_room >= 0.65 vs the rest
        c. picks with stage3 top-quartile AND rotation top-quartile
  4. Sector laggard hit rate: did the lagged pick beat the leader?

Usage:
  python scripts/eval_rotation_quality.py reports/eval_backtest/<ts>
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def _safe_mean(xs: list[float]) -> float | None:
  xs = [x for x in xs if x is not None]
  return statistics.fmean(xs) if xs else None


def _safe_median(xs: list[float]) -> float | None:
  xs = [x for x in xs if x is not None]
  return statistics.median(xs) if xs else None


def _quantile(xs: list[float], q: float) -> float | None:
  xs = sorted([x for x in xs if x is not None])
  if not xs:
    return None
  k = int(q * (len(xs) - 1))
  return xs[k]


def _load(report_dir: Path) -> tuple[list, list]:
  audit = json.loads((report_dir / "picks_audit.json").read_text("utf-8"))
  fwd = json.loads((report_dir / "forward_returns.json").read_text("utf-8"))
  return audit, fwd


def _flatten(audit: list[dict], fwd: list[dict]) -> list[dict]:
  """Produce one row per (rebalance, pick) with forward returns attached."""
  fwd_20_by_date = {f["rebalance_date"]: f.get("fwd_20d", {}) for f in fwd}
  fwd_60_by_date = {f["rebalance_date"]: f.get("fwd_60d", {}) for f in fwd}
  rows: list[dict] = []
  for snap in audit:
    rd = snap["rebalance_date"]
    fr20 = fwd_20_by_date.get(rd, {})
    fr60 = fwd_60_by_date.get(rd, {})
    for pick in snap["picks"]:
      rows.append({
        "rebalance_date": rd,
        "ts_code": pick["ts_code"],
        "name": pick["name"],
        "industry": pick["downstream_industry"],
        "stage3": pick["stage3_total_score"],
        "composite": pick["composite_score"],
        "health": pick["health_score"],
        "rotation": pick["rotation_score"],
        "rot_breakdown": pick.get("rotation_breakdown") or {},
        "continuation": pick.get("continuation_score") or 0.0,
        "cont_breakdown": pick.get("continuation_breakdown") or {},
        "valuation_room": pick.get("valuation_room_score") or 0.0,
        "vr_breakdown": pick.get("valuation_room_breakdown") or {},
        "fwd_20d": fr20.get(pick["ts_code"]) if isinstance(fr20, dict) else None,
        "fwd_60d": fr60.get(pick["ts_code"]) if isinstance(fr60, dict) else None,
      })
  return rows


def _cohort_compare(
  rows: list[dict], key: str, hi_thresh: float, label: str,
) -> None:
  print(f"\n  {label} (threshold ≥ {hi_thresh}):")
  for horizon in ("fwd_20d", "fwd_60d"):
    hi = [r[horizon] for r in rows if r[key] >= hi_thresh and r[horizon] is not None]
    lo = [r[horizon] for r in rows if r[key] < hi_thresh and r[horizon] is not None]
    if not hi and not lo:
      continue
    label_h = f"    [{horizon}]"
    if hi:
      print(f"{label_h} high: n={len(hi):>3} mean={_safe_mean(hi):+.3%} "
            f"median={_safe_median(hi):+.3%}", end="")
    else:
      print(f"{label_h} high: 0 samples", end="")
    if lo:
      print(f"  low: n={len(lo):>3} mean={_safe_mean(lo):+.3%}", end="")
    if hi and lo:
      delta_mean = _safe_mean(hi) - _safe_mean(lo)
      print(f"  Δ={delta_mean:+.3%}", end="")
    print()


def _laggard_vs_leader(rows: list[dict]) -> None:
  """For each (industry, rebalance), pick the lowest 60d return name (laggard)
  and highest 60d return name (leader) from peer pool, compare forward 20d.
  """
  by_group: dict[tuple[str, str], list[dict]] = defaultdict(list)
  for r in rows:
    by_group[(r["rebalance_date"], r["industry"])].append(r)

  laggard_fr: list[float] = []
  leader_fr: list[float] = []
  for (rd, ind), group in by_group.items():
    if len(group) < 3:
      continue
    # use rot_breakdown.raw_ret_60d as the prior 60d return
    enriched = [
      (g, g["rot_breakdown"].get("raw_ret_60d", -1.0))
      for g in group
    ]
    enriched = [(g, r) for g, r in enriched if r > -1.0 and g["fwd_20d"] is not None]
    if len(enriched) < 3:
      continue
    enriched.sort(key=lambda x: x[1])
    laggard, _ = enriched[0]
    leader, _ = enriched[-1]
    if laggard["fwd_20d"] is not None and leader["fwd_20d"] is not None:
      laggard_fr.append(laggard["fwd_20d"])
      leader_fr.append(leader["fwd_20d"])

  print(f"\n  Laggard vs Leader (same industry & rebalance, peer pool ≥ 3):")
  if laggard_fr and leader_fr:
    print(f"    laggard mean fwd_20d: {_safe_mean(laggard_fr):+.3%}  "
          f"median: {_safe_median(laggard_fr):+.3%}  n={len(laggard_fr)}")
    print(f"    leader  mean fwd_20d: {_safe_mean(leader_fr):+.3%}  "
          f"median: {_safe_median(leader_fr):+.3%}  n={len(leader_fr)}")
    win = sum(1 for l, ld in zip(laggard_fr, leader_fr, strict=False) if l > ld)
    print(f"    laggard outperformed in {win}/{len(laggard_fr)} cases "
          f"({win / len(laggard_fr):.1%})")
  else:
    print("    insufficient data")


def _distribution(rows: list[dict], key: str, label: str) -> None:
  vals = [r[key] for r in rows if r[key] is not None]
  if not vals:
    print(f"  {label}: no data")
    return
  qs = [0.10, 0.25, 0.50, 0.75, 0.90]
  print(f"  {label} (n={len(vals)}):")
  print(f"    mean={statistics.fmean(vals):.3f} "
        f"p10={_quantile(vals,0.10):.3f} "
        f"p25={_quantile(vals,0.25):.3f} "
        f"p50={_quantile(vals,0.50):.3f} "
        f"p75={_quantile(vals,0.75):.3f} "
        f"p90={_quantile(vals,0.90):.3f}")
  n_hi = sum(1 for v in vals if v >= 0.65)
  n_med = sum(1 for v in vals if 0.40 <= v < 0.65)
  n_lo = sum(1 for v in vals if v < 0.40)
  print(f"    ≥0.65: {n_hi} ({n_hi/len(vals):.1%})  "
        f"0.40-0.65: {n_med} ({n_med/len(vals):.1%})  "
        f"<0.40: {n_lo} ({n_lo/len(vals):.1%})")


def _peer_pool_diagnosis(rows: list[dict]) -> None:
  """Why are rotation scores so low? Bucket by gate values."""
  rot_rows = [r for r in rows if r["rot_breakdown"]]
  if not rot_rows:
    print("  no rotation breakdowns")
    return
  peers = [r["rot_breakdown"].get("peer_count", 0) for r in rot_rows]
  insufficient = sum(1 for p in peers if p < 3)
  print(f"  Rotation diagnosis:")
  print(f"    total picks with rotation_breakdown: {len(rot_rows)}")
  print(f"    picks where peer pool < 3 (skipped): {insufficient} "
        f"({insufficient/len(rot_rows):.1%})")
  m = _safe_mean([r["rot_breakdown"].get("momentum_gap_score", 0.0) for r in rot_rows])
  v = _safe_mean([r["rot_breakdown"].get("relative_pe_discount_score", 0.0) for r in rot_rows])
  f = _safe_mean([r["rot_breakdown"].get("fundamentals_parity_score", 0.0) for r in rot_rows])
  h = _safe_mean([r["rot_breakdown"].get("sector_heat_score", 0.0) for r in rot_rows])
  pg = _safe_mean([r["rot_breakdown"].get("parity_gate_mult", 0.0) for r in rot_rows])
  hg = _safe_mean([r["rot_breakdown"].get("heat_gate_mult", 0.0) for r in rot_rows])
  print(f"    mean sub-scores:  momentum={m:.3f}  "
        f"relative_pe={v:.3f}  parity={f:.3f}  heat={h:.3f}")
  print(f"    mean gates:       parity_gate={pg:.3f}  heat_gate={hg:.3f}")


def main() -> None:
  if len(sys.argv) < 2:
    print("Usage: eval_rotation_quality.py <report_dir>")
    sys.exit(1)
  rdir = Path(sys.argv[1])
  audit, fwd = _load(rdir)
  rows = _flatten(audit, fwd)
  n_with_fr = sum(1 for r in rows if r["fwd_20d"] is not None)

  print(f"\n══════════ Eval Report: {rdir.name} ══════════")
  print(f"Pick rows: {len(rows)} | with forward-return: {n_with_fr}")

  print("\n┌─ Score Distributions ─────────────────────────")
  _distribution(rows, "rotation", "rotation_score")
  _distribution(rows, "continuation", "continuation_score")
  _distribution(rows, "valuation_room", "valuation_room_score")
  _distribution(rows, "stage3", "stage3_total_score")
  _distribution(rows, "composite", "composite_score")

  print("\n┌─ Forward-Return Cohort Analysis ──────────────")
  _cohort_compare(rows, "rotation", 0.65, "rotation_score")
  _cohort_compare(rows, "rotation", 0.40, "rotation_score (low bar)")
  _cohort_compare(rows, "continuation", 0.55, "continuation_score")
  _cohort_compare(rows, "valuation_room", 0.65, "valuation_room_score")
  _cohort_compare(rows, "stage3", 70.0, "stage3_total_score")

  print("\n┌─ Sector Laggard vs Leader ────────────────────")
  _laggard_vs_leader(rows)

  print("\n┌─ Rotation Mechanism Diagnosis ────────────────")
  _peer_pool_diagnosis(rows)

  print()


if __name__ == "__main__":
  main()
