"""Brinson two-factor attribution.

Decomposes portfolio excess return into:
  - Allocation effect  : (w_p - w_b) × r_b      (industry over/under-weight)
  - Selection effect   : w_b × (r_p - r_b)      (stock-picking within industry)
  - Interaction effect : (w_p - w_b) × (r_p - r_b)

Inputs are simple dicts of industry → weights / returns.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BrinsonResult:
  total_active: float                       # actual - benchmark
  allocation: float
  selection: float
  interaction: float
  by_industry: dict[str, dict[str, float]]


def brinson_attribution(
  port_weights: dict[str, float],
  port_returns: dict[str, float],
  bench_weights: dict[str, float],
  bench_returns: dict[str, float],
) -> BrinsonResult:
  industries = set(port_weights) | set(bench_weights)

  allocation = 0.0
  selection = 0.0
  interaction = 0.0
  by_industry: dict[str, dict[str, float]] = {}

  for ind in industries:
    wp = float(port_weights.get(ind, 0.0))
    wb = float(bench_weights.get(ind, 0.0))
    rp = float(port_returns.get(ind, 0.0))
    rb = float(bench_returns.get(ind, 0.0))

    a = (wp - wb) * rb
    s = wb * (rp - rb)
    i = (wp - wb) * (rp - rb)

    allocation += a
    selection += s
    interaction += i

    by_industry[ind] = {
      "wp": wp, "wb": wb, "rp": rp, "rb": rb,
      "allocation": a, "selection": s, "interaction": i,
      "total": a + s + i,
    }

  total_active = allocation + selection + interaction
  return BrinsonResult(
    total_active=total_active,
    allocation=allocation,
    selection=selection,
    interaction=interaction,
    by_industry=by_industry,
  )
