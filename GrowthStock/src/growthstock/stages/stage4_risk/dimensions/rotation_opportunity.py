"""RotationOpportunity dimension — sector laggard / catch-up signal.

DELIBERATELY NOT in `DIMENSION_REGISTRY` because it is NOT a safety/health
dimension. health_aggregator computes geometric mean of safety dims; mixing
in an "opportunity" score would mean a laggard with high rotation_score
gets a falsely-high health rating. Instead this score is composed directly
into `FinalPick.composite_score` via composite_ranker.

The dimension answers: "Within this sector, has the market crowned the
leaders and forgotten this name with comparable fundamentals?"

Four sub-signals (each 0-1, higher = more rotation upside):
  1. momentum_gap:           pick 60-day return is BELOW sector median
  2. relative_pe_discount:   pick PE is BELOW sector median PE
  3. fundamentals_parity:    pick Stage 3 score is AT OR ABOVE sector median
                             (we don't rotate into garbage)
  4. sector_heat:            sector is heating up (Stage 0/1 confirms)

Output is meaningful only when all four point the same way. A laggard with
weak fundamentals will score low on parity; a strong name in a cold sector
will score low on heat. The geometric-like combination penalises any one
being weak.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


_NEUTRAL = 0.5


@dataclass
class PeerStats:
  """Pre-computed sector statistics for relative comparisons.

  All fields None when the sector pool has fewer than `min_peers` members —
  triggers neutral-fallback so single-stock sectors don't get spurious
  rotation scores either way.
  """

  pe_median: float | None = None
  ret_60d_median: float | None = None
  stage3_median: float | None = None
  ret_60d_max: float | None = None      # leader's run — gap denominator
  peer_count: int = 0


def _momentum_gap_score(
  ret_60d: float | None,
  median: float | None,
  leader: float | None,
) -> float:
  """How far behind the sector median (and leader) is this pick?

  pick_ret = median  → 0.50 (no gap, no laggard signal)
  pick_ret < median by 10%pt → 0.70 (mild laggard)
  pick_ret < median by 25%pt → 0.90 (deep laggard, prime catch-up)
  pick_ret > median → linearly drop toward 0.10 at +25%pt above median
                       (already ran — almost no rotation left)
  """
  if ret_60d is None or median is None:
    return _NEUTRAL
  gap = median - ret_60d                              # positive = lagging
  # Sigmoid-like piecewise: clip at ±0.30 absolute gap
  if gap >= 0.25:
    base = 0.90
  elif gap >= 0:
    base = 0.50 + 1.6 * gap                           # 0→0.50, 0.25→0.90
  elif gap >= -0.25:
    base = 0.50 + 1.6 * gap                           # 0→0.50, -0.25→0.10
  else:
    base = 0.10
  # Bonus: if leader has run very far ahead (leader - median > 0.20),
  # the sector is clearly mid-rotation — laggards get extra credit.
  if leader is not None and median is not None and leader - median > 0.20:
    base = min(0.95, base + 0.05)
  return float(np.clip(base, 0.05, 0.95))


def _relative_pe_discount_score(pe: float | None, median: float | None) -> float:
  """PE folded onto sector median. Below median = discount = more room.

  pe / median  ≤ 0.60 → 0.92 (deeply discounted vs peers)
              0.60–1.00 → 0.50–0.92 linear
              1.00–1.40 → 0.10–0.50 linear (paying a premium)
              ≥ 1.40 → 0.10 (significantly more expensive)
  """
  if pe is None or median is None or pe <= 0 or median <= 0:
    return _NEUTRAL
  ratio = pe / median
  if ratio <= 0.60:
    return 0.92
  if ratio <= 1.00:
    return 0.50 + (1.0 - ratio) * 1.05                # 0.6→0.92, 1.0→0.50
  if ratio <= 1.40:
    return max(0.10, 0.50 - (ratio - 1.0) * 1.0)      # 1.0→0.50, 1.4→0.10
  return 0.10


def _fundamentals_parity_score(
  stage3: float | None, median: float | None,
) -> float:
  """Is this name's fundamentals close to or better than sector median?

  ratio = stage3 / median
  ratio ≥ 1.10 → 0.92 (better than median — high-quality laggard)
  ratio 0.90–1.10 → 0.55–0.92 linear (at median)
  ratio 0.70–0.90 → 0.20–0.55 linear (below median — rotation is risky)
  ratio < 0.70 → 0.10 (laggard for a reason — don't rotate into garbage)
  """
  if stage3 is None or median is None or median <= 0:
    return _NEUTRAL
  ratio = stage3 / median
  if ratio >= 1.10:
    return 0.92
  if ratio >= 0.90:
    return 0.55 + (ratio - 0.90) * 1.85               # 0.9→0.55, 1.1→0.92
  if ratio >= 0.70:
    return 0.20 + (ratio - 0.70) * 1.75               # 0.7→0.20, 0.9→0.55
  return 0.10


def _sector_heat_score(sector_heat: float) -> float:
  """sector_heat already in [0, 1] from upstream stages. Apply a soft floor
  so cold sectors completely null the rotation thesis (you don't rotate
  into a sector that isn't moving).
  """
  s = float(np.clip(sector_heat, 0.0, 1.0))
  # 0.0 → 0.10 (refuse), 0.20 → 0.30, 0.50 → 0.70, 1.0 → 0.95
  if s <= 0.20:
    return 0.10 + s * 1.0                             # 0→0.10, 0.2→0.30
  if s <= 0.50:
    return 0.30 + (s - 0.20) * 1.333                  # 0.2→0.30, 0.5→0.70
  return min(0.95, 0.70 + (s - 0.50) * 0.50)          # 0.5→0.70, 1.0→0.95


def _leader_confirm_score(ret_60d_max: float | None) -> float:
  """S4.P0.4.2 — sector leader must actually be moving up.

  Without a real leader rally there's nothing to "catch up to". A sector
  median return of +5% (passed via sector_heat) can still hide a sector
  where the top performer only managed +8% — no real leader, no rotation
  opportunity to speak of.

  leader ≥ +20% → 1.0  (clear sector rally in progress)
  leader   +10% → 0.50
  leader  ≤ 0%  → 0.0  (no leader → false signal)
  """
  if ret_60d_max is None:
    return 0.5
  r = float(ret_60d_max)
  if r >= 0.20:
    return 1.0
  if r >= 0.10:
    return 0.50 + (r - 0.10) * 5.0                   # 0.10→0.50, 0.20→1.0
  if r >= 0.0:
    return 0.0 + r * 5.0                              # 0→0.0, 0.10→0.50
  return 0.0


def _laggard_recovery_score(
  ret_20d: float | None, ret_60d: float | None = None,
) -> float:
  """S4.P0.4.2 — the laggard candidate must itself be reversing up.

  A name that's 60d-lagged but still actively falling is a value trap.
  We confirm rotation when 20d action is flat-or-rebounding AND that
  rebound is meaningfully faster than the 60d trend (real reversal,
  not just smaller decline).

  ret_20d ≥ +5%       → base 1.0   (clearly turning up)
  ret_20d in [-2,+5%] → base 0.5-1.0 (stabilising/rising)
  ret_20d ≤ -10%      → base 0.0  (still in free-fall, abort)

  Momentum persistence (S4.P0.4.4):
    - If ret_60d < 0 (laggard) AND ret_20d / |ret_60d| < 0.5, base is
      capped at 0.55 — the 20d bounce is too small relative to the 60d
      decline, suggesting noise rather than true reversal.
    - If ret_60d < 0 AND ret_20d > |ret_60d| * 0.5 (genuine V-bounce),
      add +0.10 bonus capped at 1.0.
  """
  if ret_20d is None:
    return 0.5
  r = float(ret_20d)
  if r >= 0.05:
    base = 1.0
  elif r >= -0.02:
    base = 0.5 + (r + 0.02) * 7.14
  elif r >= -0.10:
    base = max(0.0, 0.5 + (r + 0.02) * 6.25)
  else:
    base = 0.0

  # Momentum persistence — was this a real reversal vs. dead-cat bounce?
  if ret_60d is not None and ret_60d < -0.05:
    decline_mag = abs(float(ret_60d))
    rebound_ratio = r / decline_mag if decline_mag > 1e-6 else 0.0
    if rebound_ratio >= 0.5:
      base = min(1.0, base + 0.10)
    elif r > 0 and rebound_ratio < 0.20:
      base = min(base, 0.55)                            # weak bounce: cap

  return float(np.clip(base, 0.0, 1.0))


def compute_rotation_opportunity(
  *,
  ret_60d: float | None,
  pe_ttm: float | None,
  stage3_score: float | None,
  sector_heat: float,
  peer_stats: PeerStats,
  weights: dict[str, float],
  min_peers: int = 3,
  ret_20d: float | None = None,
) -> tuple[float, dict[str, float]]:
  """Compose sub-signals into 0-1 rotation_score + transparent breakdown.

  S4.P0.4.2 — adds two confirmation gates on top of the prior 4 signals:
    - leader_confirm:   the sector leader must be actually rallying
    - laggard_recovery: the candidate itself must have stopped falling

  These two confirmations are essential because 2024H2 backtest revealed
  that pure momentum_gap + cheap PE + parity often picked sliding stocks
  in flat sectors — false-positive rotation thesis. With both gates the
  signal only fires when there IS a sector rally AND the laggard has
  begun moving with it.
  """
  if peer_stats.peer_count < min_peers:
    return 0.0, {
      "reason_insufficient_peers": 1.0,
      "peer_count": float(peer_stats.peer_count),
    }

  m = _momentum_gap_score(ret_60d, peer_stats.ret_60d_median, peer_stats.ret_60d_max)
  v = _relative_pe_discount_score(pe_ttm, peer_stats.pe_median)
  f = _fundamentals_parity_score(stage3_score, peer_stats.stage3_median)
  h = _sector_heat_score(sector_heat)
  leader_conf = _leader_confirm_score(peer_stats.ret_60d_max)
  laggard_rec = _laggard_recovery_score(ret_20d, ret_60d)

  # Penalty multipliers — gating mechanism so any one of the four pillars
  # being weak kills the rotation thesis even if the others are perfect.
  # parity_gate:    don't rotate into garbage even if cheap + lagging
  # heat_gate:      don't rotate into a sector that isn't moving
  # confirm_gate:   sector leader is rallying AND the laggard has stopped falling
  parity_gate = float(np.clip(f / 0.55, 0.20, 1.0))
  heat_gate = float(np.clip(h / 0.55, 0.35, 1.0))
  # geometric mean of the two confirmation signals — both need to clear
  confirm_combined = float(np.sqrt(max(0.01, leader_conf * laggard_rec)))
  confirm_gate = float(np.clip(confirm_combined, 0.25, 1.0))

  ws_total = sum(weights.values()) or 1.0
  raw = (
    weights.get("momentum_gap", 0.30) * m
    + weights.get("relative_pe_discount", 0.25) * v
    + weights.get("fundamentals_parity", 0.25) * f
    + weights.get("sector_heat", 0.20) * h
  ) / ws_total

  score = float(np.clip(raw * parity_gate * heat_gate * confirm_gate, 0.0, 1.0))

  return score, {
    "momentum_gap_score": m,
    "relative_pe_discount_score": v,
    "fundamentals_parity_score": f,
    "sector_heat_score": h,
    "leader_confirm_score": leader_conf,
    "laggard_recovery_score": laggard_rec,
    "parity_gate_mult": parity_gate,
    "heat_gate_mult": heat_gate,
    "confirm_gate_mult": confirm_gate,
    "raw_ret_60d": float(ret_60d) if ret_60d is not None else -1.0,
    "raw_ret_20d": float(ret_20d) if ret_20d is not None else -1.0,
    "raw_pe_ttm": float(pe_ttm) if pe_ttm is not None else -1.0,
    "raw_stage3_score": float(stage3_score) if stage3_score is not None else -1.0,
    "raw_sector_heat": float(sector_heat),
    "peer_pe_median": (
      float(peer_stats.pe_median) if peer_stats.pe_median is not None else -1.0
    ),
    "peer_ret_60d_median": (
      float(peer_stats.ret_60d_median)
      if peer_stats.ret_60d_median is not None else -1.0
    ),
    "peer_ret_60d_max": (
      float(peer_stats.ret_60d_max)
      if peer_stats.ret_60d_max is not None else -1.0
    ),
    "peer_stage3_median": (
      float(peer_stats.stage3_median)
      if peer_stats.stage3_median is not None else -1.0
    ),
    "peer_count": float(peer_stats.peer_count),
  }
