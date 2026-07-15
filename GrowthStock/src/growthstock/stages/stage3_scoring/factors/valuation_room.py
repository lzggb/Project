"""ValuationRoom factor: estimate how much upside is still on the table.

NOT to be confused with Stage 4's `valuation_safety` (a risk gate that asks
"is this priced safely?"). This factor asks the upstream question — "even if
fundamentals are great, has the market already priced 3-5 years of growth
in?". A name with elite Moat/Growth/Exposure but PE at the 95th percentile
and PEG > 3 has very little room left, and shouldn't out-rank a name with
80% of the fundamentals at the 30th percentile valuation.

Sub-scores (all 0-1, higher = more room):
  1. pe_percentile:   1 - PE_5y_percentile (low PE in own history → room)
  2. peg:             1 / max(PEG, 0.5) capped (PEG ≤ 1 → ≥1.0 → clamp 1.0)
  3. pb_percentile:   1 - PB_5y_percentile (relevant for asset-heavy plays)
  4. relative_pe:     1 - candidate_PE / peer_median_PE (negative → premium)
  5. growth_premium:  fundamentals_growth − implied_growth_in_current_PE

Data completeness collapses gracefully — when PE/PB unavailable we return a
neutral 0.5 so this factor never silently penalises small caps with sparse
data.
"""

from __future__ import annotations

import math

import numpy as np

from growthstock.config import get_stage_config
from growthstock.schemas import FactorScoreDetail
from growthstock.stages.stage3_scoring.data_prep import (
  CompanyFinancials,
  IndustryProsperity,
)


_NEUTRAL = 0.5


def _percentile_rank(history: list[float], value: float) -> float | None:
  """Fraction of history ≤ value; None when insufficient history."""
  if not history or value is None or not math.isfinite(value) or value <= 0:
    return None
  arr = np.asarray([x for x in history if x is not None and x > 0], dtype=float)
  if arr.size < 20:
    return None
  return float(np.mean(arr <= value))


def _pe_score(pct: float | None) -> float:
  """Lower PE percentile → more room. Curve flattens above 70% to avoid
  rewarding cyclical busts.
  """
  if pct is None:
    return _NEUTRAL
  # Linear with a soft floor: 0.0pct → 1.0, 0.5 → 0.5, 0.9 → 0.1, 1.0 → 0.05
  if pct <= 0.7:
    return 1.0 - pct
  return max(0.05, 0.30 - (pct - 0.7) * 0.75)


def _pb_score(pct: float | None) -> float:
  if pct is None:
    return _NEUTRAL
  if pct <= 0.7:
    return 1.0 - pct
  return max(0.05, 0.30 - (pct - 0.7) * 0.75)


def _peg_score(pe: float | None, growth: float | None) -> float:
  """PEG = PE / (growth_pct). Optimal band 0.5-1.0.

  Uses the larger of revenue_cagr_3y / np_cagr_3y as a stand-in for forward
  growth when no analyst consensus is available — biased toward what the
  company has actually proven over three years rather than aspirational
  guidance.
  """
  if pe is None or growth is None or pe <= 0:
    return _NEUTRAL
  growth_pct = float(growth) * 100.0
  if growth_pct <= 1.0:
    # negative or flat growth — PE has nothing to grow into
    return 0.1
  peg = pe / growth_pct
  if peg < 0.5:
    return 0.95                                         # implausibly cheap (often a trap)
  if peg <= 1.0:
    return 1.0
  if peg <= 2.0:
    return 1.0 - (peg - 1.0) * 0.5                      # 1→1.0, 2→0.5
  if peg <= 4.0:
    return max(0.1, 0.5 - (peg - 2.0) * 0.2)            # 2→0.5, 4→0.1
  return 0.05


def _relative_pe_score(pe: float | None, peer_pe: float | None) -> float:
  """Premium vs sector. 1 - PE/peer; clipped to [0.05, 1.0].

  PE = peer → 0.0 raw → 0.5 baseline; PE = 50% of peer → 0.5 raw → 0.75.
  """
  if pe is None or peer_pe is None or peer_pe <= 0 or pe <= 0:
    return _NEUTRAL
  ratio = pe / peer_pe
  if ratio <= 0.6:
    return 0.95
  if ratio <= 1.0:
    return 0.95 - (ratio - 0.6) * 1.125                 # 0.6→0.95, 1.0→0.50
  if ratio <= 1.5:
    return max(0.10, 0.50 - (ratio - 1.0) * 0.80)       # 1.0→0.50, 1.5→0.10
  return 0.05


def _growth_premium_score(
  fin: CompanyFinancials, prosperity: IndustryProsperity,
) -> float:
  """Is the company's own growth rate ahead of what the current PE implies?

  Heuristic: implied_growth = PE_now / 20 - 1 (rough rule of thumb where PE=20
  implies 0% growth, PE=40 → 100% premium expected). If realised + nowcast
  growth materially exceeds that, there's still room.
  """
  pe = fin.pe_ttm
  if pe is None or pe <= 0:
    return _NEUTRAL
  realised = max(fin.revenue_cagr_3y, fin.np_cagr_3y)
  forward = getattr(prosperity, "nowcast_growth", 0.0) or 0.0
  fundamentals = max(realised, forward * 0.5 + realised * 0.5)
  implied = (pe / 20.0) - 1.0                           # PE=20 → 0, PE=40 → 1.0
  delta = fundamentals - implied
  # +0.30 surplus → 0.95, 0 → 0.50, -0.30 deficit → 0.10
  return float(np.clip(0.50 + delta * 1.5, 0.05, 0.95))


def _momentum_confirm_score(recent_return_60d: float | None) -> float:
  """Value-trap filter — a low-PE name only deserves credit if its price
  isn't actively falling.

  ret_60d ≥ +5%  → 0.95 (low PE + recovering = real opportunity)
  ret_60d in [-5%, +5%]  → 0.50 (stabilising, neutral)
  ret_60d ≤ -15% → 0.10 (price keeps dropping → value trap)
  Returns 0.5 (neutral) when momentum data is missing.
  """
  if recent_return_60d is None:
    return _NEUTRAL
  r = float(recent_return_60d)
  if r >= 0.05:
    return 0.95
  if r >= -0.05:
    return 0.50 + (r + 0.05) * 4.5                  # -0.05→0.50, +0.05→0.95
  if r >= -0.15:
    return 0.10 + (r + 0.15) * 4.0                  # -0.15→0.10, -0.05→0.50
  return 0.10


def compute_valuation_room(
  fin: CompanyFinancials,
  prosperity: IndustryProsperity,
  *,
  regime_score: float = 1.0,
) -> FactorScoreDetail:
  """Compute valuation_room with optional market-regime gating.

  regime_score (S3.P0.5):
    1.0 → bull continuation: low PE = real upside, full factor weight
    0.5 → neutral: half-weight (cuts dispersion of value-trap noise)
    0.0 → bear: factor dampened to near-neutral 0.5 score

  The regime multiplier is applied to the deviation from neutral 0.5 so
  the factor pulls toward 0.5 (no opinion) in bearish regimes rather than
  flipping sign.
  """
  cfg = get_stage_config("stage3")["factors"]["valuation_room"]
  ws = cfg["weights_sub"]

  pe_pct = _percentile_rank(fin.pe_history_5y, fin.pe_ttm or 0.0)
  pb_pct = _percentile_rank(fin.pb_history_5y, fin.pb_lf or 0.0)
  growth_proxy = max(fin.revenue_cagr_3y, fin.np_cagr_3y)

  pe_s = _pe_score(pe_pct)
  pb_s = _pb_score(pb_pct)
  peg_s = _peg_score(fin.pe_ttm, growth_proxy)
  rel_s = _relative_pe_score(fin.pe_ttm, fin.peer_pe_median)
  prem_s = _growth_premium_score(fin, prosperity)
  mom_s = _momentum_confirm_score(getattr(fin, "recent_return_60d", None))

  raw_score = (
    ws.get("pe_percentile", 0.0) * pe_s
    + ws.get("pb_percentile", 0.0) * pb_s
    + ws.get("peg", 0.0) * peg_s
    + ws.get("relative_pe", 0.0) * rel_s
    + ws.get("growth_premium", 0.0) * prem_s
    + ws.get("momentum_confirm", 0.0) * mom_s
  )

  # Value-trap gate: if momentum_confirm is very weak (price still dropping
  # 15%+) the factor should NEVER recommend the name — kill the signal even
  # if PE/PEG look attractive.
  trap_gate = float(np.clip(mom_s / 0.30, 0.20, 1.0))   # mom<0.30 → progressive damp
  raw_score = raw_score * trap_gate

  # Regime gate: pull score toward 0.5 (no opinion) when regime is bearish.
  # Bull regime (1.0) → no change. Bear regime (0.0) → score collapses to 0.5.
  regime = float(np.clip(regime_score, 0.0, 1.0))
  gated_score = 0.5 + (raw_score - 0.5) * regime

  # Data completeness: penalise when both PE and peer_pe unavailable
  presence = (
    (0.35 if fin.pe_ttm is not None else 0.0)
    + (0.15 if fin.pb_lf is not None else 0.0)
    + (0.20 if pe_pct is not None else 0.0)
    + (0.15 if fin.peer_pe_median is not None else 0.0)
    + (0.15 if getattr(fin, "recent_return_60d", None) is not None else 0.0)
  )

  return FactorScoreDetail(
    score=float(np.clip(gated_score, 0.0, 1.0)),
    breakdown={
      "pe_score": pe_s,
      "pb_score": pb_s,
      "peg_score": peg_s,
      "relative_pe_score": rel_s,
      "growth_premium_score": prem_s,
      "momentum_confirm_score": mom_s,
      "trap_gate_mult": trap_gate,
      "regime_score": regime,
      "pre_gate_score": float(np.clip(raw_score, 0.0, 1.0)),
      "raw_pe_ttm": float(fin.pe_ttm) if fin.pe_ttm is not None else -1.0,
      "raw_pb_lf": float(fin.pb_lf) if fin.pb_lf is not None else -1.0,
      "raw_pe_percentile": float(pe_pct) if pe_pct is not None else -1.0,
      "raw_pb_percentile": float(pb_pct) if pb_pct is not None else -1.0,
      "raw_peer_pe_median": (
        float(fin.peer_pe_median) if fin.peer_pe_median is not None else -1.0
      ),
      "raw_growth_proxy": float(growth_proxy),
      "raw_ret_60d": (
        float(fin.recent_return_60d) if fin.recent_return_60d is not None else -1.0
      ),
    },
    data_completeness=float(np.clip(presence, 0.3, 1.0)),
  )
