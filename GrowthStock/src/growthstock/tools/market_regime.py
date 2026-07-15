"""Market regime detection — bull / neutral / bear via 沪深300 vs MA200.

Used by Stage 3 to gate factors whose efficacy is regime-dependent (e.g.
`valuation_room`: low-PE candidates outperform in bull continuation but
become value traps in bear/neutral drifts).

Output is a scalar regime_score ∈ [0, 1]:
  1.0  → unambiguous bull (price > MA200 and MA200 trending up)
  0.5  → neutral / mean-reverting
  0.0  → confirmed bear (price < MA200 and MA200 trending down)

We deliberately use a smooth interpolation rather than discrete labels:
factors decay gradually as conditions worsen, avoiding cliff effects when
the index crosses MA200 by 0.1%.

Cache: per-(as_of, benchmark) result is memoized to avoid hammering Tushare
once per candidate. TTL is the trading day boundary.

Hysteresis (``confirm_regime``): the *acted-upon* label only switches when a
configurable number of consecutive raw detections agree. A JSONL history file
(``data/cache/regime_history.jsonl``) tracks raw + confirmed labels per as_of
so confirmation survives across pipeline runs.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from growthstock.config import DATA_DIR
from growthstock.tools.financials import fetch_benchmark_prices
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


HISTORY_FILE = DATA_DIR / "cache" / "regime_history.jsonl"


_DEFAULT_BENCHMARK = "000300.SH"


@dataclass(frozen=True)
class MarketRegime:
  as_of: date
  benchmark: str
  regime_score: float          # 0.0 (bear) … 0.5 (neutral) … 1.0 (bull)
  price_vs_ma200: float        # (price - MA200) / MA200
  ma200_slope_60d: float       # (MA200_now - MA200_60d_ago) / MA200_60d_ago
  data_completeness: float

  @property
  def label(self) -> str:
    if self.regime_score >= 0.75:
      return "bull"
    if self.regime_score <= 0.25:
      return "bear"
    return "neutral"


_CACHE: dict[tuple[str, str], MarketRegime] = {}


def _piecewise(value: float, breakpoints: list[tuple[float, float]]) -> float:
  """Linear interpolation between (x, y) breakpoints. Clamped at ends.

  breakpoints must be sorted ascending by x.
  """
  if not breakpoints:
    return 0.0
  if value <= breakpoints[0][0]:
    return breakpoints[0][1]
  if value >= breakpoints[-1][0]:
    return breakpoints[-1][1]
  for (x1, y1), (x2, y2) in zip(breakpoints, breakpoints[1:], strict=False):
    if x1 <= value <= x2:
      frac = (value - x1) / (x2 - x1) if x2 != x1 else 0.0
      return y1 + frac * (y2 - y1)
  return breakpoints[-1][1]


def _compute_score(price_vs_ma200: float, slope_60d: float) -> float:
  """Combine the two signals into 0-1 score.

  Position vs MA200 anchors the long-run trend; slope captures whether
  the trend itself is strengthening or rolling over. Equal-weighted blend
  with clipping.
  """
  pos_score = _piecewise(price_vs_ma200, [
    (-0.15, 0.0), (-0.05, 0.20), (0.0, 0.50), (0.05, 0.80), (0.15, 1.0),
  ])
  slope_score = _piecewise(slope_60d, [
    (-0.10, 0.0), (-0.03, 0.25), (0.0, 0.50), (0.03, 0.75), (0.10, 1.0),
  ])
  return float(np.clip(0.6 * pos_score + 0.4 * slope_score, 0.0, 1.0))


async def detect_market_regime(
  as_of: str | date,
  *,
  benchmark: str = _DEFAULT_BENCHMARK,
  ma_window: int = 200,
) -> MarketRegime:
  """Detect the market regime as of `as_of` using `benchmark` index.

  Falls back to neutral (0.5) when the price history is too short to
  compute MA200 reliably.
  """
  as_of_d = to_date(as_of)
  cache_key = (as_of_d.isoformat(), benchmark)
  cached = _CACHE.get(cache_key)
  if cached is not None:
    return cached

  try:
    df = await fetch_benchmark_prices(
      benchmark, as_of_d.isoformat(),
      lookback_days=int(ma_window * 1.8) + 90,
    )
  except Exception as exc:
    logger.debug(f"regime: benchmark fetch failed ({exc}); falling back to neutral")
    return _neutral_fallback(as_of_d, benchmark)

  if df.is_empty() or "close" not in df.columns:
    return _neutral_fallback(as_of_d, benchmark)

  ds = df.sort("trade_date", descending=False)
  closes = np.asarray(
    [c for c in ds["close"].to_list() if c is not None], dtype=float,
  )
  if closes.size < ma_window + 60:
    return _neutral_fallback(as_of_d, benchmark)

  price_now = float(closes[-1])
  ma200_now = float(np.mean(closes[-ma_window:]))
  ma200_60d_ago = float(np.mean(closes[-(ma_window + 60):-60]))

  pos = (price_now - ma200_now) / max(ma200_now, 1e-9)
  slope = (ma200_now - ma200_60d_ago) / max(ma200_60d_ago, 1e-9)
  score = _compute_score(pos, slope)

  regime = MarketRegime(
    as_of=as_of_d,
    benchmark=benchmark,
    regime_score=score,
    price_vs_ma200=pos,
    ma200_slope_60d=slope,
    data_completeness=0.95,
  )
  _CACHE[cache_key] = regime
  logger.debug(
    f"regime[{as_of_d}]: {regime.label} score={score:.2f} "
    f"pos={pos:+.2%} slope60d={slope:+.2%}"
  )
  return regime


def detect_market_regime_sync(
  as_of: str | date, *, benchmark: str = _DEFAULT_BENCHMARK,
) -> MarketRegime:
  """Sync wrapper for non-async callers (factor functions)."""
  try:
    loop = asyncio.get_running_loop()
  except RuntimeError:
    return asyncio.run(detect_market_regime(as_of, benchmark=benchmark))
  # Inside an active loop — use cached if available, else neutral fallback
  cache_key = (to_date(as_of).isoformat(), benchmark)
  cached = _CACHE.get(cache_key)
  if cached is not None:
    return cached
  return _neutral_fallback(to_date(as_of), benchmark)


def _neutral_fallback(as_of_d: date, benchmark: str) -> MarketRegime:
  return MarketRegime(
    as_of=as_of_d, benchmark=benchmark,
    regime_score=0.5, price_vs_ma200=0.0, ma200_slope_60d=0.0,
    data_completeness=0.30,
  )


def clear_regime_cache() -> None:
  """Test/CLI helper."""
  _CACHE.clear()


# ---- hysteresis layer --------------------------------------------------------


def _load_history(path: Path = HISTORY_FILE) -> list[dict]:
  if not path.exists():
    return []
  out: list[dict] = []
  try:
    with path.open("r", encoding="utf-8") as f:
      for line in f:
        line = line.strip()
        if not line:
          continue
        try:
          out.append(json.loads(line))
        except json.JSONDecodeError:
          continue
  except OSError as exc:
    logger.debug(f"regime history load failed: {exc}")
    return []
  return sorted(out, key=lambda r: r.get("as_of", ""))


def _append_history(record: dict, path: Path = HISTORY_FILE) -> None:
  try:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
      f.write(json.dumps(record, ensure_ascii=False) + "\n")
  except OSError as exc:
    logger.debug(f"regime history append failed: {exc}")


def clear_regime_history(path: Path = HISTORY_FILE) -> None:
  try:
    if path.exists():
      path.unlink()
  except OSError:
    pass


async def smoothed_regime(
  as_of: str | date,
  *,
  benchmark: str = _DEFAULT_BENCHMARK,
  ema_alpha: float = 0.5,
  history_path: Path = HISTORY_FILE,
) -> MarketRegime:
  """EMA-smoothed regime score for gradual regime transitions.

  ``smoothed = alpha * raw_score + (1 - alpha) * prior_smoothed_score``

  Rationale: hard hysteresis is binary (block vs allow), which either delays
  genuine fast reversals (e.g. Oct 2024) or whipsaws on noisy single bars.
  EMA produces a smooth weight transition — factor blends gradually move from
  bear-set to bull-set as the underlying score drifts.

  Bootstrap (no prior history): uses raw score directly.
  """
  ema_alpha = max(0.0, min(1.0, float(ema_alpha)))
  raw = await detect_market_regime(as_of, benchmark=benchmark)
  as_of_iso = raw.as_of.isoformat()

  history = [h for h in _load_history(history_path) if h.get("as_of", "") < as_of_iso]
  if history:
    prior_smoothed = float(history[-1].get("score", raw.regime_score))
    smoothed = ema_alpha * raw.regime_score + (1.0 - ema_alpha) * prior_smoothed
  else:
    smoothed = float(raw.regime_score)

  smoothed = max(0.0, min(1.0, smoothed))
  _append_history(
    {"as_of": as_of_iso, "raw": raw.label, "raw_score": float(raw.regime_score),
     "score": float(smoothed), "mode": "ema", "alpha": ema_alpha},
    history_path,
  )

  return MarketRegime(
    as_of=raw.as_of, benchmark=raw.benchmark,
    regime_score=smoothed,
    price_vs_ma200=raw.price_vs_ma200,
    ma200_slope_60d=raw.ma200_slope_60d,
    data_completeness=raw.data_completeness,
  )


async def confirm_regime(
  as_of: str | date,
  *,
  benchmark: str = _DEFAULT_BENCHMARK,
  hysteresis_periods: int = 2,
  history_path: Path = HISTORY_FILE,
) -> MarketRegime:
  """Detect the regime and apply an N-period confirmation filter.

  Algorithm:
    1. Detect raw regime via :func:`detect_market_regime`.
    2. Load prior records strictly before ``as_of``.
    3. If the last ``hysteresis_periods - 1`` recorded *raw* labels all match
       the current raw label, the switch is confirmed and the current label
       becomes the new confirmed label.
    4. Otherwise the previously confirmed label is kept (regime score also
       reverts to the prior confirmed score so downstream filters see a
       stable signal).
    5. Append the new ``{as_of, raw, confirmed, score}`` record.

  When ``hysteresis_periods <= 1`` confirmation is a no-op.
  """
  raw = await detect_market_regime(as_of, benchmark=benchmark)
  as_of_iso = raw.as_of.isoformat()

  if hysteresis_periods <= 1:
    _append_history(
      {"as_of": as_of_iso, "raw": raw.label, "confirmed": raw.label,
       "score": float(raw.regime_score)},
      history_path,
    )
    return raw

  history = [h for h in _load_history(history_path) if h.get("as_of", "") < as_of_iso]
  prior = history[-(hysteresis_periods - 1):] if history else []
  prior_raw = [h.get("raw") for h in prior]
  confirmed_label = raw.label
  confirmed_score = raw.regime_score

  if len(prior_raw) >= hysteresis_periods - 1 and all(
    lbl == raw.label for lbl in prior_raw
  ):
    confirmed_label = raw.label
    confirmed_score = raw.regime_score
  elif history:
    confirmed_label = history[-1].get("confirmed", raw.label)
    confirmed_score = float(history[-1].get("score", raw.regime_score))
    logger.info(
      f"regime[{as_of_iso}]: raw={raw.label} confirmed={confirmed_label} "
      f"(awaiting {hysteresis_periods}-period agreement)"
    )

  _append_history(
    {"as_of": as_of_iso, "raw": raw.label, "confirmed": confirmed_label,
     "score": float(confirmed_score)},
    history_path,
  )

  return MarketRegime(
    as_of=raw.as_of, benchmark=raw.benchmark,
    regime_score=confirmed_score,
    price_vs_ma200=raw.price_vs_ma200,
    ma200_slope_60d=raw.ma200_slope_60d,
    data_completeness=raw.data_completeness,
  )
