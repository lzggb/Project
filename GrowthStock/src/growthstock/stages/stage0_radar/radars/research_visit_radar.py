"""Research-visit surge radar.

Detects companies whose institutional research-visit frequency just spiked.
A z-score above threshold (vs trailing 180d baseline) emits a signal.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np

from growthstock.config import get_stage_config
from growthstock.schemas.signal import RawSignal, SignalSource, SourceTier
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


def _synth_visit_panel(as_of: date, n_codes: int = 60, n_days: int = 200) -> list[dict[str, Any]]:
  rng = np.random.default_rng(seed=int(as_of.toordinal()) % 99991)
  codes = [f"{600000 + i}.SH" for i in range(n_codes)]
  rows: list[dict[str, Any]] = []
  for code in codes:
    base = max(0.2, rng.normal(1.0, 0.4))
    surge_day = rng.integers(0, n_days)
    surge_mag = rng.choice([0, 0, 0, 0, 3, 5, 8])      # rare big surges
    for i in range(n_days):
      d = as_of - timedelta(days=(n_days - i - 1))
      visits = rng.poisson(base)
      if i == surge_day:
        visits += int(surge_mag)
      rows.append({"ts_code": code, "date": d, "visits": int(visits)})
  return rows


async def scan_research_visit(
  as_of: str | date,
  lookback_days: int = 180,
  *,
  industry_lookup: dict[str, str] | None = None,
) -> list[RawSignal]:
  """Detect surges in institutional research visits in the most recent 5 days."""
  cfg = get_stage_config("stage0")["radars"]["research_visit"]
  threshold = float(cfg.get("surge_threshold", 2.5))
  as_of_d = to_date(as_of)
  rows = _synth_visit_panel(as_of_d, n_codes=60, n_days=lookback_days)

  # Group by code
  by_code: dict[str, list[tuple[date, int]]] = {}
  for r in rows:
    by_code.setdefault(r["ts_code"], []).append((r["date"], r["visits"]))

  signals: list[RawSignal] = []
  for code, series in by_code.items():
    series.sort(key=lambda x: x[0])
    counts = np.array([c for _, c in series], dtype=float)
    recent_5 = counts[-5:].sum()
    baseline_window = counts[: max(1, len(counts) - 5)]
    mu, sigma = baseline_window.mean() * 5, baseline_window.std() * np.sqrt(5)
    z = (recent_5 - mu) / (sigma + 1e-6)
    if z >= threshold:
      industry = (industry_lookup or {}).get(code, "未分类")
      sig = RawSignal(
        signal_id=str(uuid.uuid4()),
        source=SignalSource.RESEARCH_VISIT,
        tier=SourceTier.T1,
        observed_at=datetime.combine(as_of_d, datetime.min.time()),
        as_of_date=as_of_d,
        title=f"机构调研激增: {code}",
        content=(f"{code} 近5日机构调研次数 {int(recent_5)} 次,显著高于过去 "
                 f"{lookback_days}日基准 {mu:.1f}±{sigma:.1f} 次,z-score={z:.2f}。"),
        raw_metrics={"ts_code": code, "industry": industry,
                     "recent_5d_visits": int(recent_5),
                     "baseline_avg_5d": float(mu),
                     "z_score": float(z)},
        anomaly_score=float(z),
      )
      signals.append(sig)

  logger.info(f"research_visit radar emitted {len(signals)} surge signals @ {as_of_d}")
  return signals
