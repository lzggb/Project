"""Customs (HS code) anomaly radar — monthly import/export volume z-score."""

from __future__ import annotations

import uuid
from datetime import date, datetime, timedelta

import numpy as np

from growthstock.config import get_stage_config
from growthstock.schemas.signal import RawSignal, SignalSource, SourceTier
from growthstock.stages.stage0_radar.anomaly_detector import (
  seasonal_anomaly,
  zscore_anomaly,
)
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


HS_CODE_INDUSTRY_MAP = {
  "8541": "半导体",
  "8542": "集成电路",
  "8517": "通信设备",
  "8504": "电源设备",
  "8703": "汽车",
  "8528": "光学光电子",
}


def _synth_customs(as_of: date, n_months: int = 24) -> dict[str, list[float]]:
  """Synthetic monthly export amounts per HS code."""
  rng = np.random.default_rng(seed=int(as_of.toordinal()) % 99971)
  out: dict[str, list[float]] = {}
  for code in HS_CODE_INDUSTRY_MAP.keys():
    base = rng.uniform(50, 200)                 # billion CNY
    trend = rng.uniform(-0.5, 1.0)
    series = []
    for m in range(n_months):
      noise = rng.normal(0, base * 0.06)
      v = base + trend * m + noise
      series.append(float(max(0.0, v)))
    # Inject one big anomaly in last month for some codes
    if rng.random() < 0.4:
      series[-1] *= rng.uniform(1.3, 1.8)
    out[code] = series
  return out


async def scan_customs(as_of: str | date, lookback_months: int = 24) -> list[RawSignal]:
  cfg = get_stage_config("stage0")["radars"]["customs"]
  threshold = float(cfg.get("anomaly_threshold", 2.0))
  stl_cfg = get_stage_config("stage0")["anomaly_detection"].get("stl", {}) or {}
  use_stl = bool(stl_cfg.get("enabled", True))
  stl_period = int(stl_cfg.get("period", 12))
  stl_min = int(stl_cfg.get("min_periods", 24))

  as_of_d = to_date(as_of)
  watch = set(cfg.get("hs_codes_watch", []))

  panels = _synth_customs(as_of_d, n_months=lookback_months)
  signals: list[RawSignal] = []

  for code, series in panels.items():
    if watch and code not in watch:
      continue
    arr = np.array(series)
    if use_stl and len(arr) >= stl_min:
      # Deseasonalized Z on STL residual — robust to monthly cycle effects.
      z = seasonal_anomaly(arr.tolist(), period=stl_period)
      method = "STL+Z"
    else:
      z = zscore_anomaly(arr[:-1].tolist(), float(arr[-1]))
      method = "Z"
    if abs(z) < threshold:
      continue

    baseline = arr[:-1]
    mu, sigma = float(baseline.mean()), float(baseline.std())
    direction = "激增" if z > 0 else "骤降"
    industry = HS_CODE_INDUSTRY_MAP[code]
    signals.append(RawSignal(
      signal_id=str(uuid.uuid4()),
      source=SignalSource.CUSTOMS,
      tier=SourceTier.T2,
      observed_at=datetime.combine(as_of_d.replace(day=1), datetime.min.time()),
      as_of_date=as_of_d,
      title=f"HS{code} ({industry}) 月度出口{direction}",
      content=(f"HS编码 {code} ({industry}) 最近一个月出口金额 "
               f"{arr[-1]:.1f}亿元,显著{direction}于历史均值 "
               f"{mu:.1f}±{sigma:.1f},{method} z-score={z:.2f}。"
               f"通常领先国内相关产业景气 1-3 个月。"),
      raw_metrics={"hs_code": code, "industry": industry,
                   "latest": float(arr[-1]), "baseline_mean": mu,
                   "baseline_std": sigma, "z_score": float(z),
                   "anomaly_method": method},
      anomaly_score=float(abs(z)),
    ))

  logger.info(f"customs radar emitted {len(signals)} signals")
  return signals
