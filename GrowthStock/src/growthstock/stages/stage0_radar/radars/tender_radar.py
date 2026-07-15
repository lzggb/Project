"""Tender / public procurement radar.

Detects abnormal aggregation of large public-procurement events around a theme.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime, timedelta

from growthstock.config import get_stage_config
from growthstock.schemas.signal import RawSignal, SignalSource, SourceTier
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


def _seed_tenders() -> list[dict]:
  return [
    {
      "title": "国家电网集中招标:特高压主设备 (180亿元)",
      "content": "国家电网启动 ±800kV 特高压换流变压器、GIS 等主设备集中采购,"
                 "总规模 180 亿元,创近年新高。中标厂商集中于头部电气设备龙头。",
      "amount_cny": 18e9,
      "theme": "特高压",
      "days_ago": 3,
    },
    {
      "title": "三大运营商 5G-A 设备集采:240 亿元",
      "content": "中国移动、电信、联通联合启动 5G-Advanced 基站设备集采,"
                 "覆盖 64TR、128TR 大规模天线,通信主设备厂商受益明显。",
      "amount_cny": 24e9,
      "theme": "5G-A",
      "days_ago": 11,
    },
    {
      "title": "国铁集团动车组采购:155 列",
      "content": "国铁集团一次性采购 155 列复兴号动车组,合同金额约 350 亿元,"
                 "轨道交通装备龙头新签订单同比 +60%。",
      "amount_cny": 35e9,
      "theme": "轨道交通",
      "days_ago": 25,
    },
  ]


async def scan_tender(as_of: str | date, lookback_days: int = 60) -> list[RawSignal]:
  cfg = get_stage_config("stage0")["radars"]["tender"]
  threshold = float(cfg.get("amount_threshold", 1e7))
  as_of_d = to_date(as_of)

  signals: list[RawSignal] = []
  for t in _seed_tenders():
    if t["amount_cny"] < threshold:
      continue
    pub = as_of_d - timedelta(days=t["days_ago"])
    if (as_of_d - pub).days > lookback_days:
      continue
    signals.append(RawSignal(
      signal_id=str(uuid.uuid4()),
      source=SignalSource.TENDER,
      tier=SourceTier.T2,
      observed_at=datetime.combine(pub, datetime.min.time()),
      as_of_date=as_of_d,
      title=t["title"],
      content=t["content"],
      raw_metrics={"amount_cny": t["amount_cny"], "theme": t["theme"]},
      anomaly_score=t["amount_cny"] / threshold,
    ))
  logger.info(f"tender radar emitted {len(signals)} signals")
  return signals
