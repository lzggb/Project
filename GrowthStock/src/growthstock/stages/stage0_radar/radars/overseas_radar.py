"""Overseas giant radar — major US/HK tech events as leading indicators."""

from __future__ import annotations

import uuid
from datetime import date, datetime, timedelta

from growthstock.schemas.signal import RawSignal, SignalSource, SourceTier
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


def _overseas_events_seed() -> list[dict]:
  return [
    {
      "title": "英伟达 GTC 大会:Blackwell Ultra + Rubin 路线图发布",
      "content": "NVIDIA 公布下一代 Rubin GPU 路线图,2027 年量产,采用 HBM4,"
                 "互联带宽提升 3 倍。配套液冷需求显著增长。",
      "subject": "nvda",
      "days_ago": 7,
    },
    {
      "title": "特斯拉 Robotaxi 发布会:Cybercab 量产规划",
      "content": "特斯拉确认 Cybercab 2026 年内启动小规模量产,前期产能 5 万台/年,"
                 "并披露自研 FSD 芯片性能数据。",
      "subject": "tsla",
      "days_ago": 14,
    },
    {
      "title": "苹果秋季发布会:iPhone 17 Pro 引入卫星通信升级",
      "content": "iPhone 17 Pro 系列卫星通信支持双向语音,带动卫星射频前端、"
                 "天线、模组供应链。",
      "subject": "aapl",
      "days_ago": 22,
    },
    {
      "title": "Meta + Google 财报指引 AI 资本开支再上调",
      "content": "META 上调 2026 Capex 至 1300 亿美元,GOOG 上调至 1100 亿,"
                 "加大对 AI 训练/推理基础设施投入。",
      "subject": "ms_meta_google_earnings",
      "days_ago": 9,
    },
  ]


async def scan_overseas(as_of: str | date, lookback_days: int = 45) -> list[RawSignal]:
  as_of_d = to_date(as_of)
  signals: list[RawSignal] = []
  for ev in _overseas_events_seed():
    pub = as_of_d - timedelta(days=ev["days_ago"])
    if (as_of_d - pub).days > lookback_days:
      continue
    signals.append(RawSignal(
      signal_id=str(uuid.uuid4()),
      source=SignalSource.OVERSEAS,
      tier=SourceTier.T1,
      observed_at=datetime.combine(pub, datetime.min.time()),
      as_of_date=as_of_d,
      title=ev["title"],
      content=ev["content"],
      raw_metrics={"subject": ev["subject"]},
      anomaly_score=0.0,
    ))
  logger.info(f"overseas radar emitted {len(signals)} signals")
  return signals
