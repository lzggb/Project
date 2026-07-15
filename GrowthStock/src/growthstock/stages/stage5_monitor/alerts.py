"""Alert schema + emission channels (stdout + webhook)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

import httpx

from growthstock.utils.logger import logger


class AlertSeverity(StrEnum):
  INFO = "info"
  WARNING = "warning"
  CRITICAL = "critical"


@dataclass
class Alert:
  timestamp: datetime
  severity: AlertSeverity
  category: str                            # 'signal' | 'red_line' | 'drift' | 'price'
  ts_code: str | None
  message: str
  metadata: dict[str, Any] = field(default_factory=dict)

  def to_dict(self) -> dict:
    return {
      "timestamp": self.timestamp.isoformat(),
      "severity": self.severity.value,
      "category": self.category,
      "ts_code": self.ts_code,
      "message": self.message,
      "metadata": self.metadata,
    }

  def render(self) -> str:
    icon = {"info": "ℹ", "warning": "⚠", "critical": "🚨"}[self.severity.value]
    head = f"[{self.severity.value.upper()}]"
    target = f"{self.ts_code} " if self.ts_code else ""
    return f"{icon} {head} {target}({self.category}) — {self.message}"


class AlertSink:
  """Pluggable sink. Stdout is always on; webhook only if URL provided."""

  def __init__(self, webhook_url: str | None = None) -> None:
    self.webhook_url = webhook_url

  async def emit(self, alert: Alert) -> None:
    logger.info(alert.render())
    if not self.webhook_url:
      return
    try:
      async with httpx.AsyncClient(timeout=8.0) as client:
        await client.post(self.webhook_url, json=alert.to_dict())
    except Exception as exc:                  # pragma: no cover
      logger.warning(f"alert webhook failed: {exc}")

  async def emit_many(self, alerts: list[Alert]) -> None:
    await asyncio.gather(*(self.emit(a) for a in alerts), return_exceptions=True)
