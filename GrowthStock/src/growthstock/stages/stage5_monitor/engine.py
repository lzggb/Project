"""Monitor engine — periodically re-evaluates a held portfolio.

Detection rules:
  1. Signal invalidation: composite_score drop > N% since last evaluation
  2. Red-line re-trigger: previously clean stock now hits hard_block
  3. Price drift: large drop vs. inception price (-15%/-20% stops)
  4. Weight drift: actual weight deviates > 5% from target

Outputs MonitorReport with alerts + rebalance trigger flag.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from growthstock.schemas import FinalPick, Portfolio
from growthstock.stages.stage4_risk.data_prep import fetch_risk_bundle
from growthstock.stages.stage4_risk.dimensions import DIMENSION_REGISTRY
from growthstock.stages.stage4_risk.red_line_engine import compile_rules, evaluate_rules
from growthstock.stages.stage5_monitor.alerts import (
  Alert,
  AlertSeverity,
  AlertSink,
)
from growthstock.utils.logger import logger


@dataclass
class HoldingSnapshot:
  ts_code: str
  name: str
  industry: str
  target_weight: float
  inception_price: float | None = None
  inception_health: float = 0.0
  inception_composite: float = 0.0


@dataclass
class MonitorReport:
  generated_at: datetime
  alerts: list[Alert] = field(default_factory=list)
  rebalance_recommended: bool = False
  rebalance_reasons: list[str] = field(default_factory=list)
  current_metrics: dict[str, Any] = field(default_factory=dict)

  def to_dict(self) -> dict:
    return {
      "generated_at": self.generated_at.isoformat(),
      "rebalance_recommended": self.rebalance_recommended,
      "rebalance_reasons": list(self.rebalance_reasons),
      "alerts": [a.to_dict() for a in self.alerts],
      "current_metrics": self.current_metrics,
    }


class MonitorEngine:
  def __init__(
    self,
    *,
    signal_drop_threshold: float = 0.20,
    price_stop_loss: float = -0.15,
    weight_deviation_threshold: float = 0.05,
    rebalance_score_drop_pct: float = 0.30,
    alert_sink: AlertSink | None = None,
  ) -> None:
    self.signal_drop_threshold = signal_drop_threshold
    self.price_stop_loss = price_stop_loss
    self.weight_deviation_threshold = weight_deviation_threshold
    self.rebalance_score_drop_pct = rebalance_score_drop_pct
    self.sink = alert_sink or AlertSink()

  async def check(
    self, holdings: list[HoldingSnapshot], *, as_of: str | date,
    current_weights: dict[str, float] | None = None,
  ) -> MonitorReport:
    """Re-evaluate each holding; emit alerts and a rebalance recommendation."""
    alerts: list[Alert] = []
    reasons: list[str] = []
    current_weights = current_weights or {h.ts_code: h.target_weight for h in holdings}
    rules = compile_rules()
    now = datetime.now(tz=timezone.utc)
    current_metrics: dict[str, Any] = {}

    bundles = await asyncio.gather(*[
      fetch_risk_bundle(h.ts_code, as_of) for h in holdings
    ])

    score_drops = 0
    redline_hits = 0
    for h, bundle in zip(holdings, bundles):
      dims = {}
      raw_metrics: dict = {}
      for name, fn in DIMENSION_REGISTRY.items():
        ds, raw = fn(bundle)
        dims[name] = ds
        raw_metrics.update(raw)

      # 1) Red line re-evaluation
      hard, warn = evaluate_rules(raw_metrics, rules)
      if hard:
        for h_reason in hard:
          alerts.append(Alert(
            timestamp=now, severity=AlertSeverity.CRITICAL,
            category="red_line", ts_code=h.ts_code,
            message=f"{h.name}: 触发红线 {h_reason}",
          ))
        redline_hits += 1
        reasons.append(f"{h.ts_code} 触发红线")

      # 2) Signal invalidation — composite proxy = weighted dims
      curr_composite = sum(d.score for d in dims.values()) / max(1, len(dims)) * 100.0
      delta_pct = (
        (h.inception_composite - curr_composite) / max(1.0, h.inception_composite)
        if h.inception_composite else 0.0
      )
      if delta_pct > self.signal_drop_threshold:
        alerts.append(Alert(
          timestamp=now, severity=AlertSeverity.WARNING,
          category="signal", ts_code=h.ts_code,
          message=f"{h.name}: 评分下降 {delta_pct:.1%} "
                  f"(从 {h.inception_composite:.1f} → {curr_composite:.1f})",
          metadata={"delta_pct": delta_pct,
                    "current_composite": curr_composite},
        ))
        if delta_pct >= self.rebalance_score_drop_pct:
          score_drops += 1
          reasons.append(f"{h.ts_code} 评分降幅 {delta_pct:.0%}")

      # 3) Price drop vs inception
      if h.inception_price and bundle.price_returns_252d.size > 0:
        # Reconstruct latest price by compounding from inception window
        recent_rets = bundle.price_returns_252d
        latest_factor = float(np.prod(1.0 + recent_rets[-min(60, len(recent_rets)):]))
        # Crude proxy: factor = current / inception
        change = latest_factor - 1.0
        if change <= self.price_stop_loss:
          alerts.append(Alert(
            timestamp=now, severity=AlertSeverity.CRITICAL,
            category="price", ts_code=h.ts_code,
            message=f"{h.name}: 价格回撤 {change:.1%} 突破止损线",
            metadata={"change": change},
          ))
          reasons.append(f"{h.ts_code} 触发止损")

      # 4) Weight drift
      cur_w = current_weights.get(h.ts_code, h.target_weight)
      drift = cur_w - h.target_weight
      if abs(drift) > self.weight_deviation_threshold:
        alerts.append(Alert(
          timestamp=now, severity=AlertSeverity.INFO,
          category="drift", ts_code=h.ts_code,
          message=f"{h.name}: 权重偏离 {drift:+.1%} "
                  f"(目标 {h.target_weight:.1%} → 当前 {cur_w:.1%})",
          metadata={"target": h.target_weight, "actual": cur_w, "drift": drift},
        ))

      current_metrics[h.ts_code] = {
        "name": h.name,
        "industry": h.industry,
        "composite_proxy": curr_composite,
        "inception_composite": h.inception_composite,
        "delta_pct": delta_pct,
        "current_weight": cur_w,
        "target_weight": h.target_weight,
        "data_source": bundle.source,
      }

    rebalance = (
      redline_hits > 0
      or score_drops >= max(2, int(len(holdings) * 0.15))
    )
    await self.sink.emit_many(alerts)
    return MonitorReport(
      generated_at=now,
      alerts=alerts,
      rebalance_recommended=rebalance,
      rebalance_reasons=list(dict.fromkeys(reasons)),
      current_metrics=current_metrics,
    )

  @staticmethod
  def holdings_from_portfolio(port: Portfolio) -> list[HoldingSnapshot]:
    """Convert a Portfolio into MonitorEngine holdings (inception baseline)."""
    out: list[HoldingSnapshot] = []
    for p in port.picks:
      out.append(HoldingSnapshot(
        ts_code=p.ts_code, name=p.name,
        industry=p.downstream_industry,
        target_weight=float(p.target_weight),
        inception_health=float(p.health_score),
        inception_composite=float(p.composite_score),
      ))
    return out

  @staticmethod
  def save_report(report: MonitorReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
      json.dump(report.to_dict(), f, ensure_ascii=False, indent=2, default=str)


def render_markdown_report(report: MonitorReport) -> str:
  """Single-file Markdown daily report (for email / Slack / dashboards)."""
  lines: list[str] = []
  lines.append(f"# 📊 GrowthStock Monitor — {report.generated_at:%Y-%m-%d %H:%M UTC}")
  lines.append("")
  reb = "✅ Hold" if not report.rebalance_recommended else "🔁 **Rebalance recommended**"
  lines.append(f"**Status**: {reb}")
  if report.rebalance_reasons:
    lines.append("\n**Reasons**:")
    for r in report.rebalance_reasons:
      lines.append(f"- {r}")
  lines.append("\n## Alerts")
  if not report.alerts:
    lines.append("_no alerts_")
  else:
    by_sev: dict[str, list[Alert]] = {"critical": [], "warning": [], "info": []}
    for a in report.alerts:
      by_sev.setdefault(a.severity.value, []).append(a)
    for sev in ("critical", "warning", "info"):
      items = by_sev.get(sev) or []
      if not items:
        continue
      icon = {"critical": "🚨", "warning": "⚠", "info": "ℹ"}[sev]
      lines.append(f"\n### {icon} {sev.upper()} ({len(items)})")
      for a in items:
        target = f"`{a.ts_code}` " if a.ts_code else ""
        lines.append(f"- {target}**{a.category}** — {a.message}")
  lines.append("\n## Holdings snapshot")
  lines.append("\n| Code | Name | 行业 | 当前权重 | 目标 | 评分变化 |")
  lines.append("|------|------|------|---------:|-----:|---------:|")
  for ts_code, m in report.current_metrics.items():
    delta = m.get("delta_pct", 0.0)
    lines.append(
      f"| `{ts_code}` | {m['name']} | {m['industry']} "
      f"| {m['current_weight']:.1%} | {m['target_weight']:.1%} "
      f"| {-delta:+.1%} |"
    )
  return "\n".join(lines)
