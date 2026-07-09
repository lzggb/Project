"""LLM-driven investment thesis (≤150 chars) for Top-N final picks.

Sonnet tier; mock mode returns deterministic placeholder.

P0 fix: prompt now anchors the LLM on real report-period data instead of
letting it fall back on training-set memory. See reports/2026_reliability_
assessment.md for the failure mode this addresses (立昂微 case).
"""

from __future__ import annotations

import asyncio
from datetime import date

from growthstock.config import get_stage_config
from growthstock.schemas import FinalPick
from growthstock.stages.stage4_risk.data_prep import RiskBundle
from growthstock.tools.llm_provider import get_llm_provider
from growthstock.utils.logger import logger


THESIS_PROMPT = """你是顶级基金经理,为投资组合撰写候选股投资逻辑。
严格控制字数:thesis ≤150 字 / catalysts ≤3 项 / risks ≤2 项。

【报告基准日 as_of】{as_of_date}
【最新可用财务期】{latest_report_period}
【近 {n_periods} 期累计净利润(亿元, YTD)】{quarterly_ni_str}
【近 {n_periods} 期累计营业收入(亿元, YTD)】{quarterly_rev_str}

【公司】{name} ({ts_code})
【下游行业】{industry}
【Stage 3 综合潜力分】{stage3_score:.1f}
【健康度评分】{health_score:.1f}/100
【已识别警告】{warnings}

【维度评分】
- 财务健康: {fin:.2f}
- 估值安全: {val:.2f}
- 流动性:   {liq:.2f}
- 黑天鹅:   {tail:.2f}
- 技术风险: {tech:.2f}

【关键数值】
PE 历史分位 {pe_pct:.0%} | Altman Z {z:.2f} | Piotroski F {f}/9
商誉/净资产 {goodwill:.2f} | 质押率 {pledge:.0%}

请输出严格 JSON:
{{
  "thesis": "<≤150字投资逻辑,落到产业链卖铲人角度>",
  "key_catalysts": ["...", "...", "..."],
  "key_risks": ["...", "..."]
}}

【重要约束】
- 严禁使用训练数据里对该公司的历史经营记忆。仅基于本 prompt 提供的数值。
- 描述盈利/亏损状态时必须引用最新可用财务期(如"截至 {latest_report_period}
  累计净利 X 亿元")。禁止使用"可能已扭亏""据悉""预计"等推测措辞。
- 若季度序列为空或数据待补,明确写"季度数据缺失,谨慎参考"。
- catalysts 聚焦业绩拐点/政策/新订单/产品迭代;risks 聚焦估值/客户集中/技术替代/财务。
- Piotroski F 是"本期 vs 上期"的 YoY 改善计数;引用时必须结合最新报告期。
"""


def _format_series(series: list[tuple[date, float]], scale: float = 1e8) -> str:
  """Render newest-first (date, cumulative_value) list as human string.

  Values divided by scale (default 1e8 → 亿元). Empty → "数据待补"."""
  if not series:
    return "数据待补"
  return " | ".join(f"{d.isoformat()}: {v / scale:.2f}" for d, v in series)


async def write_thesis(
  pick: FinalPick, *, bundle: RiskBundle | None, as_of_date: str,
) -> dict:
  dims = pick.dimensions
  flags = pick.risk_flags

  # Pull the concrete report-period data straight from RiskBundle so the
  # LLM cannot substitute training-set memory.
  if bundle is not None:
    latest = bundle.latest_report_period.isoformat() if bundle.latest_report_period else "数据待补"
    ni_series = bundle.quarterly_net_income[:4]
    rev_series = bundle.quarterly_revenue[:4]
  else:
    latest = "数据待补"
    ni_series = []
    rev_series = []

  prompt = THESIS_PROMPT.format(
    as_of_date=as_of_date or "未指定",
    latest_report_period=latest,
    n_periods=max(1, len(ni_series)),
    quarterly_ni_str=_format_series(ni_series),
    quarterly_rev_str=_format_series(rev_series),
    name=pick.name, ts_code=pick.ts_code,
    industry=pick.downstream_industry,
    stage3_score=pick.stage3_total_score,
    health_score=pick.health_score,
    warnings=", ".join(flags.warnings) or "无",
    fin=dims.get("financial").score if "financial" in dims else 0.0,
    val=dims.get("valuation").score if "valuation" in dims else 0.0,
    liq=dims.get("liquidity").score if "liquidity" in dims else 0.0,
    tail=dims.get("tail_risk").score if "tail_risk" in dims else 0.0,
    tech=dims.get("technical").score if "technical" in dims else 0.0,
    pe_pct=flags.pe_percentile_5y,
    z=flags.z_score,
    f=flags.f_score,
    goodwill=flags.goodwill_to_equity,
    pledge=flags.pledge_ratio,
  )
  try:
    result, _stats = await get_llm_provider().complete_json(
      system="你是顶级基金经理,擅长产业链卖铲人逻辑撰写。",
      user=prompt,
      tier="sonnet",
      temperature=0.0,
    )
    return {
      "thesis": (result.get("thesis") or "")[:200],
      "key_catalysts": list(result.get("key_catalysts") or [])[:3],
      "key_risks": list(result.get("key_risks") or [])[:2],
    }
  except Exception as exc:
    logger.warning(f"thesis write failed for {pick.ts_code}: {exc}")
    return {"thesis": f"(thesis generation failed: {exc})",
            "key_catalysts": [], "key_risks": []}


async def write_theses_batch(
  picks: list[FinalPick], *,
  bundles: dict[str, RiskBundle] | None = None,
  as_of_date: str = "",
) -> None:
  cfg = get_stage_config("stage4")["llm_thesis"]
  if not cfg.get("enabled", True):
    return
  top_n = int(cfg.get("top_n", 30))
  max_conc = int(cfg.get("max_concurrent", 6))
  target = picks[:top_n]
  sem = asyncio.Semaphore(max_conc)
  bundles = bundles or {}

  async def _one(p: FinalPick):
    async with sem:
      result = await write_thesis(
        p, bundle=bundles.get(p.ts_code), as_of_date=as_of_date,
      )
      thesis = (result.get("thesis") or "").strip()
      if thesis and not thesis.startswith("(thesis generation failed"):
        p.investment_thesis = thesis
      if result.get("key_catalysts"):
        p.key_catalysts = list(result["key_catalysts"])
      if result.get("key_risks"):
        p.key_risks = list(result["key_risks"])

  await asyncio.gather(*[_one(p) for p in target])
  logger.info(f"thesis_writer: wrote {len(target)} theses (as_of={as_of_date})")
