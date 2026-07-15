"""LLM-based qualitative moat augmentation.

Captures non-quantitative competitive advantages:
  - Brand strength / customer mindshare
  - Channel control / distribution moat
  - Customer switching cost / sticky relationships
  - Regulatory licenses / IP protection
  - Network effects / platform position

Returns a 0-1 score that the composer fuses with the quantitative moat factor.
Uses Haiku tier for cost; mock mode returns deterministic placeholder.
"""

from __future__ import annotations

import asyncio
import re

from growthstock.config import get_stage_config
from growthstock.schemas import UpstreamCandidate
from growthstock.tools.llm_provider import get_llm_provider
from growthstock.utils.logger import logger


# Static block — identical across every candidate; sent first so Anthropic
# prompt-caching can read it from cache (90% input-token discount). Placed in
# front of the variable block so the cacheable prefix is byte-stable.
QUAL_MOAT_STATIC = """你是顶级行业研究员,从 **7 个维度** 评估公司的非数据壁垒。

【任务】严格 JSON,**每个维度独立打分 0-1**:
{
  "brand_strength": 0.0-1.0,
  "tech_barrier": 0.0-1.0,
  "switching_cost": 0.0-1.0,
  "scale_advantage": 0.0-1.0,
  "network_effects": 0.0-1.0,
  "regulatory_moat": 0.0-1.0,
  "management_quality": 0.0-1.0,
  "qualitative_summary": "<≤100字总结最突出的 2-3 个壁垒>"
}

【维度语义】
- brand_strength       品牌力 / 客户认知度 (B2C 重要,B2B 看头部认证)
- tech_barrier         技术壁垒 / 专利护城河 / 工艺独家性
- switching_cost       客户切换成本 (绑定深度 / 认证周期 / 库存粘性)
- scale_advantage      规模效应 / 成本曲线 (单位成本随产能下降)
- network_effects      网络效应 / 双边市场 / 数据飞轮
- regulatory_moat      监管牌照 / 准入门槛 (能源/医疗/军工典型)
- management_quality   管理层质量 / 战略执行力 / 治理结构

【打分基线】
- 0.0-0.3: 该维度基本不构成壁垒
- 0.4-0.6: 该维度有壁垒但行业平均水平
- 0.7-0.9: 该维度是公司核心竞争优势之一
- >0.90: 该维度具备难以复制的壁垒 (谨慎使用)
"""

# Per-candidate variable block. Order preserved: header + identifiers + indicators.
QUAL_MOAT_VARIABLE = """【公司】{name} ({ts_code})
【下游行业】{industry}
【上游环节】{segments}

【已有数据指标(供参考,定性维度评估时不要重复使用)】
relation_strength = {strength:.2f}
stage 2 confidence = {confidence:.2f}
"""

_DIM_WEIGHTS = {
  "brand_strength": 0.10,
  "tech_barrier": 0.25,         # 半导体/科技场景下最重要
  "switching_cost": 0.20,        # 上游供应链典型壁垒
  "scale_advantage": 0.15,
  "network_effects": 0.05,
  "regulatory_moat": 0.10,
  "management_quality": 0.15,
}


async def evaluate_qualitative_moat(
  candidate: UpstreamCandidate,
) -> tuple[float, str]:
  """Returns (score 0-1, summary)."""
  cfg = get_stage_config("stage3")["llm_moat_augmentation"]
  if not cfg.get("enabled", True):
    return 0.5, "(LLM moat augmentation disabled)"

  segments = ",".join(s.segment_name for s in candidate.upstream_segments) or "未知"
  variable_part = QUAL_MOAT_VARIABLE.format(
    name=candidate.name,
    ts_code=candidate.ts_code,
    industry=candidate.downstream_industry,
    segments=segments,
    strength=candidate.relation_strength,
    confidence=candidate.confidence,
  )
  try:
    result, _stats = await get_llm_provider().complete_json(
      system="你是顶级行业研究员,负责评估非数据壁垒,从 7 个维度独立打分。",
      user=variable_part,
      cache_user_prefix=QUAL_MOAT_STATIC,
      tier="haiku",
      temperature=0.0,
    )
    # P1.1 — composite 7-dimension score using domain weights
    dim_scores: dict[str, float] = {}
    for dim in _DIM_WEIGHTS.keys():
      v = result.get(dim)
      if isinstance(v, (int, float)):
        dim_scores[dim] = _clamp(v, 0.0, 1.0)
      elif isinstance(v, str):
        # Tolerant fallback for legacy "weak/moderate/strong" outputs
        mapping = {"weak": 0.25, "low": 0.25, "none": 0.10,
                   "moderate": 0.55, "medium": 0.55, "partial": 0.50,
                   "strong": 0.85, "high": 0.85}
        dim_scores[dim] = mapping.get(v.lower().strip(), 0.5)
      else:
        dim_scores[dim] = 0.5
    score = sum(dim_scores[d] * w for d, w in _DIM_WEIGHTS.items())
    summary = (result.get("qualitative_summary") or "")[:200]
    return float(_clamp(score, 0.0, 1.0)), summary
  except Exception as exc:
    logger.warning(f"qual moat eval failed for {candidate.ts_code}: {exc}")
    return 0.5, "(eval failed — fallback to neutral 0.5)"


def _clamp(x, lo, hi):
  try:
    return max(lo, min(hi, float(x)))
  except Exception:
    return 0.5


async def evaluate_batch(
  candidates: list[UpstreamCandidate],
) -> dict[str, tuple[float, str]]:
  cfg = get_stage_config("stage3")["llm_moat_augmentation"]
  if not cfg.get("enabled", True):
    return {c.ts_code: (0.5, "") for c in candidates}

  max_conc = int(cfg.get("max_concurrent", 6))
  sem = asyncio.Semaphore(max_conc)

  async def _one(c: UpstreamCandidate):
    async with sem:
      return c.ts_code, await evaluate_qualitative_moat(c)

  results = await asyncio.gather(*[_one(c) for c in candidates])
  return dict(results)


# regex import kept for potential future free-text parsing
_ = re
