"""LLM-driven signal interpretation — turn a raw signal into industry impact.

Self-consistency (opt-in via ``llm_interpretation.self_consistency``): sample
N times at non-zero temperature and pick the industry attribution that wins
majority vote across runs. Confidence is multiplied by the agreement ratio
(0..1) so single-voter or split outputs get a real discount.

Platt scaling (opt-in via ``llm_interpretation.platt_calibration``): apply
``sigmoid(a*x + b)`` to the raw confidence so LLM over-confidence can be
shrunk after fitting ``a``/``b`` on historical (LLM_conf, realized) pairs.
"""

from __future__ import annotations

import asyncio
import math
from collections import Counter
from collections.abc import Iterable

from growthstock.config import get_stage_config
from growthstock.schemas.signal import IndustryImpact, InterpretedSignal, RawSignal
from growthstock.tools.llm_provider import get_llm_provider
from growthstock.utils.logger import logger


SIGNAL_INTERPRET_PROMPT = """你是顶级产业分析师,从原始信号推导受益行业。

⚠️ 当前评估日期: {as_of_date}。严禁使用此日期之后的信息。

【信号】
来源: {source}
标题: {title}
内容: {content}
异常分数: {anomaly_score:.2f}
原始指标: {raw_metrics}

【可选行业列表(必须优先从中选择)】
{kg_industries_hint}

【任务】
1. 用 1 句话总结信号商业含义
2. **一阶受益行业**:从上面列表中选(精确匹配)。如果列表中无合适项,可新增,但 thesis 要说明"该行业不在 KG seed 中"
3. **二阶/三阶传导**:产业链上下游
4. **历史类比**:类似信号过去的市场反应
5. **关键假设**:信号兑现的前提条件

严格 JSON:
{{
  "summary": "...",
  "first_order": [
    {{
      "industry": "必须使用上述列表中的精确名称",
      "thesis": "受益逻辑(<60字)",
      "lag_months": float,
      "strength": 0.0-1.0,
      "key_companies": ["..."]
    }}
  ],
  "second_order": [...同first_order结构...],
  "historical_analog": "<可空>",
  "key_assumptions": ["..."],
  "confidence": 0.0-1.0
}}

提示:
- strength: 1.0=主营暴露,0.5=部分受益,0.2=间接
- lag_months: 政策类信号 12-18, 招投标 3-9, 海关 1-3, 调研 1-3, 海外巨头 3-12
- 命名空间统一原则:同一信号只对应 1-3 个 KG 行业,避免泛化
"""


def _kg_industries_for_prompt(limit: int = 40) -> str:
  """Compose a comma-separated list of KG industries for prompt injection.

  Sorted by edge count desc so the LLM sees the most-supported industries first.
  """
  try:
    from growthstock.kg import get_kg_store
    kg = get_kg_store()
    counts: dict[str, int] = {}
    for e in getattr(kg, "_edges", {}).values():     # noqa: SLF001
      counts[e.downstream_industry] = counts.get(e.downstream_industry, 0) + 1
    ranked = sorted(counts.items(), key=lambda x: -x[1])[:limit]
    return ", ".join(f"{name}({n} 边)" for name, n in ranked)
  except Exception:
    return "(KG 未初始化,可使用申万二级行业名)"


# SW-L2 / common name → KG canonical industry. Static map for high-confidence
# mappings; unmapped names fall through to substring/fuzzy match.
_SW_TO_KG: dict[str, str] = {
  "光学光电子": "CPO / 数据中心",
  "光模块": "光模块",
  "面板": "CPO / 数据中心",
  "半导体设备": "半导体",
  "半导体材料": "半导体",
  "集成电路设计": "半导体",
  "半导体封测": "半导体封测",
  "通信设备": "5G-A / 通信",
  "通信配套服务": "5G-A / 通信",
  "通信工程及服务": "5G-A / 通信",
  "服务器": "CPO / 数据中心",
  "计算机设备": "CPO / 数据中心",
  "电源设备": "储能",
  "其他电源设备": "储能",
  "光伏设备": "光伏",
  "光伏": "光伏",
  "风电零部件": "风电",
  "锂电池": "电池",
  "锂电": "电池",
  "电池化学品": "电池",
  "电池材料": "电池",
  "钠离子电池": "钠离子电池",
  "固态电池": "固态电池",
  "汽车零部件": "汽车智能化",
  "电机": "人形机器人",
  "电机Ⅱ": "特高压",
  "电网设备Ⅱ": "特高压",
  "工控设备": "人形机器人",
  "传感器": "传感器",
  "激光设备": "激光设备",
  "航空装备": "低空经济",
  "航空装备Ⅱ": "低空经济",
  "航天装备": "卫星互联网",
  "航天装备Ⅱ": "卫星互联网",
  "卫星导航": "卫星互联网",
  "轨交设备": "轨道交通",
  "轨交零部件": "轨道交通",
  "轨道交通设备Ⅱ": "轨道交通",
  "医疗器械": "脑机接口",
  "医疗器械Ⅱ": "脑机接口",
  "医疗服务": "创新药 (CXO)",
  "化学制药": "创新药 (CXO)",
  "中药Ⅱ": "创新药 (CXO)",
  "高温超导": "可控核聚变",
  "特种金属功能材料": "稀土永磁",
  "稀土": "稀土永磁",
  "稀有金属": "稀土永磁",
  "磁性材料": "稀土永磁",
  "工业气体": "化工新材料",
  "化学制品": "化工新材料",
  "电子化学品": "化工新材料",
  "消费电子": "AIoT",
  "消费电子零部件及组装": "AIoT",
  "其他电子Ⅱ": "元器件 (电子上游)",
  "印制电路板": "PCB",
  "PCB": "PCB",
  "被动元件": "元器件 (电子上游)",
  "面板封装": "PCB",
  "制冷设备": "数据中心",
  "数据中心": "CPO / 数据中心",
  "增材制造": "3D 打印",
  "金属新材料": "稀土永磁",
}


def _normalize_industry_to_kg(name: str, kg_set: set[str]) -> str:
  """Map LLM-output industry name to KG canonical name.

  Resolution order: exact → static alias map → substring → fall through.
  Returns the KG-canonical name when found, else the original.
  """
  if not name:
    return name
  if name in kg_set:
    return name
  if name in _SW_TO_KG and _SW_TO_KG[name] in kg_set:
    return _SW_TO_KG[name]
  # substring containment (LLM uses a verbose phrasing of a KG name)
  for kg_name in kg_set:
    core = kg_name.split("/")[0].split("(")[0].strip()
    if core and (core in name or name in core):
      return kg_name
  return name


def _kg_industry_set() -> set[str]:
  """Return the set of canonical KG industry names. Empty if KG missing."""
  try:
    from growthstock.kg import get_kg_store
    kg = get_kg_store()
    return {e.downstream_industry for e in getattr(kg, "_edges", {}).values()}  # noqa: SLF001
  except Exception:
    return set()


def _platt_calibrate(raw: float, a: float, b: float) -> float:
  """Sigmoid Platt scaling. ``a=1, b=0`` is the identity transform."""
  raw = max(0.0, min(1.0, float(raw)))
  z = a * raw + b
  return 1.0 / (1.0 + math.exp(-z))


def _primary_industry(result: dict) -> str:
  """Top first-order industry from one LLM sample (empty string when missing)."""
  first = result.get("first_order") or []
  if not first:
    return ""
  return str(first[0].get("industry", ""))


async def _sample_interpretation(
  system: str, user: str, temperature: float,
) -> dict:
  """One LLM round. Caching is auto-bypassed when temperature > 0."""
  result, _stats = await get_llm_provider().complete_json(
    system=system, user=user, tier="sonnet", temperature=temperature,
  )
  return result


async def _self_consistent(
  system: str, user: str, n: int, temperature: float,
) -> tuple[dict, float]:
  """Run N samples; return (winning-vote result, agreement ratio in [0, 1])."""
  results = await asyncio.gather(*[
    _sample_interpretation(system, user, temperature) for _ in range(n)
  ])
  primaries = [_primary_industry(r) for r in results]
  votes = Counter(p for p in primaries if p)
  if not votes:
    return results[0] if results else {}, 0.0
  winner, win_count = votes.most_common(1)[0]
  agreement = win_count / max(1, len(primaries))
  best = next((r for r, p in zip(results, primaries) if p == winner), results[0])
  return best, agreement


async def _resolve_sc_enabled(sc_cfg: dict, signal: RawSignal) -> bool:
  """Apply regime-aware override for self-consistency.

  When ``enabled_by_regime`` is provided, the detected regime label for the
  signal's ``as_of_date`` selects the boolean. Falls back to ``enabled`` when
  detection fails or the regime label isn't in the override map.
  """
  base = bool(sc_cfg.get("enabled", False))
  by_regime = sc_cfg.get("enabled_by_regime") or {}
  if not by_regime:
    return base
  try:
    from growthstock.tools.market_regime import detect_market_regime
    regime = await detect_market_regime(signal.as_of_date)
    return bool(by_regime.get(regime.label, base))
  except Exception as exc:
    logger.debug(f"sc regime lookup failed ({exc}); using base={base}")
    return base


async def interpret_signal(signal: RawSignal) -> InterpretedSignal:
  cfg = get_stage_config("stage0").get("llm_interpretation", {}) or {}
  sc_cfg = cfg.get("self_consistency", {}) or {}
  platt_cfg = cfg.get("platt_calibration", {}) or {}

  prompt = SIGNAL_INTERPRET_PROMPT.format(
    as_of_date=signal.as_of_date,
    source=signal.source.value,
    title=signal.title,
    content=signal.content,
    anomaly_score=signal.anomaly_score,
    raw_metrics=signal.raw_metrics,
    kg_industries_hint=_kg_industries_for_prompt(),
  )
  system = "你是顶级产业分析师,从零星信号中嗅出产业拐点。"

  agreement: float = 1.0
  sc_enabled = await _resolve_sc_enabled(sc_cfg, signal)
  if sc_enabled:
    n = int(sc_cfg.get("n_samples", 3))
    t = float(sc_cfg.get("temperature", 0.3))
    if n > 1 and t > 0.0:
      result, agreement = await _self_consistent(system, prompt, n, t)
    else:
      result = await _sample_interpretation(system, prompt, 0.0)
  else:
    result = await _sample_interpretation(system, prompt, 0.0)

  kg_set = _kg_industry_set()

  def _impacts(items: list) -> list[IndustryImpact]:
    out: list[IndustryImpact] = []
    for it in items or []:
      try:
        raw_name = it["industry"]
        canon = _normalize_industry_to_kg(raw_name, kg_set) if kg_set else raw_name
        if canon != raw_name:
          logger.debug(f"industry remap: {raw_name} → {canon}")
        out.append(IndustryImpact(
          industry=canon,
          thesis=it.get("thesis", ""),
          lag_months=float(it.get("lag_months", 6.0)),
          strength=float(it.get("strength", 0.5)),
          key_companies=list(it.get("key_companies") or []),
        ))
      except Exception as exc:
        logger.debug(f"impact parse fail: {exc}")
    return out

  raw_conf = float(result.get("confidence", 0.5))
  # Multiply by agreement first (self-consistency vote share), then Platt-scale.
  blended = raw_conf * agreement
  if platt_cfg.get("enabled", False):
    blended = _platt_calibrate(
      blended,
      a=float(platt_cfg.get("a", 1.0)),
      b=float(platt_cfg.get("b", 0.0)),
    )

  return InterpretedSignal(
    signal_id=signal.signal_id,
    source=signal.source,
    as_of_date=signal.as_of_date,
    summary=result.get("summary", signal.title),
    first_order=_impacts(result.get("first_order", [])),
    second_order=_impacts(result.get("second_order", [])),
    historical_analog=result.get("historical_analog"),
    key_assumptions=list(result.get("key_assumptions") or []),
    confidence=float(blended),
    raw_signal=signal,
  )


async def interpret_signals_parallel(
  signals: Iterable[RawSignal], concurrency: int = 8
) -> list[InterpretedSignal]:
  sem = asyncio.Semaphore(concurrency)

  async def _one(s: RawSignal) -> InterpretedSignal:
    async with sem:
      return await interpret_signal(s)

  return await asyncio.gather(*[_one(s) for s in signals])
