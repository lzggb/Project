"""Path B — research-report LLM extraction with hallucination guards.

Pipeline per industry:
  1. RAG retrieve top-K relevant research reports (point-in-time strict).
  2. Build batched prompts with explicit "quote-required" rules.
  3. Parse JSON; reject items lacking evidence_quote or non-A-share matches.
  4. Resolve to ts_codes via EntityResolver.
  5. Cross-report voting: same (company, segment) appearing in ≥2 distinct reports → confidence boost.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from datetime import date

from growthstock.config import get_stage_config
from growthstock.schemas import (
  Evidence,
  UpstreamCandidate,
  UpstreamSegment,
)
from growthstock.tools.entity_resolver import Company, get_entity_resolver
from growthstock.tools.llm_provider import get_llm_provider
from growthstock.tools.rag import get_rag, retrieve_context
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


SUPPLY_CHAIN_EXTRACT_PROMPT = """⚠️ 严格时间约束:当前日期 {as_of_date}。
- 严禁使用 {as_of_date} 之后的信息

【任务】从研报中抽取 {industry} 行业的**A股上市**上游供应商,**并提取增长信号**

【研报全文】
{report_text}

【严格规则】
1. 只抽取研报中**明确提及**的 A 股上市公司
2. 必须给出**原文引用** (evidence_quote ≤ 50字,必须是原文片段)
3. 不要联想、不要补充背景知识
4. 公司名必须是研报中出现过的写法
5. 若研报说"主要供应商包括 X、Y、Z 等",只抽 X/Y/Z,不要因"等"暗示其他
6. **市占率/订单/国产替代** 必须在研报中能找到对应文字 (报告未提则填 null)

【输出 JSON】
{{
  "upstream_segments": [
    {{
      "segment_name": "如 光芯片/PCB/磁性材料",
      "description": "环节定位 (≤30字)",
      "key_technologies": ["..."],
      "key_materials": ["..."],
      "key_companies": [
        {{
          "name": "公司原文名称",
          "evidence_quote": "≤50字原文",
          "relation_strength": 0.0-1.0,
          "business_exposure_hint": "主营|重要|部分|试产",
          "market_share_pct": 0.0-1.0 或 null,
          "orders_growth_hint": "high|moderate|flat|declining|null",
          "domestic_replacement_level": "high|moderate|low|null",
          "key_customer_names": ["客户公司原文名 1", "客户公司原文名 2"]
        }}
      ]
    }}
  ]
}}

【字段语义】
- relation_strength: 1.0 主营 / 0.7 重要 (20-50%) / 0.4 业务之一 (5-20%) / 0.2 边缘
- market_share_pct: 该公司在该 segment 的市占率小数 (0.30 表示 30%),
                   仅当研报明确披露"市占率 XX%"或"国内份额第一/第二/第三"时填,否则 null
- orders_growth_hint:
    - high       = 研报提及"在手订单饱满/订单同比大幅增长/产能满产"
    - moderate   = "订单稳健/订单充裕"
    - flat       = "订单稳定"
    - declining  = "订单承压/下滑"
    - null       = 研报未提及
- domestic_replacement_level:
    - high     = "国产替代加速/国产化率显著提升/卡脖子突破"
    - moderate = "国产化稳步推进"
    - low      = "国产化率较低/进口依赖高" (即下游空间大)
    - null     = 研报未提及
- key_customer_names: 研报中明确列出的"下游主要客户"公司名 (≤5 个),
                     用于多 hop 客户关系图谱构建。无则空数组 [].
                     仅填**报告中点名提到**的客户,不要联想"宁德/比亚迪/华为"等
                     默认大客户。
"""

_ORDERS_HINT_TO_NUM = {
  "high": 0.50, "moderate": 0.20, "flat": 0.0,
  "declining": -0.15,
}
_DOMESTIC_HINT_TO_NUM = {
  "high": 0.85, "moderate": 0.55, "low": 0.25,
}


def _exposure_hint_to_strength_floor(hint: str | None) -> float:
  m = {"主营": 0.85, "重要": 0.65, "部分": 0.40, "试产": 0.20}
  return m.get((hint or "").strip(), 0.0)


def _exposure_hint_to_main_business(hint: str | None) -> float | None:
  """Map research-report exposure hint to main_business_match score.

  Returns None when the analyst didn't tag exposure (don't penalise — Path A
  may still vouch via SW L3 match in cross_validate).
  """
  m = {"主营": 1.0, "重要": 0.75, "部分": 0.45, "试产": 0.25}
  v = m.get((hint or "").strip())
  return v


async def extract_research_llm_path(
  industry: str, as_of: str | date,
) -> list[UpstreamCandidate]:
  cfg = get_stage_config("stage2")["research_llm_path"]
  as_of_d = to_date(as_of)

  # 1. RAG retrieve (strictly point-in-time)
  rag = get_rag()
  docs = await rag.retrieve(
    as_of=as_of_d,
    industry=industry,
    source_types=["research_report"],
    query=f"{industry} 产业链 上游 供应商",
    top_k=int(cfg.get("reports_per_industry", 6)),
  )
  if not docs:
    logger.info(f"path_b (research_llm): {industry} → no reports in RAG corpus")
    return []

  # 2. LLM extract in batches
  text = "\n\n---\n\n".join(
    f"[{d.title} | {d.publish_date}]\n{d.content[:1500]}" for d in docs
  )
  prompt = SUPPLY_CHAIN_EXTRACT_PROMPT.format(
    as_of_date=as_of_d, industry=industry, report_text=text,
  )

  result, _stats = await get_llm_provider().complete_json(
    system="你是顶级券商首席分析师,负责产业链结构化抽取,严守原文引用纪律。",
    user=prompt,
    tier="sonnet",
    temperature=0.0,
  )

  # 3. Parse + EntityResolve
  resolver = get_entity_resolver()
  await resolver.ensure_loaded()

  per_company_votes: dict[str, list[dict]] = {}
  for seg in result.get("upstream_segments", []) or []:
    segment_name = seg.get("segment_name", "未命名环节")
    seg_descr = seg.get("description", "")
    tech = list(seg.get("key_technologies") or [])
    mats = list(seg.get("key_materials") or [])
    for c in seg.get("key_companies", []) or []:
      raw_name = (c.get("name") or "").strip()
      quote = (c.get("evidence_quote") or "").strip()
      if not raw_name or not quote:
        continue                                    # hallucination guard
      company: Company | None = await resolver.resolve(raw_name)
      if company is None:
        logger.debug(f"path_b: unresolved name '{raw_name}' for {industry}")
        continue
      # M2 growth signals (None when research report doesn't disclose)
      raw_market_share = c.get("market_share_pct")
      orders_hint = (c.get("orders_growth_hint") or "").strip().lower() or None
      dom_hint = (c.get("domestic_replacement_level") or "").strip().lower() or None
      # M4 customer companies — resolved later in batch
      raw_customer_names = [
        (n or "").strip() for n in (c.get("key_customer_names") or [])
        if isinstance(n, str) and n.strip()
      ][:5]
      per_company_votes.setdefault(company.ts_code, []).append({
        "company": company,
        "segment": segment_name,
        "segment_descr": seg_descr,
        "tech": tech, "mats": mats,
        "strength_raw": float(c.get("relation_strength", 0.4)),
        "strength_hint_floor": _exposure_hint_to_strength_floor(
          c.get("business_exposure_hint")),
        "main_business_match": _exposure_hint_to_main_business(
          c.get("business_exposure_hint")),
        "quote": quote,
        "publish_date": max(d.publish_date for d in docs),
        "market_share_pct": (
          float(raw_market_share) if isinstance(raw_market_share, (int, float))
          and 0 <= float(raw_market_share) <= 1 else None
        ),
        "orders_growth_pct": _ORDERS_HINT_TO_NUM.get(orders_hint),
        "domestic_replacement": _DOMESTIC_HINT_TO_NUM.get(dom_hint),
        "customer_names_raw": raw_customer_names,
      })

  candidates: list[UpstreamCandidate] = []
  for ts_code, votes in per_company_votes.items():
    company = votes[0]["company"]
    n_reports = len(votes)
    segments = []
    seen_segs: set[str] = set()
    evidence: list[Evidence] = []
    max_strength = 0.0
    for v in votes:
      if v["segment"] not in seen_segs:
        segments.append(UpstreamSegment(
          segment_name=v["segment"], description=v["segment_descr"],
          key_technologies=v["tech"], key_materials=v["mats"],
        ))
        seen_segs.add(v["segment"])
      effective = max(v["strength_raw"], v["strength_hint_floor"])
      max_strength = max(max_strength, effective)
      evidence.append(Evidence(
        source_type="research_report",
        doc_id=f"research::{industry}::{ts_code}::{hash(v['quote']) & 0xFFFF:04x}",
        quote=v["quote"][:200],
        publish_date=v["publish_date"],
        extracted_by="llm-sonnet",
      ))

    # Cross-report voting bonus
    confidence = min(0.95, 0.55 + 0.10 * (n_reports - 1))

    # Aggregate M2 growth signals across reports — take max disclosed
    ms_values = [v.get("market_share_pct") for v in votes
                 if v.get("market_share_pct") is not None]
    og_values = [v.get("orders_growth_pct") for v in votes
                 if v.get("orders_growth_pct") is not None]
    dr_values = [v.get("domestic_replacement") for v in votes
                 if v.get("domestic_replacement") is not None]
    mb_values = [v.get("main_business_match") for v in votes
                 if v.get("main_business_match") is not None]
    market_share = max(ms_values) if ms_values else None
    orders_growth = max(og_values) if og_values else None
    domestic_rep = max(dr_values) if dr_values else None
    main_business = max(mb_values) if mb_values else None

    # M4 — collect customer name set across all votes, resolve in batch
    raw_customer_names: set[str] = set()
    for v in votes:
      raw_customer_names.update(v.get("customer_names_raw") or [])
    resolved_customer_codes: list[str] = []
    for raw in raw_customer_names:
      try:
        c_obj = await resolver.resolve(raw)
      except Exception:
        c_obj = None
      if c_obj is not None and c_obj.ts_code != ts_code:
        resolved_customer_codes.append(c_obj.ts_code)
    resolved_customer_codes = sorted(set(resolved_customer_codes))

    candidates.append(UpstreamCandidate(
      ts_code=ts_code, name=company.name,
      upstream_segments=segments,
      downstream_industry=industry,
      relation_strength=min(1.0, max_strength),
      confidence=confidence,
      evidence=evidence,
      discovered_from=["research_report"],
      market_share_pct=market_share,
      orders_growth_yoy=orders_growth,
      domestic_replacement=domestic_rep,
      main_business_match=main_business,
      customer_ts_codes=resolved_customer_codes,
    ))

  logger.info(f"path_b (research_llm): {industry} → {len(candidates)} candidates "
              f"({len(per_company_votes)} unique companies, {len(docs)} reports)")
  return candidates


async def extract_research_paths_parallel(
  industries: list[str], as_of: str | date,
) -> dict[str, list[UpstreamCandidate]]:
  results = await asyncio.gather(
    *[extract_research_llm_path(i, as_of) for i in industries],
    return_exceptions=True,
  )
  out: dict[str, list[UpstreamCandidate]] = {}
  for ind, r in zip(industries, results, strict=False):
    if isinstance(r, Exception):
      logger.warning(f"path_b error for {ind}: {r}")
      out[ind] = []
    else:
      out[ind] = r
  return out


# Counter import used for potential downstream voting tools
_ = Counter
