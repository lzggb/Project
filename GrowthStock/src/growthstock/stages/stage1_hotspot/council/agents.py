"""Per-agent nodes for the council subgraph.

Design:
  - Each agent calls LLM once with role-specific prompt and RAG context.
  - All agent outputs land on the same CouncilState (parallel-friendly).
  - Supervisor reads all five and produces final llm_score.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from operator import add

from growthstock.schemas import CouncilVerdict, HotStock
from growthstock.stages.stage1_hotspot.council.prompts import (
  BEAR_PROMPT,
  BULL_PROMPT,
  INDUSTRY_EXPERT_PROMPT,
  MACRO_PROMPT,
  QUANT_PROMPT,
  SUPERVISOR_STATIC,
  SUPERVISOR_VARIABLE,
)
from growthstock.tools.llm_provider import get_llm_provider
from growthstock.tools.rag import retrieve_context
from growthstock.utils.logger import logger


def _merge_dict(a: dict, b: dict) -> dict:
  return {**(a or {}), **(b or {})}


class CouncilState(TypedDict, total=False):
  candidate: HotStock
  as_of_date: str

  bull_view: dict[str, Any]
  bear_view: dict[str, Any]
  industry_view: dict[str, Any]
  macro_view: dict[str, Any]
  quant_view: dict[str, Any]

  verdict: CouncilVerdict
  council_results: Annotated[dict[str, Any], _merge_dict]

  costs: Annotated[list[dict], add]


def _ctx_args(candidate: HotStock) -> dict:
  return {
    "ts_code": candidate.ts_code,
    "name": candidate.name,
    "industry_l1": candidate.industry_l1,
    "industry_l2": candidate.industry_l2,
    "quant_score": candidate.quant_score,
    "factor_breakdown": candidate.factor_breakdown.model_dump(),
  }


async def _rag_for(role: str, candidate: HotStock, as_of: str) -> str:
  source_types_by_role = {
    "bull": ["research_report", "earnings_call", "announcement"],
    "bear": ["inquiry_letter", "litigation", "announcement"],
    "industry": ["research_report", "news"],
    "macro": ["policy", "news"],
  }
  return await retrieve_context(
    as_of=as_of,
    ts_code=candidate.ts_code,
    industry=candidate.industry_l2,
    source_types=source_types_by_role.get(role),
    top_k=6,
  )


async def bull_analyst_node(state: CouncilState) -> dict:
  c = state["candidate"]
  ctx = await _rag_for("bull", c, state["as_of_date"])
  prompt = BULL_PROMPT.format(as_of_date=state["as_of_date"], context=ctx, **_ctx_args(c))
  result, stats = await get_llm_provider().complete_json(
    system="你是顶级券商首席分析师。", user=prompt, tier="haiku",
  )
  return {"bull_view": result, "costs": [{"agent": "bull", "cost": stats.cost_usd}]}


async def bear_analyst_node(state: CouncilState) -> dict:
  c = state["candidate"]
  ctx = await _rag_for("bear", c, state["as_of_date"])
  prompt = BEAR_PROMPT.format(as_of_date=state["as_of_date"], context=ctx, **_ctx_args(c))
  result, stats = await get_llm_provider().complete_json(
    system="你是风控官,以最严苛的眼光审视风险。", user=prompt, tier="haiku",
  )
  return {"bear_view": result, "costs": [{"agent": "bear", "cost": stats.cost_usd}]}


async def industry_expert_node(state: CouncilState) -> dict:
  c = state["candidate"]
  ctx = await _rag_for("industry", c, state["as_of_date"])
  prompt = INDUSTRY_EXPERT_PROMPT.format(
    as_of_date=state["as_of_date"], context=ctx, **_ctx_args(c)
  )
  result, stats = await get_llm_provider().complete_json(
    system="你是产业研究专家,熟悉产业链与竞争格局。", user=prompt, tier="haiku",
  )
  return {"industry_view": result, "costs": [{"agent": "industry", "cost": stats.cost_usd}]}


async def macro_strategist_node(state: CouncilState) -> dict:
  c = state["candidate"]
  ctx = await _rag_for("macro", c, state["as_of_date"])
  prompt = MACRO_PROMPT.format(
    as_of_date=state["as_of_date"], context=ctx, **_ctx_args(c)
  )
  result, stats = await get_llm_provider().complete_json(
    system="你是宏观策略师,从政策、周期、资金流判断契合度。",
    user=prompt, tier="haiku",
  )
  return {"macro_view": result, "costs": [{"agent": "macro", "cost": stats.cost_usd}]}


async def quant_researcher_node(state: CouncilState) -> dict:
  c = state["candidate"]
  prompt = QUANT_PROMPT.format(**_ctx_args(c))
  result, stats = await get_llm_provider().complete_json(
    system="你是量化研究员,擅长识别因子异常与数据矛盾。",
    user=prompt, tier="haiku",
  )
  return {"quant_view": result, "costs": [{"agent": "quant", "cost": stats.cost_usd}]}


async def supervisor_node(state: CouncilState) -> dict:
  c = state["candidate"]
  payload = {
    "as_of_date": state["as_of_date"],
    "name": c.name,
    "ts_code": c.ts_code,
    "bull_score": state["bull_view"].get("bull_score", 0),
    "bull_theses": [t.get("claim", "") for t in state["bull_view"].get("core_theses", [])],
    "bear_score": state["bear_view"].get("bear_score", 0),
    "bear_risks": [r.get("risk", "") for r in state["bear_view"].get("risks", [])],
    "industry_score": state["industry_view"].get("industry_score", 0),
    "industry_view": state["industry_view"].get("competitive_position", "unknown"),
    "macro_score": state["macro_view"].get("macro_score", 0),
    "macro_view": state["macro_view"].get("policy_tailwind", "unknown"),
    "quant_score": state["quant_view"].get("quant_score", 0),
    "quant_flags": state["quant_view"].get("red_flags", [])
                   + state["quant_view"].get("green_flags", []),
  }
  static_prefix = SUPERVISOR_STATIC.format(as_of_date=state["as_of_date"])
  variable_part = SUPERVISOR_VARIABLE.format(**payload)
  result, stats = await get_llm_provider().complete_json(
    system="你是资深基金经理,负责综合多方观点。",
    user=variable_part,
    cache_user_prefix=static_prefix,
    tier="sonnet",
  )

  # LLM sometimes emits explicit `null` for scores (dict.get() then returns
  # None, NOT the default). Guard every numeric field so a single null score
  # doesn't crash the whole Stage 1.
  def _f(view: dict, key: str, default: float = 0.0) -> float:
    v = view.get(key) if isinstance(view, dict) else None
    try:
      return float(v) if v is not None else default
    except (TypeError, ValueError):
      return default

  verdict = CouncilVerdict(
    ts_code=c.ts_code,
    bull_score=_f(state.get("bull_view", {}), "bull_score"),
    bear_score=_f(state.get("bear_view", {}), "bear_score"),
    industry_score=_f(state.get("industry_view", {}), "industry_score"),
    macro_score=_f(state.get("macro_view", {}), "macro_score"),
    quant_score=_f(state.get("quant_view", {}), "quant_score"),
    llm_score=_f(result, "llm_score"),
    thesis=(result.get("thesis") or ""),
    key_disagreement=(result.get("key_disagreement") or ""),
    decisive_view=(result.get("decisive_view") or ""),
    disagreement_score=_f(result, "disagreement_score"),
    needs_further_research=bool(result.get("needs_further_research") or False),
  )
  logger.debug(f"council verdict {c.ts_code}: llm_score={verdict.llm_score:.1f}")
  return {
    "verdict": verdict,
    "council_results": {c.ts_code: verdict},        # merges into parent _Stage1State
    "costs": [{"agent": "supervisor", "cost": stats.cost_usd}],
  }
