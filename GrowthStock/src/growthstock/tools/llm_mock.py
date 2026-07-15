"""Deterministic mock LLM responses for offline / no-key environments.

Inspects the prompt to decide which structured response to emit. Recognizes:
  - Stage 1 Council prompts (bull/bear/industry/macro/quant/supervisor)
  - Stage 0 signal interpreter
  - Stage 2 supply chain extractor

Goal: keep the pipeline green end-to-end without any network calls.
"""

from __future__ import annotations

import hashlib
import json
import re


def _stable_score(text: str, base: int = 50, span: int = 30) -> int:
  """Map text → integer in [base-span/2, base+span/2]; stable across runs."""
  digest = int(hashlib.sha1(text.encode()).hexdigest()[:8], 16)
  return int(base - span // 2 + (digest % span))


def _company_name(prompt: str) -> str:
  m = re.search(r"【公司】\s*([^\s(（]+)", prompt)
  return m.group(1).strip() if m else "公司"


def _industry(prompt: str) -> str:
  m = re.search(r"行业】\s*([^\n]+?)(\s|【|/|$)", prompt)
  return (m.group(1).strip() if m else "未分类").split(" / ")[0]


def _ts_code(prompt: str) -> str:
  m = re.search(r"([036]\d{5}\.(SH|SZ|BJ))", prompt)
  return m.group(1) if m else "000000.SZ"


def _supply_chain_mock(prompt: str) -> str:
  industry = _industry(prompt)
  ts_code = _ts_code(prompt)
  payload = {
    "upstream_segments": [
      {
        "segment_name": f"{industry} 上游环节",
        "description": f"基于研报内容,该公司在 {industry} 上游布局明显。",
        "key_technologies": ["核心技术 A"],
        "key_materials": ["核心材料 X"],
        "key_companies": [
          {
            "name": _company_name(prompt) or "示例公司",
            "evidence_quote": f"研报指出公司在 {industry} 产业链上游具备核心竞争力。",
            "relation_strength": 0.65,
            "business_exposure_hint": "重要",
          }
        ],
      }
    ]
  }
  _ = ts_code        # keep linter happy
  return json.dumps(payload, ensure_ascii=False)


def _bull_mock(prompt: str) -> str:
  s = _stable_score(prompt, base=62, span=20)
  return json.dumps({
    "bull_score": s,
    "core_theses": [{
      "claim": "行业景气向上,公司份额扩张。",
      "evidence": "(mock) 卖方研报上调评级",
      "verified_history": "过去 3 年类似阶段平均涨幅 +40%",
    }],
    "catalysts_imminent": ["业绩超预期", "新产品发布"],
    "confidence": 0.65,
  }, ensure_ascii=False)


def _bear_mock(prompt: str) -> str:
  s = _stable_score(prompt, base=38, span=20)
  return json.dumps({
    "bear_score": s,
    "risks": [{
      "risk": "应收账款周转放缓",
      "severity": "med",
      "evidence": "(mock) 财报附注披露",
    }],
    "red_flags_count": 1,
    "confidence": 0.60,
  }, ensure_ascii=False)


def _industry_view_mock(prompt: str) -> str:
  s = _stable_score(prompt, base=60, span=20)
  return json.dumps({
    "industry_score": s,
    "competitive_position": "challenger",
    "tech_moat": "med",
    "beneficiary_elasticity": 1.2,
    "key_upstream_segments": ["核心元件"],
    "key_downstream_industries": ["下游应用"],
    "confidence": 0.62,
  }, ensure_ascii=False)


def _macro_mock(prompt: str) -> str:
  s = _stable_score(prompt, base=55, span=20)
  return json.dumps({
    "macro_score": s,
    "policy_tailwind": "mild",
    "cycle_position": "mid",
    "capital_flow_signal": "inflow",
    "timing_score": 0.6,
    "confidence": 0.55,
  }, ensure_ascii=False)


def _quant_mock(prompt: str) -> str:
  s = _stable_score(prompt, base=58, span=20)
  return json.dumps({
    "quant_score": s,
    "green_flags": ["多因子同向"],
    "red_flags": [],
    "factor_consistency": 0.7,
    "confidence": 0.65,
  }, ensure_ascii=False)


def _supervisor_mock(prompt: str) -> str:
  s = _stable_score(prompt, base=60, span=15)
  return json.dumps({
    "llm_score": s,
    "thesis": f"{_company_name(prompt)} 综合评估为中性偏多 (mock — LLM 未启用,仅用于流水线连通验证)。",
    "key_disagreement": "卖方与风控对估值的分歧",
    "decisive_view": "产业景气向上 + 业绩兑现确定性",
    "disagreement_score": 0.35,
    "needs_further_research": False,
  }, ensure_ascii=False)


def _signal_interp_mock(prompt: str) -> str:
  industry = _industry(prompt) or "未分类行业"
  return json.dumps({
    "summary": f"(mock) 信号关联行业 {industry}",
    "first_order": [{
      "industry": industry,
      "thesis": "(mock) 政策/产业信号利好该行业",
      "lag_months": 6.0,
      "strength": 0.65,
      "key_companies": [],
    }],
    "second_order": [],
    "historical_analog": None,
    "key_assumptions": ["mock 假设"],
    "confidence": 0.55,
  }, ensure_ascii=False)


def generate_mock(system: str, user: str) -> str:
  """Route to the right structured mock by prompt fingerprint."""
  whole = f"{system}\n{user}"
  if "upstream_segments" in user or "产业链" in user and "key_companies" in user:
    return _supply_chain_mock(user)
  if "first_order" in user and ("信号" in user or "received_signal" in user):
    return _signal_interp_mock(user)
  if "bull_score" in user and "core_theses" in user:
    return _bull_mock(user)
  if "bear_score" in user and "risks" in user:
    return _bear_mock(user)
  if "industry_score" in user and "competitive_position" in user:
    return _industry_view_mock(user)
  if "macro_score" in user and "policy_tailwind" in user:
    return _macro_mock(user)
  if "quant_score" in user and "factor_consistency" in user:
    return _quant_mock(user)
  if "llm_score" in user and "disagreement_score" in user:
    return _supervisor_mock(user)
  # default empty JSON
  _ = whole
  return "{}"
