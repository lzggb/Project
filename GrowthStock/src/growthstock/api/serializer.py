"""Serialize internal Pydantic / dataclass state into clean JSON for the API."""

from __future__ import annotations

from typing import Any


def _pick_to_dict(p) -> dict:
  return {
    "ts_code": p.ts_code,
    "name": p.name,
    "downstream_industry": p.downstream_industry,
    "stage3_total_score": float(p.stage3_total_score),
    "stage3_confidence": float(p.stage3_confidence),
    "health_score": float(p.health_score),
    "composite_score": float(p.composite_score),
    "final_confidence": float(p.final_confidence),
    "target_weight": float(p.target_weight),
    # S4.P0.1 — multi-source signals
    "growth_score": float(getattr(p, "growth_score", 0.0) or 0.0),
    "multi_theme_bonus": float(getattr(p, "multi_theme_bonus", 0.0) or 0.0),
    "qualitative_moat_score": float(getattr(p, "qualitative_moat_score", 0.0) or 0.0),
    "elasticity_score": float(getattr(p, "elasticity_score", 0.0) or 0.0),
    "thesis": p.investment_thesis or "",
    "catalysts": list(p.key_catalysts or []),
    "risks": list(p.key_risks or []),
    "risk_flags": {
      "z_score": float(p.risk_flags.z_score),
      "f_score": int(p.risk_flags.f_score),
      "ocf_to_ni": float(p.risk_flags.ocf_to_ni),
      "pe_percentile_5y": float(p.risk_flags.pe_percentile_5y),
      "pb_percentile_5y": float(p.risk_flags.pb_percentile_5y),
      "goodwill_to_equity": float(p.risk_flags.goodwill_to_equity),
      "pledge_ratio": float(p.risk_flags.pledge_ratio),
      "audit_opinion": p.risk_flags.audit_opinion,
      "adv_20d": float(p.risk_flags.adv_20d),
      "beta_252d": float(p.risk_flags.beta_252d),
      "max_drawdown_252d": float(p.risk_flags.max_drawdown_252d),
      "warnings": list(p.risk_flags.warnings),
    },
    "dimensions": {
      name: {"score": float(d.score), "completeness": float(d.data_completeness),
             "breakdown": {k: float(v) for k, v in d.breakdown.items()}}
      for name, d in p.dimensions.items()
    },
    "rationale": p.investment_thesis or "",
    "rationale_drivers": list(p.key_catalysts or [])[:6],
  }


def _portfolio_to_dict(port) -> dict:
  return {
    "method": port.optimization_method,
    "expected_return": float(port.expected_return),
    "expected_volatility": float(port.expected_volatility),
    "sharpe": float(port.sharpe),
    "hhi": float(port.concentration_hhi),
    "industry_distribution": {k: float(v) for k, v in port.industry_distribution.items()},
    "picks": [_pick_to_dict(p) for p in port.picks],
  }


def _scored_upstream_to_dict(s) -> dict:
  return {
    "ts_code": s.ts_code, "name": s.name,
    "downstream_industry": s.downstream_industry,
    "segments": list(s.segments or []),
    "total_score": float(s.total_score),
    "confidence": float(s.confidence),
    "weight_profile": s.weight_profile,
    "exposure": float(s.exposure.score),
    "elasticity": float(s.elasticity.score),
    "moat": float(s.moat.score),
    "growth": float(s.growth.score),
    "elasticity_beta": float(s.elasticity.breakdown.get("beta", 0.0)),
    "elasticity_r2": float(s.elasticity.breakdown.get("r2", 0.0)),
    "discovered_from": list(getattr(s, "discovered_from", []) or []),
    "growth_score": float(getattr(s, "growth_score", 0.0) or 0.0),
    "multi_theme_bonus": float(getattr(s, "multi_theme_bonus", 0.0) or 0.0),
    "qualitative_moat_score": float(getattr(s, "qualitative_moat_score", 0.0) or 0.0),
    "qualitative_moat": s.qualitative_moat or "",
    "rank_in_industry": int(s.rank_in_industry),
    "rank_global": int(s.rank_global),
    "rationale": getattr(s, "rationale", "") or "",
    "rationale_drivers": list(getattr(s, "rationale_drivers", []) or []),
  }


def _upstream_candidate_to_dict(c) -> dict:
  return {
    "ts_code": c.ts_code, "name": c.name,
    "downstream_industry": c.downstream_industry,
    "segments": [s.segment_name for s in c.upstream_segments],
    "relation_strength": float(c.relation_strength),
    "confidence": float(c.confidence),
    "discovered_from": list(c.discovered_from),
    "is_financial_verified": bool(c.is_financial_verified),
    "is_double_confirmed": bool(c.is_double_confirmed),
    # M1 growth-quality dimensions
    "growth_score": float(getattr(c, "growth_score", 0.0) or 0.0),
    "market_share_pct": getattr(c, "market_share_pct", None),
    "orders_growth_yoy": getattr(c, "orders_growth_yoy", None),
    "capex_growth_yoy": getattr(c, "capex_growth_yoy", None),
    "rd_intensity": getattr(c, "rd_intensity", None),
    "domestic_replacement": getattr(c, "domestic_replacement", None),
    # M4 multi-hop customer + cross-theme
    "customer_ts_codes": list(getattr(c, "customer_ts_codes", []) or []),
    "served_industries": list(getattr(c, "served_industries", []) or []),
    "multi_theme_bonus": float(getattr(c, "multi_theme_bonus", 0.0) or 0.0),
    "rationale": getattr(c, "rationale", "") or "",
    "rationale_drivers": list(getattr(c, "rationale_evidence_keys", []) or []),
    "evidence": [
      {"source_type": e.source_type, "doc_id": e.doc_id,
       "quote": e.quote, "publish_date": str(e.publish_date)}
      for e in (c.evidence or [])[:5]
    ],
  }


def _emerging_to_dict(ei) -> dict:
  return {
    "industry": ei.industry,
    "resonance_score": float(ei.resonance_score),
    "confidence": float(ei.confidence),
    "thesis": ei.thesis or "",
    "signal_source_counts": ei.signal_source_counts,
    "near_term_count": len(ei.near_term_signals),
    "mid_term_count": len(ei.mid_term_signals),
    "long_term_count": len(ei.long_term_signals),
    "rationale": getattr(ei, "rationale", "") or "",
    "rationale_drivers": list(getattr(ei, "rationale_drivers", []) or []),
  }


def _hot_stock_to_dict(hs) -> dict:
  return {
    "ts_code": hs.ts_code, "name": hs.name,
    "industry_l1": hs.industry_l1, "industry_l2": hs.industry_l2,
    "hot_score": float(hs.hot_score),
    "quant_score": float(hs.quant_score),
    "factor_breakdown": hs.factor_breakdown.model_dump(),
    "rationale": getattr(hs, "rationale", "") or "",
    "rationale_drivers": list(getattr(hs, "rationale_drivers", []) or []),
  }


def serialize_pipeline_result(state: dict[str, Any]) -> dict:
  """Project the final LangGraph state into a clean JSON-ready dict."""
  industry_upstream = state.get("industry_upstream") or {}
  upstream_per_industry = {
    industry: [_upstream_candidate_to_dict(c) for c in cands]
    for industry, cands in industry_upstream.items()
  }
  return {
    "messages": list(state.get("messages") or []),
    "hot_industries": list(state.get("hot_industries") or []),
    "emerging_industries": [_emerging_to_dict(e)
                            for e in state.get("emerging_industries") or []],
    "hot_stocks": [_hot_stock_to_dict(s)
                   for s in state.get("hot_stocks") or []],
    "industries_with_meta": [
      {"industry": m.industry, "type": m.type.value,
       "composite_score": float(m.composite_score),
       "max_weight": float(m.max_weight), "priority": m.priority,
       "thesis": m.thesis}
      for m in (state.get("industries_with_meta") or [])
    ],
    "upstream_per_industry": upstream_per_industry,
    "scored_upstreams": [_scored_upstream_to_dict(s)
                         for s in state.get("scored_upstreams") or []],
    "final_picks": [_pick_to_dict(p) for p in state.get("final_picks") or []],
    "portfolios": {
      method: _portfolio_to_dict(port)
      for method, port in (state.get("portfolios") or {}).items()
    },
  }
