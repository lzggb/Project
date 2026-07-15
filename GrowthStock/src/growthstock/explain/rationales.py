"""Rule-based rationale generators per stage.

Returns (rationale_str, drivers_list). Drivers are short bullet strings
shown in the UI as a "why" chip cluster. Strings are Chinese-friendly.
"""

from __future__ import annotations

from growthstock.schemas import (
  EmergingIndustry,
  FinalPick,
  HotStock,
  ScoredUpstream,
  UpstreamCandidate,
)


def _fmt_factor(name: str, score: float) -> str:
  return f"{name}={score:.2f}"


# ── Stage 0 ────────────────────────────────────────────────────
def emerging_industry_rationale(ei: EmergingIndustry) -> tuple[str, list[str]]:
  src = ei.signal_source_counts or {}
  src_part = ", ".join(f"{k}×{v}" for k, v in src.items())
  horizon = (
    f"近期 {len(ei.near_term_signals)} / "
    f"中期 {len(ei.mid_term_signals)} / "
    f"长期 {len(ei.long_term_signals)} 个信号"
  )
  rationale = (
    f"【{ei.industry}】多源共振分 {ei.resonance_score:.1f},"
    f"由 {len(src)} 类信号共同支撑 ({src_part})。"
    f"{horizon}。置信度 {ei.confidence:.0%}。"
  )
  drivers: list[str] = []
  drivers.append(f"共振分 {ei.resonance_score:.1f}(≥2 源验证)")
  if src:
    drivers.append(f"信号源: {src_part}")
  if ei.near_term_signals:
    drivers.append(f"近期催化 {len(ei.near_term_signals)} 条")
  if ei.historical_analogs:
    drivers.append(f"历史类比: {ei.historical_analogs[0][:30]}")
  return rationale, drivers


# ── Stage 1 ────────────────────────────────────────────────────
def hot_stock_rationale(hs: HotStock) -> tuple[str, list[str]]:
  fb = hs.factor_breakdown
  scores = {
    "动量": fb.momentum, "资金": fb.capital, "业绩": fb.earnings,
    "舆情": fb.sentiment, "机构": fb.institution,
    "量价": fb.volprice, "技术": fb.technical,
  }
  top = sorted(scores.items(), key=lambda x: -x[1])[:3]
  top_str = " / ".join(f"{k}{v:+.1f}" for k, v in top)
  rationale = (
    f"【{hs.name}】综合热度 {hs.hot_score:.0f}/100。"
    f"主驱动: {top_str}。"
  )
  if fb.thesis:
    rationale += f" LLM: {fb.thesis[:80]}"
  drivers = [f"{n} {v:+.2f}" for n, v in top if abs(v) > 0.05]
  if hs.industry_l2:
    drivers.append(f"行业: {hs.industry_l2}")
  if fb.disagreement is not None and fb.disagreement > 0.4:
    drivers.append(f"⚠ 分歧度 {fb.disagreement:.0%}")
  return rationale, drivers


# ── Stage 2 ────────────────────────────────────────────────────
def upstream_candidate_rationale(c: UpstreamCandidate) -> tuple[str, list[str]]:
  segs = [s.segment_name for s in c.upstream_segments]
  seg_str = "、".join(segs[:2]) if segs else "未分类环节"
  sources = c.discovered_from
  src_str = " + ".join(sources) if sources else "—"

  parts = [
    f"【{c.name}】是【{c.downstream_industry}】上游 ({seg_str}) 供应商,",
    f"关联强度 {c.relation_strength:.0%},置信度 {c.confidence:.0%}。",
    f"证据来源: {src_str}。",
  ]
  if c.is_double_confirmed:
    parts.append("多源交叉验证 ✓")
  if c.is_financial_verified:
    parts.append("财报印证 ✓")
  rationale = "".join(parts)

  drivers: list[str] = []
  drivers.append(f"环节: {seg_str}")
  drivers.append(f"强度 {c.relation_strength:.0%}")
  drivers.append(f"来源: {src_str}")
  if c.is_double_confirmed:
    drivers.append("双源确认 D")
  if c.is_financial_verified:
    drivers.append("财报核验 F")
  # Add up to one evidence quote for color
  if c.evidence:
    first = c.evidence[0]
    quote = (first.quote or "")[:80].strip()
    if quote:
      drivers.append(f"原文: \u201c{quote}…\u201d")
  return rationale, drivers


# ── Stage 3 ────────────────────────────────────────────────────
def scored_upstream_rationale(s: ScoredUpstream) -> tuple[str, list[str]]:
  factors = {
    "暴露度": s.exposure.score, "弹性": s.elasticity.score,
    "壁垒": s.moat.score, "成长": s.growth.score,
  }
  top = sorted(factors.items(), key=lambda x: -x[1])[:2]
  drivers_factor = [f"{n} {v:.2f}" for n, v in top]
  profile_zh = {
    "tech": "科技型", "cyclic": "周期型",
    "consumer": "消费型", "pharma": "医药型", "default": "通用型",
  }.get(s.weight_profile, s.weight_profile)

  rationale = (
    f"【{s.name}】({s.downstream_industry}) 综合分 {s.total_score:.1f}/100,"
    f"按 {profile_zh}权重(壁垒/弹性/暴露/成长)合成。"
    f"两大驱动: {', '.join(drivers_factor)}。"
  )
  if s.qualitative_moat:
    rationale += f" 非数据壁垒: {s.qualitative_moat[:60]}"

  drivers: list[str] = []
  drivers.append(f"Profile: {profile_zh}")
  drivers.extend(drivers_factor)
  if s.segments:
    drivers.append(f"环节: {','.join(s.segments[:2])}")
  if s.rank_in_industry:
    drivers.append(f"行业内 #{s.rank_in_industry}")
  return rationale, drivers


# ── Stage 4 ────────────────────────────────────────────────────
def final_pick_rationale(p: FinalPick) -> tuple[str, list[str]]:
  flags = p.risk_flags
  dims = p.dimensions or {}
  fin = dims.get("financial").score if "financial" in dims else 0.0
  val = dims.get("valuation").score if "valuation" in dims else 0.0
  tail = dims.get("tail_risk").score if "tail_risk" in dims else 0.0

  rationale_parts = [
    f"【{p.name}】({p.downstream_industry}) 综合分 {p.composite_score:.1f}",
    f"= Stage3 潜力 {p.stage3_total_score:.1f} × 0.6 + 健康度 {p.health_score:.1f} × 0.4。",
    f"财务 {fin:.2f}/估值 {val:.2f}/黑天鹅 {tail:.2f},",
    f"Altman-Z {flags.z_score:.2f}, Piotroski-F {flags.f_score}/9,",
    f"PE 历史 {flags.pe_percentile_5y:.0%} 分位,",
    f"商誉/净资产 {flags.goodwill_to_equity:.0%}, 质押率 {flags.pledge_ratio:.0%}。",
  ]
  rationale = "".join(rationale_parts)
  if p.investment_thesis:
    rationale += f" LLM: {p.investment_thesis[:80]}"

  drivers: list[str] = [
    f"综合分 {p.composite_score:.1f}",
    f"健康度 {p.health_score:.1f}",
    f"Altman-Z {flags.z_score:.2f}" + (" ✓" if flags.z_score > 2.99 else " ⚠"),
    f"F-Score {flags.f_score}/9" + (" ✓" if flags.f_score >= 7 else " ⚠"),
    f"PE 分位 {flags.pe_percentile_5y:.0%}" + (" ✓" if flags.pe_percentile_5y < 0.7 else " ⚠"),
  ]
  if flags.warnings:
    drivers.append(f"⚠ {len(flags.warnings)} 项警告")
  if p.target_weight > 0:
    drivers.append(f"权重 {p.target_weight*100:.1f}%")
  return rationale, drivers
