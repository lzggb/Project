"""Stage 4 LangGraph subgraph.

Topology:
  start
   ↓
  data_prep (fetch RiskBundles)
   ↓
  evaluate_picks (per company: 5 dims → red_line → flags → health → composite)
   ↓
  thesis_writer (LLM for Top-N)
   ↓
  portfolio_builder (3 methods)
   ↓
  END
"""

from __future__ import annotations

from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from growthstock.config import get_stage_config
from growthstock.schemas import (
  DimensionScore,
  FinalPick,
  Portfolio,
  RiskFlags,
  ScoredUpstream,
)
from growthstock.stages.stage4_risk.composite_ranker import composite_rank
from growthstock.stages.stage4_risk.data_prep import RiskBundle, batch_fetch
from growthstock.stages.stage4_risk.dimensions import DIMENSION_REGISTRY
from growthstock.stages.stage4_risk.dimensions.rotation_opportunity import (
  PeerStats,
  compute_rotation_opportunity,
)
from growthstock.stages.stage4_risk.dimensions.trend_continuation import (
  ContinuationContext,
  compute_trend_continuation,
)
from growthstock.stages.stage4_risk.health_aggregator import synthesize_health
from growthstock.stages.stage4_risk.portfolio_optimizer import build_portfolio
from growthstock.stages.stage4_risk.red_line_engine import compile_rules, evaluate_rules
from growthstock.stages.stage4_risk.thesis_writer import write_theses_batch
from growthstock.utils.logger import logger


class _Stage4State(TypedDict, total=False):
  as_of_date: str
  scored_upstreams: list[ScoredUpstream]

  # S4.P0.3 — upstream macro/theme signals for industry tilt
  emerging_industries: list                                # EmergingIndustry
  industries_with_meta: list                               # IndustryMeta
  fused_industries: list                                   # IndustryMeta (Stage 2 input)
  regime_score: float                                      # S4.P0.4.2 — passed in from Stage 3

  risk_bundles: dict[str, RiskBundle]
  final_picks: list[FinalPick]
  portfolios: dict[str, Portfolio]

  messages: Annotated[list[str], add]


async def data_prep_node(state: _Stage4State) -> dict:
  ups = state.get("scored_upstreams") or []
  if not ups:
    return {"risk_bundles": {}, "messages": ["stage4: no scored upstreams"]}
  ts_codes = list({u.ts_code for u in ups})
  bundles = await batch_fetch(ts_codes, state["as_of_date"])
  return {"risk_bundles": bundles,
          "messages": [f"stage4 data_prep: {len(bundles)} bundles"]}


def _safe_float(value: Any, default: float = 0.0) -> float:
  """dict.get(k, default) returns default only when key missing — if value is
  explicitly None, that None passes through and float() crashes. Use this."""
  if value is None:
    return default
  try:
    f = float(value)
    if f != f:                                       # NaN
      return default
    return f
  except (TypeError, ValueError):
    return default


def _safe_int(value: Any, default: int = 0) -> int:
  if value is None:
    return default
  try:
    return int(value)
  except (TypeError, ValueError):
    return default


def _build_flags_from_metrics(raw: dict) -> RiskFlags:
  g = raw.get                       # shorthand
  return RiskFlags(
    z_score=_safe_float(g("z_score"), 0.0),
    f_score=_safe_int(g("f_score"), 0),
    ocf_to_ni=_safe_float(g("ocf_to_ni"), 0.0),
    debt_to_assets=_safe_float(g("debt_to_assets"), 0.0),
    roe_minus_roic=_safe_float(g("roe_minus_roic"), 0.0),
    pe_percentile_5y=_safe_float(g("pe_percentile_5y"), 0.5),
    pb_percentile_5y=_safe_float(g("pb_percentile_5y"), 0.5),
    peg=_safe_float(g("peg"), 1.0),
    dcf_intrinsic_to_price=_safe_float(g("dcf_intrinsic_to_price"), 1.0),
    adv_20d=_safe_float(g("adv_20d"), 0.0),
    amihud=_safe_float(g("amihud"), 0.0),
    turnover_20d=_safe_float(g("turnover_20d"), 0.0),
    goodwill_to_equity=_safe_float(g("goodwill_to_equity"), 0.0),
    pledge_ratio=_safe_float(g("pledge_ratio"), 0.0),
    audit_opinion=str(g("audit_opinion") or "标准"),
    related_party_tx_ratio=_safe_float(g("related_party_tx_ratio"), 0.0),
    beta_252d=_safe_float(g("beta_252d"), 1.0),
    vol_252d=_safe_float(g("vol_252d"), 0.0),
    max_drawdown_252d=_safe_float(g("max_drawdown_252d"), 0.0),
    var_95_1d=_safe_float(g("var_95_1d"), 0.0),
  )


async def evaluate_picks_node(state: _Stage4State) -> dict:
  ups = state.get("scored_upstreams") or []
  bundles = state.get("risk_bundles") or {}
  if not ups or not bundles:
    return {"final_picks": [], "messages": ["stage4: nothing to evaluate"]}

  rules = compile_rules()
  picks: list[FinalPick] = []

  # S4.P0.5.2 — Regime-aware red lines (方案 4). Working-capital
  # deterioration in a BULL regime is idiosyncratic (company-specific
  # failure); in NEUTRAL/BEAR it can be macro-driven (whole market has
  # revenue_yoy < 0). We inject regime_score into raw_metrics so red
  # line rules can gate hard_block on `regime_score >= 0.70`.
  regime_score = float(state.get("regime_score", 0.5) or 0.5)

  # Dedup by ts_code — same company may appear under multiple industries
  seen: set[str] = set()
  for u in ups:
    if u.ts_code in seen:
      continue
    seen.add(u.ts_code)
    bundle = bundles.get(u.ts_code)
    if bundle is None:
      continue

    dims: dict[str, DimensionScore] = {}
    raw_metrics: dict = {"regime_score": regime_score}
    for name, fn in DIMENSION_REGISTRY.items():
      ds, raw = fn(bundle)
      dims[name] = ds
      raw_metrics.update(raw)

    hard, warn = evaluate_rules(raw_metrics, rules)
    if hard:
      logger.debug(f"stage4: {u.ts_code} hard-blocked: {hard}")
      continue

    flags = _build_flags_from_metrics(raw_metrics)
    flags.hard_blocks = hard
    flags.warnings = warn
    health = synthesize_health(dims, n_warnings=len(warn))

    # S4.P0.1 — pull through multi-source signals so BL can fuse them
    picks.append(FinalPick(
      ts_code=u.ts_code, name=u.name,
      downstream_industry=u.downstream_industry,
      stage3_total_score=u.total_score,
      stage3_confidence=u.confidence,
      dimensions=dims,
      risk_flags=flags,
      health_score=health,
      composite_score=0.0,        # filled by composite_rank
      final_confidence=0.0,
      growth_score=float(getattr(u, "growth_score", 0.0) or 0.0),
      multi_theme_bonus=float(getattr(u, "multi_theme_bonus", 0.0) or 0.0),
      qualitative_moat_score=float(getattr(u, "qualitative_moat_score", 0.0) or 0.0),
      elasticity_score=float(u.elasticity.score if u.elasticity else 0.0),
    ))

  # S4.P0.4 — sector rotation opportunity (laggard catch-up signal)
  rotation_summary = _apply_rotation_opportunity(picks, bundles, ups, state)

  regime_score = float(state.get("regime_score", 0.5) or 0.5)
  composite_rank(picks, regime_score=regime_score)
  msgs = [f"stage4 evaluate: {len(picks)} picks survived red-lines"]
  if rotation_summary:
    msgs.append(rotation_summary)
  return {
    "final_picks": picks,
    "messages": msgs,
  }


def _apply_rotation_opportunity(
  picks: list[FinalPick],
  bundles: dict,
  ups: list[ScoredUpstream],
  state: _Stage4State,
) -> str:
  """Compute per-industry peer stats + each pick's rotation_score in-place.

  Why in-place: rotation_score is consumed by composite_ranker right after,
  and FinalPick already exists as the canonical carrier between stages.
  Returning a parallel dict would just be a renamed FinalPick attribute.
  """
  from collections import defaultdict
  from statistics import median as _median

  import numpy as np

  cfg = get_stage_config("stage4").get("rotation_opportunity", {}) or {}
  if not cfg.get("enabled", True):
    return ""
  weights = cfg.get("weights_sub", {
    "momentum_gap": 0.30, "relative_pe_discount": 0.25,
    "fundamentals_parity": 0.25, "sector_heat": 0.20,
  })
  min_peers = int(cfg.get("min_peers", 3))
  lookback = int(cfg.get("momentum_lookback_days", 60))

  # 1) Build per-pick fast lookups
  stage3_by_ts: dict[str, float] = {u.ts_code: float(u.total_score) for u in ups}
  ret_by_ts: dict[str, float | None] = {}
  ret20_by_ts: dict[str, float | None] = {}
  pe_by_ts: dict[str, float | None] = {}
  short_window = 20
  for p in picks:
    b = bundles.get(p.ts_code)
    if b is None:
      ret_by_ts[p.ts_code] = None
      ret20_by_ts[p.ts_code] = None
      pe_by_ts[p.ts_code] = None
      continue
    rets = np.asarray(getattr(b, "price_returns_252d", []), dtype=float)
    if rets.size >= lookback:
      ret_by_ts[p.ts_code] = float(np.prod(1.0 + rets[-lookback:]) - 1.0)
    else:
      ret_by_ts[p.ts_code] = None
    if rets.size >= short_window:
      ret20_by_ts[p.ts_code] = float(np.prod(1.0 + rets[-short_window:]) - 1.0)
    else:
      ret20_by_ts[p.ts_code] = None
    pe_now = float(getattr(b, "pe_ttm", 0.0) or 0.0)
    pe_by_ts[p.ts_code] = pe_now if pe_now > 0 else None

  # 2) Aggregate per-industry stats (exclude self when computing peer stats
  #    is overkill at this pool size — median is robust)
  by_industry: dict[str, list[FinalPick]] = defaultdict(list)
  for p in picks:
    by_industry[p.downstream_industry].append(p)

  industry_stats: dict[str, PeerStats] = {}
  for industry, group in by_industry.items():
    if len(group) < min_peers:
      industry_stats[industry] = PeerStats(peer_count=len(group))
      continue
    pe_vals = [pe_by_ts[p.ts_code] for p in group if pe_by_ts[p.ts_code] is not None]
    ret_vals = [ret_by_ts[p.ts_code] for p in group if ret_by_ts[p.ts_code] is not None]
    s3_vals = [stage3_by_ts.get(p.ts_code) for p in group
               if stage3_by_ts.get(p.ts_code) is not None]
    industry_stats[industry] = PeerStats(
      pe_median=_median(pe_vals) if pe_vals else None,
      ret_60d_median=_median(ret_vals) if ret_vals else None,
      ret_60d_max=max(ret_vals) if ret_vals else None,
      stage3_median=_median(s3_vals) if s3_vals else None,
      peer_count=len(group),
    )

  # 3) Sector heat: multi-source fusion (S4.P0.4.1)
  #    - Stage 0/1 industry_tilt (resonance / hot-confirmation)
  #    - Realised 60d mean return per industry (the sector is actually moving)
  #    - Stage 2 fused_industries.priority (analyst/system view)
  sector_heat_map = _compute_sector_heat_map(picks, ret_by_ts, state)

  # S4.P0.4.6 — trend_continuation config (mirrors rotation; reward leaders)
  cont_cfg = (
    get_stage_config("stage4").get("composite", {}).get("trend_continuation", {})
    or {}
  )

  laggard_count = 0
  leader_count = 0
  for p in picks:
    stats = industry_stats.get(p.downstream_industry, PeerStats())
    heat = sector_heat_map.get(p.downstream_industry, 0.0)
    score, breakdown = compute_rotation_opportunity(
      ret_60d=ret_by_ts.get(p.ts_code),
      pe_ttm=pe_by_ts.get(p.ts_code),
      stage3_score=stage3_by_ts.get(p.ts_code),
      sector_heat=heat,
      peer_stats=stats,
      weights=weights,
      min_peers=min_peers,
      ret_20d=ret20_by_ts.get(p.ts_code),
    )
    p.rotation_score = score
    p.rotation_breakdown = breakdown
    if score >= 0.65:
      laggard_count += 1

    # Trend continuation (mutually exclusive with rotation)
    cont_score, cont_brk = compute_trend_continuation(
      ret_60d=ret_by_ts.get(p.ts_code),
      ret_20d=ret20_by_ts.get(p.ts_code),
      stage3_score=stage3_by_ts.get(p.ts_code),
      stage3_median=stats.stage3_median,
      rotation_score=score,
      ctx=ContinuationContext(
        sector_heat=heat,
        sector_median_ret_60d=stats.ret_60d_median,
        peer_count=stats.peer_count,
      ),
      cfg=cont_cfg,
    )
    p.continuation_score = cont_score
    p.continuation_breakdown = cont_brk
    if cont_score >= 0.55:
      leader_count += 1

  if not industry_stats:
    return ""
  return (
    f"rotation: {laggard_count} laggards / {leader_count} leaders detected "
    f"across {sum(1 for s in industry_stats.values() if s.peer_count >= min_peers)} "
    f"qualified sectors (min_peers={min_peers})"
  )


async def thesis_node(state: _Stage4State) -> dict:
  picks = state.get("final_picks") or []
  if not picks:
    return {"messages": ["stage4 thesis: no picks"]}
  bundles = state.get("risk_bundles") or {}
  as_of = str(state.get("as_of_date") or "")
  await write_theses_batch(picks, bundles=bundles, as_of_date=as_of)
  return {"final_picks": picks,
          "messages": [f"stage4 thesis: written for top-N (as_of={as_of})"]}


async def portfolio_node(state: _Stage4State) -> dict:
  picks = state.get("final_picks") or []
  bundles = state.get("risk_bundles") or {}
  if not picks:
    return {"portfolios": {}, "messages": ["stage4 portfolio: nothing to optimize"]}

  cfg = get_stage_config("stage4")["portfolio"]
  methods = cfg.get("methods", ["equal", "risk_parity", "black_litterman"])

  # S4.P0.3 — derive industry tilt from Stage 0 emerging resonance + Stage 1 hot
  industry_tilt = _build_industry_tilt(state)

  regime_score = float(state.get("regime_score", 0.5) or 0.5)
  out: dict[str, Portfolio] = {}
  for m in methods:
    out[m] = build_portfolio(
      list(picks), bundles, method=m,
      industry_tilt=industry_tilt, regime_score=regime_score,
    )
  default = cfg.get("default_method", "black_litterman")
  if default in out:
    # adopt weights from default into picks
    for src, dst in zip(out[default].picks, picks[:len(out[default].picks)], strict=False):
      dst.target_weight = src.target_weight
      dst.position_band = src.position_band

  return {
    "portfolios": out,
    "messages": [f"stage4 portfolio: {list(out.keys())} optimized (default={default})"],
  }


def _compute_sector_heat_map(
  picks: list[FinalPick],
  ret_by_ts: dict[str, float | None],
  state: _Stage4State,
) -> dict[str, float]:
  """S4.P0.4.1 — fuse multiple sector-heat signals into a single 0-1 score.

  Sources (additive, capped at 1.0):
    1. industry_tilt (Stage 0 resonance + Stage 1 hot type):  weight up to 0.50
    2. realised 60d mean return of in-portfolio peers:        weight up to 0.40
       (≥15% mean → +0.40, scales linearly from +5% threshold)
    3. Stage 2 fused_industries.priority:                     weight up to 0.20
       (high → +0.20, exploratory → +0.05)

  Why fusion matters: when Stage 0 is disabled (frequent in backtest /
  research mode) the tilt-only path collapsed sector_heat to ~0.30 mean,
  which `heat_gate` then halved — zeroing all rotation_scores. Adding
  realised return as a fallback guarantees the gate can fire whenever
  the sector is actually moving, regardless of news-flow availability.
  """
  from collections import defaultdict
  from statistics import fmean

  by_industry: dict[str, list[float]] = defaultdict(list)
  for p in picks:
    r = ret_by_ts.get(p.ts_code)
    if r is not None:
      by_industry[p.downstream_industry].append(r)

  tilt = _build_industry_tilt(state)

  fused = state.get("fused_industries") if isinstance(state, dict) else None
  priority_map: dict[str, str] = {}
  if isinstance(fused, list):
    for m in fused:
      ind = getattr(m, "industry", None)
      prio = getattr(m, "priority", None)
      if ind and prio:
        priority_map[ind] = str(prio)

  heat: dict[str, float] = {}
  for ind in {p.downstream_industry for p in picks}:
    h = 0.0
    # 1) tilt — cap contribution at 0.50 so a single news-source doesn't dominate
    h += min(0.50, max(0.0, tilt.get(ind, 0.0)))
    # 2) realised return — the sector is actually moving
    rs = by_industry.get(ind, [])
    if rs:
      avg = fmean(rs)
      if avg >= 0.15:
        h += 0.40
      elif avg >= 0.05:
        h += 0.40 * (avg - 0.05) / 0.10              # linear 0.05→0, 0.15→0.40
      elif avg >= 0.0:
        h += 0.10 * (avg / 0.05)                     # weak positive: 0-0.10
    # 3) Stage 2 priority
    prio = priority_map.get(ind, "")
    if prio == "high":
      h += 0.20
    elif prio == "exploratory":
      h += 0.05
    heat[ind] = float(min(1.0, max(0.0, h)))
  return heat


def _build_industry_tilt(state: _Stage4State) -> dict[str, float]:
  """S4.P0.3 — Industry-level over/under-weight signals for BL prior.

  Combines two upstream signals:
    1. Stage 0 emerging_industries.resonance_score (high resonance → +tilt)
    2. Stage 1 hot_industries via industries_with_meta type
       (double_confirmed → +0.5, validated → +0.2, emerging → 0)

  Output tilt ∈ [-1.0, +1.0]; consumed by _industry_tilt_prior to reweight.
  """
  tilt: dict[str, float] = {}

  emerging = state.get("emerging_industries") if isinstance(state, dict) else None
  if isinstance(emerging, list):
    for ei in emerging:
      res = float(getattr(ei, "resonance_score", 0.0) or 0.0)
      ind = getattr(ei, "industry", None)
      if not ind:
        continue
      # res > 4.0 → +1.0;  2.0 → +0.3;  < 2.0 → 0
      lift = max(0.0, min(1.0, (res - 2.0) / 2.0)) if res >= 2.0 else 0.0
      tilt[ind] = max(tilt.get(ind, 0.0), lift)

  with_meta = state.get("industries_with_meta") if isinstance(state, dict) else None
  if isinstance(with_meta, list):
    for m in with_meta:
      ind = getattr(m, "industry", None)
      t = getattr(m, "type", None)
      if not ind or t is None:
        continue
      type_val = getattr(t, "value", str(t))
      bonus = {"double_confirmed": 0.5, "validated": 0.2, "emerging": 0.0}.get(
        str(type_val), 0.0,
      )
      tilt[ind] = max(tilt.get(ind, 0.0), bonus)

  return tilt


def build_stage4_subgraph():
  g = StateGraph(_Stage4State)
  g.add_node("data_prep", data_prep_node)
  g.add_node("evaluate_picks", evaluate_picks_node)
  g.add_node("thesis", thesis_node)
  g.add_node("portfolio", portfolio_node)

  g.add_edge(START, "data_prep")
  g.add_edge("data_prep", "evaluate_picks")
  g.add_edge("evaluate_picks", "thesis")
  g.add_edge("thesis", "portfolio")
  g.add_edge("portfolio", END)
  logger.info("Stage4 subgraph compiled")
  return g.compile()
