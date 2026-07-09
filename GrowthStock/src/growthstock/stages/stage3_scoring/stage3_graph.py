"""Stage 3 LangGraph subgraph.

Topology:
  start
   ↓
  data_prep (fetch financials + prosperity per industry)
   ↓
  ┌─────────┬───────────┬──────┬────────┐  (factors parallel)
  ▼         ▼           ▼      ▼        ▼
exposure  elasticity  moat  growth  llm_moat_aug
   └──┬──────┴────────┬──────┘
      ▼               ▼
   compose (per candidate: weights from profile_selector → 0-100)
      ↓
   ranker (per-industry + global)
      ↓
   END
"""

from __future__ import annotations

import asyncio
from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from growthstock.config import get_stage_config
from growthstock.schemas import (
  FactorScoreDetail,
  ScoredUpstream,
  UpstreamCandidate,
)
from growthstock.stages.stage3_scoring.composer import (
  composite_score,
  compute_confidence,
  fuse_with_qualitative_moat,
)
from growthstock.stages.stage3_scoring.data_prep import (
  CompanyFinancials,
  IndustryProsperity,
  batch_fetch_financials,
  fetch_downstream_prosperity,
)
from growthstock.stages.stage3_scoring.factors.elasticity import compute_elasticity
from growthstock.stages.stage3_scoring.factors.exposure import compute_exposure
from growthstock.stages.stage3_scoring.factors.growth import compute_growth
from growthstock.stages.stage3_scoring.factors.moat import compute_moat
from growthstock.stages.stage3_scoring.factors.valuation_room import (
  compute_valuation_room,
)
from growthstock.stages.stage3_scoring.profile_selector import select_profile
from growthstock.stages.stage3_scoring.qualitative_moat import evaluate_batch
from growthstock.stages.stage3_scoring.ranker import rank_dual
from growthstock.utils.logger import logger

# Cap parallel industries when calling functions that hit Tushare directly.
# Combined with industry_signal._PEER_FETCH_WORKERS=4, peak sockets = 4×4 = 16,
# well below macOS default ephemeral port + Tushare rate-limit thresholds.
_STAGE3_INDUSTRY_CONCURRENCY = 4


class _Stage3State(TypedDict, total=False):
  as_of_date: str
  upstream_candidates: list[UpstreamCandidate]

  prosperity_map: dict[str, IndustryProsperity]
  financials_map: dict[str, CompanyFinancials]
  qual_moat_map: dict[str, tuple[float, str]]
  regime_score: float                              # S3.P0.5 — market regime gate

  scored_upstreams: list[ScoredUpstream]

  messages: Annotated[list[str], add]


async def data_prep_node(state: _Stage3State) -> dict:
  """Fetch downstream prosperity (per industry) + financials (per company).

  M3.1: also enrich each IndustryProsperity with a real SW-peer historical
  signal (mean quarterly revenue YoY across 30 peers), so Stage 3's Huber
  elasticity regression has a real X variable instead of synthetic noise.
  """
  candidates = state.get("upstream_candidates") or []
  industries = sorted({c.downstream_industry for c in candidates})
  as_of = state["as_of_date"]

  prosperity_results = await asyncio.gather(
    *[fetch_downstream_prosperity(ind, as_of) for ind in industries]
  )
  prosperity_map = dict(zip(industries, prosperity_results, strict=False))

  # Inject real industry signal (best-effort; degrades silently on failure).
  # Bounded concurrency: fetch_industry_signal internally spins ThreadPoolExecutor(4)
  # and hits Tushare directly (bypasses global client). Cap parallel industries to
  # avoid connection storms — see tushare_client._PEER_FETCH_WORKERS.
  try:
    from growthstock.tools.industry_signal import fetch_industry_signal

    industry_semaphore = asyncio.Semaphore(_STAGE3_INDUSTRY_CONCURRENCY)

    async def _fetch_one(ind: str):
      async with industry_semaphore:
        return await asyncio.to_thread(fetch_industry_signal, ind, as_of)

    sig_results = await asyncio.gather(
      *[_fetch_one(ind) for ind in industries],
      return_exceptions=True,
    )
    for ind, sig in zip(industries, sig_results, strict=False):
      if isinstance(sig, list) and sig:
        prosperity_map[ind].historical_signal = sig
  except Exception as exc:
    logger.warning(f"industry_signal enrich failed: {exc}")

  # P2 — forward nowcast (cheap; best-effort; lifts composite_growth toward future)
  try:
    from datetime import date as _date
    from growthstock.tools.industry_nowcast import nowcast_industry
    raw_signals = state.get("raw_signals") or []
    as_of_d = _date.fromisoformat(as_of) if isinstance(as_of, str) else as_of
    nc_results = await asyncio.gather(
      *[nowcast_industry(ind, as_of_d, raw_signals=raw_signals) for ind in industries],
      return_exceptions=True,
    )
    for ind, nc in zip(industries, nc_results, strict=False):
      if isinstance(nc, dict) and nc.get("confidence", 0.0) > 0.3:
        p = prosperity_map[ind]
        p.nowcast_growth = float(nc.get("nowcast_growth", 0.0))
        p.nowcast_components = {k: float(v) for k, v in nc.items() if k != "nowcast_growth"}
        p.nowcast_confidence = float(nc.get("confidence", 0.0))
        # Blend nowcast into composite_growth (60% backward / 40% forward)
        p.composite_growth = float(
          0.6 * p.composite_growth + 0.4 * p.nowcast_growth
        )
  except Exception as exc:
    logger.warning(f"industry_nowcast enrich failed: {exc}")

  pairs = [(c.ts_code, c.downstream_industry) for c in candidates]
  fin_map = await batch_fetch_financials(pairs, as_of)

  # S3.P0.5 — detect market regime + populate 60d momentum on each fin
  regime_score = 0.5                                    # neutral fallback
  try:
    from growthstock.tools.market_regime import detect_market_regime
    regime = await detect_market_regime(as_of)
    regime_score = regime.regime_score
    logger.info(
      f"market regime: {regime.label} score={regime.regime_score:.2f} "
      f"(pos={regime.price_vs_ma200:+.2%}, slope={regime.ma200_slope_60d:+.2%})"
    )
  except Exception as exc:
    logger.warning(f"regime detection failed: {exc}; defaulting neutral")

  try:
    await _populate_60d_momentum(fin_map, as_of)
  except Exception as exc:
    logger.warning(f"60d momentum enrich failed: {exc}")

  signal_coverage = sum(
    1 for p in prosperity_map.values() if getattr(p, "historical_signal", None)
  )
  return {
    "prosperity_map": prosperity_map,
    "regime_score": regime_score,
    "financials_map": fin_map,
    "messages": [
      f"data_prep: {len(industries)} industries × {len(fin_map)} companies "
      f"(real_signal={signal_coverage}/{len(industries)})"
    ],
  }


async def qualitative_moat_node(state: _Stage3State) -> dict:
  candidates = state.get("upstream_candidates") or []
  qual_map = await evaluate_batch(candidates)
  return {
    "qual_moat_map": qual_map,
    "messages": [f"qual_moat: {len(qual_map)} companies evaluated"],
  }


def _enrich_fin_with_candidate(fin, candidate) -> "CompanyFinancials":
  """Overlay Stage 2 real candidate data onto CompanyFinancials.

  Stage 2 (M1-M4) already pulled real Tushare business-quality + extracted
  market_share/orders/domestic_replacement from research reports. Stage 3
  was still computing Moat/Growth/Exposure from synthetic _synth_financials
  values. This bridges the gap without changing factor signatures.

  Returns a NEW dataclass instance (immutable update) so the cache-shared
  fin isn't mutated for subsequent candidates of the same ts_code.
  """
  if candidate is None:
    return fin
  import dataclasses

  patches: dict = {}
  if candidate.market_share_pct is not None:
    patches["market_share_in_segment"] = float(candidate.market_share_pct)
  if candidate.rd_intensity is not None:
    patches["rd_ratio_ttm"] = float(candidate.rd_intensity)
  if candidate.capex_growth_yoy is not None:
    # candidate field is in % units (e.g. 51.2 for +51%); fin expects 0.51
    patches["capex_growth_yoy"] = float(candidate.capex_growth_yoy) / 100.0
  if candidate.customer_concentration is not None:
    patches["top5_customer_pct"] = float(candidate.customer_concentration)
  if candidate.business_exposure_pct is not None:
    # update segment_revenue_pct: put real exposure under the candidate's
    # primary segment, keep "其他" residual to sum to 1
    seg_name = (
      candidate.upstream_segments[0].segment_name
      if candidate.upstream_segments else "核心业务"
    )
    pct = float(min(1.0, max(0.0, candidate.business_exposure_pct)))
    patches["segment_revenue_pct"] = {seg_name: pct, "其他": max(0.0, 1.0 - pct)}
  # orders_growth_yoy: convert candidate value (% units) to orders_to_revenue
  # proxy ratio. +50% yoy → 1.5x ratio uplift over baseline 1.0
  if candidate.orders_growth_yoy is not None:
    pct = float(candidate.orders_growth_yoy) / 100.0
    patches["orders_to_revenue"] = max(0.1, min(4.0, 1.0 + pct))

  if not patches:
    return fin
  return dataclasses.replace(fin, **patches)


async def factor_and_score_node(state: _Stage3State) -> dict:
  """Compute four factors per candidate, fuse moat, compose, return scored list.

  SW-only candidates (those discovered exclusively via SW industry membership,
  with no seed / research_report / KG corroboration) must clear a Huber
  regression elasticity gate. Without it, Path A's SW backfill would flood
  Stage 3 with same-industry-but-unrelated names. The gate keeps SW peers
  whose revenue actually tracks downstream prosperity.
  """
  candidates = state.get("upstream_candidates") or []
  prosperity_map = state.get("prosperity_map") or {}
  fin_map = state.get("financials_map") or {}
  qual_map = state.get("qual_moat_map") or {}

  sw_cfg = get_stage_config("stage3").get("sw_only_gate", {}) or {}
  gate_enabled = bool(sw_cfg.get("enabled", True))
  min_r2 = float(sw_cfg.get("min_r2", 0.05))
  min_beta = float(sw_cfg.get("min_beta", 0.30))

  # P0.3 — peer PE median per industry, used by valuation_room.relative_pe.
  # Computed BEFORE per-candidate loop so each fin can be enriched.
  _attach_peer_pe_medians(candidates, fin_map)

  # P1.3 — Two-pass to apply cross-sectional (industry-level) percentile rank
  # before composing total_score. This corrects for systematic factor-level
  # biases (e.g. tech industries score higher on elasticity on average), so
  # candidates are judged on relative position within their downstream
  # industry, not just absolute factor values.

  # Pass 1: compute raw factors per surviving candidate
  raw_records: list[dict] = []
  sw_filtered = 0
  sw_kept = 0

  for c in candidates:
    fin = fin_map.get(c.ts_code)
    prosperity = prosperity_map.get(c.downstream_industry)
    if fin is None or prosperity is None:
      logger.debug(f"skip {c.ts_code}: missing financials or prosperity")
      continue

    # P0 — overlay Stage 2 M1-M4 real candidate data onto the synthetic fin
    fin = _enrich_fin_with_candidate(fin, c)

    exposure = compute_exposure(c, fin, prosperity)
    elasticity = compute_elasticity(fin, prosperity)
    moat = compute_moat(fin, candidate=c)
    growth = compute_growth(fin, candidate=c)
    regime_score = float(state.get("regime_score", 0.5) or 0.5)
    valuation = compute_valuation_room(fin, prosperity, regime_score=regime_score)

    # SW-only elasticity gate (early bail before percentile pool)
    is_sw_only = (
      gate_enabled
      and list(c.discovered_from) == ["sw_classification"]
    )
    if is_sw_only:
      beta = float(elasticity.breakdown.get("beta", 0.0))
      r2 = float(elasticity.breakdown.get("r2", 0.0))
      if r2 < min_r2 or beta < min_beta:
        sw_filtered += 1
        logger.debug(
          f"sw_only_gate filtered {c.ts_code} {c.name} "
          f"(β={beta:.2f}, r²={r2:.3f}, industry={c.downstream_industry})"
        )
        continue
      sw_kept += 1

    # Fuse qualitative moat (computed before percentile so the rank includes it)
    qual_score, qual_summary = qual_map.get(c.ts_code, (0.5, ""))
    moat = fuse_with_qualitative_moat(moat, qual_score)

    raw_records.append({
      "candidate": c,
      "exposure": exposure, "elasticity": elasticity,
      "moat": moat, "growth": growth,
      "valuation_room": valuation,
      "qual_summary": qual_summary, "qual_score": qual_score,
    })

  # Pass 2: industry-level percentile rank, blended back into each factor
  _apply_cross_sectional_normalization(raw_records)

  scored: list[ScoredUpstream] = []
  for r in raw_records:
    c = r["candidate"]
    factors: dict[str, FactorScoreDetail] = {
      "exposure": r["exposure"],
      "elasticity": r["elasticity"],
      "moat": r["moat"],
      "growth": r["growth"],
      "valuation_room": r["valuation_room"],
    }
    profile_name, weights = select_profile(c.downstream_industry)
    total = composite_score(factors, weights)
    confidence = compute_confidence(factors, c.confidence)

    scored.append(ScoredUpstream.from_candidate(
      c,
      exposure=r["exposure"], elasticity=r["elasticity"],
      moat=r["moat"], growth=r["growth"],
      valuation_room=r["valuation_room"],
      weight_profile=profile_name, weights_used=weights,
      total_score=total, confidence=confidence,
    ))
    scored[-1].qualitative_moat = r["qual_summary"]
    scored[-1].qualitative_moat_score = r["qual_score"]

  msgs = [f"factor_and_score: scored {len(scored)} companies (cross-sectional ranked)"]
  if sw_filtered or sw_kept:
    msgs.append(
      f"sw_only_gate: {sw_kept} SW-only kept (r²≥{min_r2}, β≥{min_beta}), "
      f"{sw_filtered} dropped"
    )

  return {
    "scored_upstreams": scored,
    "messages": msgs,
  }


def _apply_cross_sectional_normalization(records: list[dict]) -> None:
  """In-place: blend industry-internal percentile rank into each factor score.

  Why: absolute factor scores show systematic industry-level bias (tech
  candidates score higher on elasticity on average). Without normalization,
  tech industries dominate Top-N globally regardless of relative quality.

  Method: for each (industry, factor) bucket, compute percentile rank →
  blend ABSOLUTE × 0.6 + RANK × 0.4. Preserves absolute information for
  truly strong vs truly weak, but rewards relative leaders.
  """
  if not records:
    return
  cfg = get_stage_config("stage3").get("cross_sectional", {}) or {}
  if not cfg.get("enabled", True):
    return
  blend_rank = float(cfg.get("rank_weight", 0.40))
  blend_abs = 1.0 - blend_rank

  from collections import defaultdict
  by_industry: dict[str, list[dict]] = defaultdict(list)
  for r in records:
    by_industry[r["candidate"].downstream_industry].append(r)

  for industry, group in by_industry.items():
    if len(group) < 2:
      continue                                  # no peer cohort to rank against
    for factor_name in ("exposure", "elasticity", "moat", "growth", "valuation_room"):
      scores = [r[factor_name].score for r in group]
      ranks = _percentile_ranks(scores)
      for r, rank in zip(group, ranks, strict=False):
        original = r[factor_name].score
        blended = blend_abs * original + blend_rank * rank
        # Persist normalization metadata into breakdown for explainability
        try:
          r[factor_name].breakdown["industry_rank"] = float(rank)
          r[factor_name].breakdown["pre_norm_score"] = float(original)
        except Exception:
          pass
        r[factor_name].score = float(max(0.0, min(1.0, blended)))


async def _populate_60d_momentum(fin_map: dict, as_of: str) -> None:
  """In-place: fill fin.recent_return_60d via Tushare daily prices.

  Best-effort. Failures degrade silently — valuation_room.momentum_confirm
  returns neutral 0.5 when None, so the only downside is losing the
  value-trap filter for that candidate.
  """
  if not fin_map:
    return
  from growthstock.tools.financials import fetch_daily_prices
  from growthstock.utils.time_utils import to_date

  as_of_d = to_date(as_of)
  sem = asyncio.Semaphore(8)

  async def _one(ts_code: str, fin) -> None:
    async with sem:
      try:
        df = await fetch_daily_prices(ts_code, as_of_d.isoformat(),
                                      lookback_days=120)
      except Exception:
        return
      if df.is_empty() or "pct_chg" not in df.columns:
        return
      ds = df.sort("trade_date", descending=False)
      pcts = [
        float(r["pct_chg"]) / 100.0
        for r in ds.iter_rows(named=True)
        if r.get("pct_chg") is not None
      ]
      if len(pcts) < 30:
        return
      window = pcts[-60:] if len(pcts) >= 60 else pcts
      cum = 1.0
      for r in window:
        cum *= (1.0 + r)
      fin.recent_return_60d = float(cum - 1.0)

  await asyncio.gather(*[_one(ts, fin) for ts, fin in fin_map.items()])


def _attach_peer_pe_medians(
  candidates: list[UpstreamCandidate],
  fin_map: dict,
) -> None:
  """In-place: for each ts_code, set fin.peer_pe_median to the median PE_ttm
  of all other candidates in the same downstream industry.

  Used by valuation_room.relative_pe to detect premium-vs-peers. We exclude
  the candidate itself from the median to avoid self-reference bias when
  industry pools are small.
  """
  from collections import defaultdict
  from statistics import median as _median

  by_industry: dict[str, list[tuple[str, float]]] = defaultdict(list)
  for c in candidates:
    fin = fin_map.get(c.ts_code)
    if fin is None or fin.pe_ttm is None or fin.pe_ttm <= 0:
      continue
    by_industry[c.downstream_industry].append((c.ts_code, float(fin.pe_ttm)))

  for industry, pool in by_industry.items():
    if len(pool) < 3:
      continue                                    # too few peers for a stable median
    for ts_code, _ in pool:
      others = [pe for tc, pe in pool if tc != ts_code]
      if not others:
        continue
      fin = fin_map.get(ts_code)
      if fin is not None:
        fin.peer_pe_median = float(_median(others))


def _percentile_ranks(values: list[float]) -> list[float]:
  """Return rank percentile in [0, 1] for each element. Ties get average rank."""
  n = len(values)
  if n == 0:
    return []
  if n == 1:
    return [0.5]
  indexed = sorted(enumerate(values), key=lambda x: x[1])
  ranks = [0.0] * n
  i = 0
  while i < n:
    j = i
    # collect equal-value run
    while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
      j += 1
    avg_rank = (i + j) / 2
    pct = avg_rank / (n - 1)
    for k in range(i, j + 1):
      orig_idx = indexed[k][0]
      ranks[orig_idx] = pct
    i = j + 1
  return ranks


async def ranker_node(state: _Stage3State) -> dict:
  scored = state.get("scored_upstreams") or []
  ranked = rank_dual(scored)
  return {
    "scored_upstreams": ranked,
    "messages": [
      f"ranker: {len(ranked)} survived "
      f"(filtered by min_confidence/min_score)"
    ],
  }


def build_stage3_subgraph():
  g = StateGraph(_Stage3State)
  g.add_node("data_prep", data_prep_node)
  g.add_node("qualitative_moat", qualitative_moat_node)
  g.add_node("factor_and_score", factor_and_score_node)
  g.add_node("ranker", ranker_node)

  # data_prep and qualitative_moat run in parallel after START
  g.add_edge(START, "data_prep")
  g.add_edge(START, "qualitative_moat")
  # both must complete before scoring (LangGraph handles join automatically)
  g.add_edge("data_prep", "factor_and_score")
  g.add_edge("qualitative_moat", "factor_and_score")
  g.add_edge("factor_and_score", "ranker")
  g.add_edge("ranker", END)
  logger.info("Stage3 subgraph compiled")
  return g.compile()


# numpy import kept for future statistical work — no public symbol needed
_ = (Any,)
