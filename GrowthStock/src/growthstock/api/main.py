"""FastAPI entrypoint."""

from __future__ import annotations

# Load .env with override BEFORE any growthstock import so shell-leaked
# ANTHROPIC_BASE_URL / TUSHARE_TOKEN don't silently win over the project-
# configured values. This mirrors what scripts/compare_optimizations_backtest.py
# does and is required when the API is launched by uvicorn (which does not
# override shell env by default).
import os as _os
from pathlib import Path as _Path
try:
  from dotenv import load_dotenv as _load_dotenv
  _load_dotenv(_Path(__file__).resolve().parents[3] / ".env", override=True)
except ImportError:
  pass

import asyncio
import json
from datetime import datetime, timezone
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from growthstock.api.background import cancel_run, is_active, submit_run
from growthstock.api.models import (
  BacktestRequest,
  BacktestSummary,
  PickResponse,
  PortfolioResponse,
  RunDetail,
  RunHandle,
  RunRequest,
  RunSummary,
)
from growthstock.api.run_store import RunRecord, get_run_store
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


def _iso(ts: float) -> datetime:
  return datetime.fromtimestamp(ts, tz=timezone.utc)


def _record_to_summary(r: RunRecord) -> RunSummary:
  result = r.result or {}
  n_picks = len(result.get("final_picks") or [])
  return RunSummary(
    run_id=r.run_id, status=r.status,
    as_of_date=r.as_of_date or "",
    created_at=_iso(r.created_at), updated_at=_iso(r.updated_at),
    duration_seconds=r.duration_seconds, error=r.error,
    message_count=len(result.get("messages") or []),
    n_hot_industries=len(result.get("hot_industries") or []),
    n_upstream_candidates=sum(
      len(v) for v in (result.get("upstream_per_industry") or {}).values()
    ),
    n_scored_upstreams=len(result.get("scored_upstreams") or []),
    n_final_picks=n_picks,
  )


def _record_to_detail(r: RunRecord, store) -> RunDetail:
  result = r.result or {}
  final_picks = [PickResponse(**_strip_pick(p)) for p in (result.get("final_picks") or [])]
  portfolios = {
    method: PortfolioResponse(
      method=p["method"],
      expected_return=p["expected_return"],
      expected_volatility=p["expected_volatility"],
      sharpe=p["sharpe"],
      hhi=p["hhi"],
      industry_distribution=p["industry_distribution"],
      picks=[PickResponse(**_strip_pick(x)) for x in p.get("picks", [])],
    )
    for method, p in (result.get("portfolios") or {}).items()
  }
  messages = [m["message"] for m in store.messages_since(r.run_id, since_seq=0, limit=10000)]
  return RunDetail(
    run_id=r.run_id, status=r.status,
    as_of_date=r.as_of_date or "",
    created_at=_iso(r.created_at), updated_at=_iso(r.updated_at),
    duration_seconds=r.duration_seconds, error=r.error,
    messages=messages,
    hot_industries=list(result.get("hot_industries") or []),
    emerging_industries=list(result.get("emerging_industries") or []),
    hot_stocks=list(result.get("hot_stocks") or []),
    industries_with_meta=list(result.get("industries_with_meta") or []),
    upstream_per_industry=dict(result.get("upstream_per_industry") or {}),
    scored_upstreams=list(result.get("scored_upstreams") or []),
    final_picks=final_picks, portfolios=portfolios,
  )


def _strip_pick(p: dict) -> dict:
  return {
    "ts_code": p["ts_code"], "name": p["name"],
    "downstream_industry": p["downstream_industry"],
    "total_score": p["stage3_total_score"],
    "health_score": p["health_score"],
    "composite_score": p["composite_score"],
    "target_weight": p["target_weight"],
    "thesis": p.get("thesis", ""),
    "catalysts": list(p.get("catalysts") or []),
    "risks": list(p.get("risks") or []),
    # S4.P0.1 — multi-source signals through to API consumers
    "growth_score": float(p.get("growth_score", 0.0) or 0.0),
    "multi_theme_bonus": float(p.get("multi_theme_bonus", 0.0) or 0.0),
    "qualitative_moat_score": float(p.get("qualitative_moat_score", 0.0) or 0.0),
    "elasticity_score": float(p.get("elasticity_score", 0.0) or 0.0),
  }


def create_app() -> FastAPI:
  app = FastAPI(title="GrowthStock API", version="0.1.0")
  app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
  )

  @app.get("/healthz")
  def healthz() -> dict:
    return {"status": "ok"}

  @app.post("/api/v1/runs", response_model=RunHandle)
  async def create_run(req: RunRequest) -> RunHandle:
    try:
      to_date(req.as_of_date)
    except Exception as exc:
      raise HTTPException(status_code=400, detail=f"invalid as_of_date: {exc}")
    store = get_run_store()
    run_id = store.create_run(req.model_dump())
    submit_run(run_id, req)
    record = store.get(run_id)
    return RunHandle(run_id=run_id, status=record.status, created_at=_iso(record.created_at))

  @app.get("/api/v1/runs", response_model=list[RunSummary])
  def list_runs(limit: int = 50, status: str | None = None) -> list[RunSummary]:
    store = get_run_store()
    rows = store.list_recent(limit=limit, status=status)
    return [_record_to_summary(r) for r in rows]

  @app.get("/api/v1/runs/{run_id}", response_model=RunDetail)
  def get_run(run_id: str) -> RunDetail:
    store = get_run_store()
    r = store.get(run_id)
    if r is None:
      raise HTTPException(status_code=404, detail="run not found")
    return _record_to_detail(r, store)

  @app.delete("/api/v1/runs/{run_id}")
  def delete_run(run_id: str) -> dict:
    store = get_run_store()
    if store.get(run_id) is None:
      raise HTTPException(status_code=404, detail="run not found")
    cancelled = cancel_run(run_id)
    deleted = store.delete(run_id)
    logger.info(f"deleted run {run_id} (cancelled={cancelled})")
    return {"run_id": run_id, "deleted": deleted, "cancelled": cancelled}

  @app.get("/api/v1/runs/{run_id}/stream")
  async def stream_run(run_id: str) -> StreamingResponse:
    store = get_run_store()
    if store.get(run_id) is None:
      raise HTTPException(status_code=404, detail="run not found")

    async def gen() -> AsyncIterator[str]:
      seen = 0
      idle_loops = 0
      while True:
        msgs = store.messages_since(run_id, since_seq=seen, limit=50)
        if msgs:
          for m in msgs:
            yield f"data: {json.dumps(m)}\n\n"
            seen = max(seen, m["seq"])
          idle_loops = 0
        else:
          idle_loops += 1
        rec = store.get(run_id)
        if rec and rec.status in ("succeeded", "failed"):
          yield f"event: done\ndata: {json.dumps({'status': rec.status})}\n\n"
          break
        if idle_loops > 600:                                   # ~5 min idle ⇒ close
          yield "event: timeout\ndata: {}\n\n"; break
        await asyncio.sleep(0.5)

    return StreamingResponse(gen(), media_type="text/event-stream")

  @app.post("/api/v1/backtest", response_model=BacktestSummary)
  async def run_backtest_endpoint(req: BacktestRequest) -> BacktestSummary:
    from growthstock.services import BacktestConfig, run_backtest

    cfg = BacktestConfig(
      start=to_date(req.start),
      end=to_date(req.end),
      frequency=req.frequency,
      include_industries=tuple(req.include_industries or ()),
      enable_council=False,
      enable_stage0=True,
    )
    try:
      run = await run_backtest(cfg)
    except ValueError:
      raise HTTPException(status_code=422, detail="no portfolios generated")
    result = run.result

    # P1.2 — track factor IC for future Bayesian weight updates
    try:
      from growthstock.backtest.ic_persist import persist_ic_from_backtest
      persist_ic_from_backtest(run.scored_per_date, result.portfolio_nav)
    except Exception as exc:
      from growthstock.utils.logger import logger as _lg
      _lg.warning(f"IC persist failed (non-fatal): {exc}")

    nav_curve: list[dict[str, Any]] = []
    bench_map = {d.isoformat(): v for d, v in result.benchmark_nav}
    for d, v in result.portfolio_nav:
      nav_curve.append({
        "date": d.isoformat(), "port": v,
        "bench": bench_map.get(d.isoformat()),
      })

    return BacktestSummary(
      start_date=result.start_date.isoformat(),
      end_date=result.end_date.isoformat(),
      total_return=result.total_return,
      benchmark_return=result.benchmark_return,
      annual_return=result.annual_return,
      annual_vol=result.annual_vol,
      sharpe=result.sharpe,
      max_drawdown=result.max_drawdown,
      information_ratio=result.information_ratio,
      hit_rate=result.hit_rate_vs_benchmark,
      avg_turnover=result.avg_turnover,
      rebalance_count=len(result.rebalance_dates),
      nav_curve=nav_curve,
      per_period=result.per_period_returns,
    )

  @app.get("/api/v1/kg/industries")
  def list_kg_industries() -> dict:
    from growthstock.kg.store import get_kg_store
    kg = get_kg_store()
    # Pull industries from edges
    industries: dict[str, int] = {}
    for e in kg._edges.values() if hasattr(kg, "_edges") else []:           # noqa: SLF001
      industries[e.downstream_industry] = industries.get(e.downstream_industry, 0) + 1
    return {"total_edges": len(kg), "industries": industries}

  @app.get("/api/v1/cost")
  def cost_stats() -> dict:
    import os as _os

    from growthstock.tools.llm_provider import get_llm_provider
    from growthstock.tools.tracing import is_active as tracing_active

    p = get_llm_provider()
    cache = p.cache_stats()
    by_tier = cache.get("by_tier", {})
    return {
      "session_cost_usd": p.total_cost(),
      "lifetime_cost_usd": sum(t.get("cost_usd", 0.0) for t in by_tier.values()),
      "cache": cache,
      "tracing": {
        "enabled": tracing_active(),
        "project": _os.environ.get("LANGCHAIN_PROJECT", "growthstock"),
      },
      "mode": "mock" if (p.mock_mode or p._live_dead) else "live",  # noqa: SLF001
    }

  @app.get("/api/v1/providers/stats")
  def provider_stats() -> dict:
    from growthstock.tools.providers import get_provider_chain
    return get_provider_chain().stats()

  @app.get("/api/v1/runs/active/{run_id}")
  def run_active(run_id: str) -> dict:
    return {"run_id": run_id, "active": is_active(run_id)}

  logger.info("GrowthStock API ready")
  return app


# Module-level app for uvicorn
app = create_app()
