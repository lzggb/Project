"""Typer CLI for running the pipeline end-to-end."""

from __future__ import annotations

import asyncio
import uuid
from datetime import date

import typer
from rich.console import Console
from rich.table import Table

from growthstock.config import ensure_data_dirs
from growthstock.services import BacktestConfig, PipelineConfig, run_backtest, run_pipeline
from growthstock.tools.llm_provider import get_llm_provider
from growthstock.utils.logger import logger


app = typer.Typer(
  help="GrowthStock — quantamental stock recommendation pipeline",
  no_args_is_help=False,
)
console = Console()


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
  if ctx.invoked_subcommand is None:
    typer.echo(ctx.get_help())


@app.command()
def run(
  as_of: str = typer.Option(None, "--as-of", help="YYYY-MM-DD; defaults to today"),
  top_industry: int = typer.Option(5, "--top-industry"),
  top_final: int = typer.Option(10, "--top-final"),
  no_council: bool = typer.Option(False, "--no-council", help="Disable LLM Council"),
  no_stage0: bool = typer.Option(False, "--no-stage0", help="Skip early signal radar"),
  no_stage2: bool = typer.Option(False, "--no-stage2", help="Skip supply chain mapping"),
  no_stage3: bool = typer.Option(False, "--no-stage3", help="Skip multi-factor scoring"),
  no_stage4: bool = typer.Option(False, "--no-stage4", help="Skip risk filter + portfolio"),
  exclude: list[str] = typer.Option(None, "--exclude", help="Exclude industries"),
  include_industry: list[str] = typer.Option(
    None, "--include-industry",
    help="Force-include into Stage 2 (matches KG seed names: 光模块/电池/CPO/...)",
  ),
) -> None:
  """Run the full pipeline (Stage 0 + 1 → Fusion → Stage 2 → 3 → 4)."""
  asyncio.run(_run_pipeline(
    as_of, top_industry, top_final,
    no_council, no_stage0, no_stage2, no_stage3, no_stage4, exclude, include_industry,
  ))


async def _run_pipeline(
  as_of: str | None,
  top_industry: int,
  top_final: int,
  no_council: bool,
  no_stage0: bool,
  no_stage2: bool,
  no_stage3: bool,
  no_stage4: bool,
  exclude: list[str] | None,
  include_industry: list[str] | None = None,
) -> None:
  ensure_data_dirs()
  as_of_date = as_of or date.today().strftime("%Y-%m-%d")
  run_id = f"run-{as_of_date}-{uuid.uuid4().hex[:6]}"

  console.print(f"[bold green]GrowthStock pipeline starting[/] run_id={run_id} as_of={as_of_date}")

  cfg = PipelineConfig(
    as_of_date=as_of_date,
    top_industry=top_industry,
    top_final=top_final,
    exclude_industries=tuple(exclude or ()),
    force_include_industries=tuple(include_industry or ()),
    enable_council=not no_council,
    enable_stage0=not no_stage0,
    enable_stage2=not no_stage2,
    enable_stage3=not no_stage3,
    enable_stage4=not no_stage4,
    run_id=run_id,
  )
  final_state = await run_pipeline(
    cfg, on_message=lambda m: console.print(f"  • {m}"),
  )

  _render_report(final_state)
  cost = get_llm_provider().total_cost()
  console.print(f"\n[dim]LLM total cost: ${cost:.4f}[/]")
  from growthstock.kg.store import get_kg_store
  console.print(f"[dim]KG size: {len(get_kg_store())} edges[/]")


@app.command()
def ingest_boards(
  boards: list[str] = typer.Option(
    None, "--board", "-b",
    help="Specific board names (THS/EM concept board name); omit to use all mapped boards",
  ),
  concurrency: int = typer.Option(3, "--concurrency"),
  persist_kg: bool = typer.Option(True, "--persist-kg/--no-persist-kg"),
) -> None:
  """Pull authoritative supply-chain constituents from AkShare concept boards.

  Each concept board (e.g. '人形机器人', 'CPO', '固态电池') is maintained by
  东财/同花顺 and maps directly to a KG industry/segment. Much faster and more
  accurate than web research extraction.
  """
  asyncio.run(_run_ingest_boards(boards, concurrency, persist_kg))


async def _run_ingest_boards(
  boards: list[str] | None, concurrency: int, persist_kg: bool,
) -> None:
  from pathlib import Path

  from growthstock.config import DATA_DIR
  from growthstock.ingest.board_ingester import (
    BOARD_MAPPING,
    ingest_all_mapped_boards,
    ingest_one_board,
  )
  from growthstock.kg import get_kg_store

  before = len(get_kg_store())
  if boards:
    stats_list = []
    for b in boards:
      stats_list.append(await ingest_one_board(b))
  else:
    console.print(
      f"[bold green]ingest-boards[/] all {len(BOARD_MAPPING)} mapped boards · "
      f"concurrency={concurrency}"
    )
    stats_list = await ingest_all_mapped_boards(concurrency=concurrency)

  console.rule("Summary")
  t = Table(show_header=True, header_style="bold cyan")
  t.add_column("Board"); t.add_column("→ Industry"); t.add_column("Segment")
  t.add_column("Found", justify="right"); t.add_column("Written", justify="right")
  total = 0
  for s in stats_list:
    if not s.industry:
      continue
    t.add_row(s.board, s.industry, s.segment[:24],
              str(s.found), str(s.written))
    total += s.written
  console.print(t)
  after = len(get_kg_store())
  console.print(f"\nKG: {before} → {after} edges (+{after - before} new)")

  if persist_kg:
    snap = Path(DATA_DIR / "cache" / "kg_snapshot.pkl")
    snap.parent.mkdir(parents=True, exist_ok=True)
    get_kg_store().snapshot(str(snap))
    console.print(f"[dim]Persisted: {snap}[/]")


@app.command()
def ingest(
  industries: list[str] = typer.Option(
    ..., "--industry", "-i", help="Industries to ingest (repeatable)",
  ),
  per_query: int = typer.Option(8, "--per-query", help="Search hits per query"),
  max_articles: int = typer.Option(6, "--max-articles", help="Articles to extract per industry"),
  concurrency: int = typer.Option(4, "--concurrency"),
  allow_any_domain: bool = typer.Option(False, "--allow-any-domain"),
  persist_kg: bool = typer.Option(True, "--persist-kg/--no-persist-kg",
                                   help="Persist KG snapshot for future runs"),
) -> None:
  """Web-search → fetch → LLM extract → write to KG + corpus."""
  asyncio.run(_run_ingest(
    industries=list(industries), per_query=per_query,
    max_articles=max_articles, concurrency=concurrency,
    allow_any_domain=allow_any_domain, persist_kg=persist_kg,
  ))


async def _run_ingest(
  *, industries, per_query, max_articles, concurrency,
  allow_any_domain, persist_kg,
) -> None:
  from growthstock.config import DATA_DIR
  from growthstock.ingest.runner import ingest_many
  from growthstock.kg import get_kg_store

  console.print(
    f"[bold green]Ingest[/] {len(industries)} industries · "
    f"per-query={per_query} max-articles={max_articles}"
  )
  stats_list = await ingest_many(
    industries, per_query=per_query, max_articles=max_articles,
    concurrency=concurrency, allow_any_domain=allow_any_domain,
  )

  console.rule("Summary")
  t = Table(show_header=True, header_style="bold cyan")
  t.add_column("Industry"); t.add_column("Searched", justify="right")
  t.add_column("Filtered", justify="right"); t.add_column("Fetched", justify="right")
  t.add_column("Ingested", justify="right"); t.add_column("Edges", justify="right")
  total_edges = 0
  for s in stats_list:
    t.add_row(s.industry, str(s.searched), str(s.filtered),
              str(s.fetched), str(s.ingested), str(s.edges_written))
    total_edges += s.edges_written
  console.print(t)

  kg = get_kg_store()
  console.print(f"\nKG size: {len(kg)} edges (+{total_edges} from this ingest)")
  if persist_kg:
    snap_path = DATA_DIR / "cache" / "kg_snapshot.pkl"
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    kg.snapshot(str(snap_path))
    console.print(f"[dim]Persisted snapshot: {snap_path}[/]")


@app.command()
def monitor(
  run_id: str = typer.Option(..., "--run-id", help="Source run providing the portfolio"),
  as_of: str = typer.Option(None, "--as-of", help="Date to evaluate against (defaults today)"),
  webhook: str = typer.Option(None, "--webhook", help="POST alerts to this URL"),
  out_dir: str = typer.Option("reports/monitor", "--out-dir"),
) -> None:
  """Re-evaluate a previously generated portfolio. Emit alerts + Markdown report."""
  asyncio.run(_run_monitor(run_id, as_of, webhook, out_dir))


async def _run_monitor(
  run_id: str, as_of: str | None, webhook: str | None, out_dir: str,
) -> None:
  from pathlib import Path
  from growthstock.api.run_store import get_run_store
  from growthstock.stages.stage5_monitor import MonitorEngine
  from growthstock.stages.stage5_monitor.alerts import AlertSink
  from growthstock.stages.stage5_monitor.engine import (
    HoldingSnapshot, render_markdown_report,
  )

  store = get_run_store()
  rec = store.get(run_id)
  if rec is None or rec.result is None:
    console.print(f"[red]run {run_id} not found or empty[/]"); return

  portfolios = rec.result.get("portfolios") or {}
  port = portfolios.get("black_litterman") or next(iter(portfolios.values()), None)
  if not port or not port.get("picks"):
    console.print("[red]no portfolio found in run[/]"); return

  holdings = [
    HoldingSnapshot(
      ts_code=p["ts_code"], name=p["name"],
      industry=p["downstream_industry"],
      target_weight=float(p["target_weight"]),
      inception_composite=float(p["composite_score"]),
      inception_health=float(p["health_score"]),
    )
    for p in port["picks"]
  ]
  as_of_d = as_of or date.today().isoformat()
  console.print(f"[bold]Monitor[/] run={run_id} holdings={len(holdings)} as_of={as_of_d}")

  engine = MonitorEngine(alert_sink=AlertSink(webhook_url=webhook))
  report = await engine.check(holdings, as_of=as_of_d)

  out = Path(out_dir) / f"{run_id}_{as_of_d}.md"
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(render_markdown_report(report), encoding="utf-8")
  json_out = out.with_suffix(".json")
  MonitorEngine.save_report(report, json_out)

  if report.rebalance_recommended:
    console.print(f"\n[bold red]🔁 Rebalance recommended[/]")
    for r in report.rebalance_reasons:
      console.print(f"  · {r}")
  else:
    console.print(f"\n[bold green]✅ Hold — no rebalance trigger[/]")
  console.print(f"\nReports: {out}, {json_out}")


@app.command()
def backtest(
  start: str = typer.Option(..., "--start", help="First rebalance date YYYY-MM-DD"),
  end: str = typer.Option(..., "--end", help="Backtest end date YYYY-MM-DD"),
  frequency: str = typer.Option("monthly", "--freq", help="monthly | quarterly"),
  include_industry: list[str] = typer.Option(
    None, "--include-industry",
    help="Industries to focus on (matches KG seed names)",
  ),
  llm_mock: bool = typer.Option(True, "--mock-llm/--real-llm",
                                 help="Use deterministic mock LLM for backtest"),
) -> None:
  """Rolling rebalance backtest using the full pipeline.

  Generates one portfolio per rebalance date, then chains them into a NAV curve.
  Outputs total / annual return, Sharpe, max drawdown, information ratio.
  """
  asyncio.run(_run_backtest(start, end, frequency, include_industry, llm_mock))


async def _run_backtest(
  start: str, end: str, frequency: str,
  include_industry: list[str] | None,
  llm_mock: bool,
) -> None:
  import os
  from datetime import datetime

  if llm_mock:
    os.environ["LLM_MOCK"] = "true"

  d_start = datetime.strptime(start, "%Y-%m-%d").date()
  d_end = datetime.strptime(end, "%Y-%m-%d").date()

  cfg = BacktestConfig(
    start=d_start, end=d_end, frequency=frequency,
    include_industries=tuple(include_industry or ()),
    enable_council=False, enable_stage0=False,
  )
  rebalances = cfg.rebalance_dates()
  console.print(
    f"[bold green]Backtest[/] {start} → {end}  "
    f"({frequency}, {len(rebalances)} rebalances)"
  )

  def _on_period(d, n_picks: int) -> None:
    console.print(f"  ▶ rebalance {d.isoformat()}")
    if n_picks > 0:
      console.print(f"    → {n_picks} picks")
    else:
      console.print("    → no picks at this date")

  try:
    run = await run_backtest(cfg, on_period=_on_period)
  except ValueError:
    console.print("[red]Backtest aborted — no portfolios generated[/]")
    return
  _render_backtest(run.result)


def _render_backtest(r) -> None:
  console.rule("[bold]📈 Backtest Result")
  t = Table(show_header=False)
  t.add_column("Metric"); t.add_column("Value", justify="right")
  t.add_row("Period", f"{r.start_date} → {r.end_date}")
  t.add_row("Total return", f"{r.total_return:+.2%}")
  t.add_row("Benchmark return", f"{r.benchmark_return:+.2%}")
  t.add_row("Annual return", f"{r.annual_return:+.2%}")
  t.add_row("Annual vol", f"{r.annual_vol:.2%}")
  t.add_row("Sharpe", f"{r.sharpe:.2f}")
  t.add_row("Max drawdown", f"{r.max_drawdown:.2%}")
  t.add_row("Information ratio", f"{r.information_ratio:.2f}")
  t.add_row("Hit rate vs bench", f"{r.hit_rate_vs_benchmark:.0%}")
  t.add_row("Avg turnover", f"{r.avg_turnover:.0%}")
  console.print(t)

  console.rule("Per-period returns")
  t = Table(show_header=True, header_style="bold cyan")
  t.add_column("Rebalance"); t.add_column("Return", justify="right")
  t.add_column("Turnover", justify="right"); t.add_column("Holdings", justify="right")
  for p in r.per_period_returns:
    t.add_row(p["rebalance_date"], f"{p['period_return']:+.2%}",
              f"{p['turnover']:.0%}", str(p['n_holdings']))
  console.print(t)


def _render_report(state: dict) -> None:
  console.rule("[bold]🛰️ Stage 0 — Emerging Industries (leading signals)")
  emerging = state.get("emerging_industries", [])
  if emerging:
    t = Table(show_header=True, header_style="bold magenta")
    t.add_column("行业"); t.add_column("共振分", justify="right")
    t.add_column("信号源"); t.add_column("置信度", justify="right")
    t.add_column("近期/中期/长期")
    for ei in emerging[:10]:
      sources = ",".join(f"{k}×{v}" for k, v in ei.signal_source_counts.items())
      horizons = f"{len(ei.near_term_signals)}/{len(ei.mid_term_signals)}/{len(ei.long_term_signals)}"
      t.add_row(ei.industry, f"{ei.resonance_score:.2f}", sources,
                f"{ei.confidence:.2f}", horizons)
    console.print(t)
  else:
    console.print("  (无新兴信号 — Stage 0 未启用或语料为空)")

  console.rule("[bold]📊 Stage 1 — Hot Industries (price/factor/LLM verified)")
  hot = state.get("hot_industries", [])
  if hot:
    for i, ind in enumerate(hot, 1):
      console.print(f"  {i}. {ind}")
  else:
    console.print("  (无热门行业)")

  console.rule("[bold]🔥 Top 10 Hot Stocks")
  stocks = state.get("hot_stocks", [])[:10]
  if stocks:
    t = Table(show_header=True, header_style="bold cyan")
    t.add_column("代码"); t.add_column("名称")
    t.add_column("行业(L2)"); t.add_column("Hot", justify="right")
    t.add_column("LLM", justify="right"); t.add_column("分歧", justify="right")
    t.add_column("Thesis")
    for s in stocks:
      llm = s.factor_breakdown.llm_score
      dis = s.factor_breakdown.disagreement
      thesis = (s.factor_breakdown.thesis or "")[:60]
      t.add_row(s.ts_code, s.name, s.industry_l2, f"{s.hot_score:.1f}",
                f"{llm:.1f}" if llm else "—", f"{dis:.2f}" if dis else "—", thesis)
    console.print(t)

  console.rule("[bold]🎯 Fused Industry Pool (input to Stage 2)")
  meta = state.get("industries_with_meta", [])
  if meta:
    t = Table(show_header=True, header_style="bold yellow")
    t.add_column("行业"); t.add_column("类型"); t.add_column("综合分", justify="right")
    t.add_column("最大权重", justify="right"); t.add_column("优先级"); t.add_column("逻辑")
    for m in meta:
      t.add_row(m.industry, m.type.value, f"{m.composite_score:.1f}",
                f"{m.max_weight:.0%}", m.priority, (m.thesis or "")[:50])
    console.print(t)

  console.rule("[bold]🏭 Stage 2 — Upstream Suppliers (per industry)")
  industry_upstream: dict = state.get("industry_upstream", {}) or {}
  if industry_upstream:
    for industry, cands in industry_upstream.items():
      if not cands:
        continue
      console.print(f"\n[bold green]▶ {industry}[/]  ({len(cands)} candidates)")
      t = Table(show_header=True, header_style="bold blue")
      t.add_column("代码"); t.add_column("名称")
      t.add_column("环节"); t.add_column("强度", justify="right")
      t.add_column("置信", justify="right")
      t.add_column("源")
      t.add_column("✓")
      for c in cands[:8]:
        segs = ",".join(s.segment_name for s in c.upstream_segments) or "-"
        srcs = ",".join(c.discovered_from)
        flags = ("F" if c.is_financial_verified else "") + ("D" if c.is_double_confirmed else "")
        t.add_row(c.ts_code, c.name, segs[:24],
                  f"{c.relation_strength:.2f}", f"{c.confidence:.2f}",
                  srcs[:30], flags or "-")
      console.print(t)
  else:
    upstream = state.get("upstream_candidates", []) or []
    if upstream:
      console.print(f"  ({len(upstream)} candidates, no per-industry breakdown)")
    else:
      console.print("  (Stage 2 produced no candidates — check fused industries)")

  _render_stage3(state)
  _render_stage4(state)


def _render_stage4(state: dict) -> None:
  picks: list = state.get("final_picks") or []
  portfolios: dict = state.get("portfolios") or {}

  if not picks:
    console.rule("[bold]🛡️ Stage 4 — Final Picks + Portfolio")
    console.print("  (Stage 4 produced no final picks — check red-line rules)")
    return

  console.rule("[bold]🛡️ Stage 4 — Final Picks (passed risk filter)")
  t = Table(show_header=True, header_style="bold red")
  t.add_column("#", justify="right")
  t.add_column("代码"); t.add_column("名称")
  t.add_column("下游"); t.add_column("综合分", justify="right")
  t.add_column("健康", justify="right"); t.add_column("Z", justify="right")
  t.add_column("F", justify="right"); t.add_column("PE分位", justify="right")
  t.add_column("Conf", justify="right"); t.add_column("Warn")
  for i, p in enumerate(picks[:20], 1):
    t.add_row(
      str(i), p.ts_code, p.name, p.downstream_industry,
      f"{p.composite_score:.1f}",
      f"{p.health_score:.1f}",
      f"{p.risk_flags.z_score:.2f}",
      str(p.risk_flags.f_score),
      f"{p.risk_flags.pe_percentile_5y:.0%}",
      f"{p.final_confidence:.2f}",
      str(len(p.risk_flags.warnings)),
    )
  console.print(t)

  # Investment theses
  written = [p for p in picks if p.investment_thesis][:5]
  if written:
    console.rule("[bold]📜 Investment Theses (top 5)")
    for p in written:
      console.print(f"\n[bold cyan]{p.name} ({p.ts_code})[/]")
      console.print(f"  逻辑: {p.investment_thesis[:200]}")
      if p.key_catalysts:
        console.print(f"  催化: {' | '.join(p.key_catalysts[:3])}")
      if p.key_risks:
        console.print(f"  风险: {' | '.join(p.key_risks[:2])}")

  # Portfolios
  for method, port in portfolios.items():
    console.rule(f"[bold]💼 Portfolio — {method}")
    console.print(
      f"  E[r]={port.expected_return:.2%}  E[σ]={port.expected_volatility:.2%}  "
      f"Sharpe={port.sharpe:.2f}  HHI={port.concentration_hhi:.3f}"
    )
    t = Table(show_header=True, header_style="bold cyan")
    t.add_column("代码"); t.add_column("名称")
    t.add_column("下游"); t.add_column("权重", justify="right")
    t.add_column("综合", justify="right")
    for p in port.picks[:10]:
      t.add_row(p.ts_code, p.name, p.downstream_industry,
                f"{p.target_weight:.2%}", f"{p.composite_score:.1f}")
    console.print(t)
    # Industry distribution
    dist = sorted(port.industry_distribution.items(), key=lambda x: -x[1])
    dist_str = " | ".join(f"{k}:{v:.1%}" for k, v in dist)
    console.print(f"  行业分布: {dist_str}")


def _render_stage3(state: dict) -> None:
  from growthstock.stages.stage3_scoring.ranker import top_global, top_per_industry

  scored: list = state.get("scored_upstreams") or []
  if not scored:
    console.rule("[bold]🏅 Stage 3 — Scored Upstreams")
    console.print("  (Stage 3 produced no scored candidates)")
    return

  console.rule("[bold]🏅 Stage 3 — Top Per Industry (4-factor scored)")
  per = top_per_industry(scored)
  for industry, items in per.items():
    if not items:
      continue
    console.print(f"\n[bold yellow]▶ {industry}[/]  profile={items[0].weight_profile}")
    t = Table(show_header=True, header_style="bold magenta")
    t.add_column("#", justify="right")
    t.add_column("代码"); t.add_column("名称")
    t.add_column("总分", justify="right")
    t.add_column("Exp", justify="right")
    t.add_column("Elas", justify="right")
    t.add_column("Moat", justify="right")
    t.add_column("Grow", justify="right")
    t.add_column("Conf", justify="right")
    t.add_column("逻辑")
    for s in items:
      t.add_row(
        str(s.rank_in_industry),
        s.ts_code, s.name,
        f"{s.total_score:.1f}",
        f"{s.exposure.score:.2f}",
        f"{s.elasticity.score:.2f}",
        f"{s.moat.score:.2f}",
        f"{s.growth.score:.2f}",
        f"{s.confidence:.2f}",
        (s.qualitative_moat or "")[:40],
      )
    console.print(t)

  console.rule("[bold]🌍 Stage 3 — Global Top 20")
  g = top_global(scored, n=20)
  t = Table(show_header=True, header_style="bold green")
  t.add_column("#", justify="right"); t.add_column("代码")
  t.add_column("名称"); t.add_column("下游行业")
  t.add_column("总分", justify="right"); t.add_column("Profile")
  t.add_column("Conf", justify="right")
  for s in g:
    t.add_row(
      str(s.rank_global), s.ts_code, s.name,
      s.downstream_industry, f"{s.total_score:.1f}",
      s.weight_profile, f"{s.confidence:.2f}",
    )
  console.print(t)


if __name__ == "__main__":
  app()
