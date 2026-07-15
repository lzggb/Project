"""Generate JSON + HTML reports from BacktestResult + Brinson attribution."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from growthstock.backtest.brinson import BrinsonResult
from growthstock.backtest.engine import BacktestResult


def _serialize_dates(obj: Any) -> Any:
  if isinstance(obj, dict):
    return {k: _serialize_dates(v) for k, v in obj.items()}
  if isinstance(obj, list):
    return [_serialize_dates(v) for v in obj]
  if isinstance(obj, tuple):
    return [_serialize_dates(v) for v in obj]
  if isinstance(obj, date):
    return obj.isoformat()
  if isinstance(obj, (np.floating, np.integer)):
    return float(obj)
  return obj


def result_to_dict(r: BacktestResult, brinson: BrinsonResult | None = None) -> dict:
  d = {
    "start_date": r.start_date.isoformat(),
    "end_date": r.end_date.isoformat(),
    "rebalance_dates": [d.isoformat() for d in r.rebalance_dates],
    "stats": {
      "total_return": r.total_return,
      "benchmark_return": r.benchmark_return,
      "annual_return": r.annual_return,
      "annual_vol": r.annual_vol,
      "sharpe": r.sharpe,
      "max_drawdown": r.max_drawdown,
      "information_ratio": r.information_ratio,
      "hit_rate": r.hit_rate_vs_benchmark,
      "avg_turnover": r.avg_turnover,
    },
    "nav": {
      "portfolio": [{"date": d.isoformat(), "value": v} for d, v in r.portfolio_nav],
      "benchmark": [{"date": d.isoformat(), "value": v} for d, v in r.benchmark_nav],
    },
    "per_period": r.per_period_returns,
  }
  if brinson is not None:
    d["brinson"] = {
      "total_active": brinson.total_active,
      "allocation": brinson.allocation,
      "selection": brinson.selection,
      "interaction": brinson.interaction,
      "by_industry": brinson.by_industry,
    }
  return _serialize_dates(d)


def save_json_report(r: BacktestResult, path: Path,
                     brinson: BrinsonResult | None = None) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("w", encoding="utf-8") as f:
    json.dump(result_to_dict(r, brinson), f, ensure_ascii=False, indent=2)


def render_html_report(
  r: BacktestResult, brinson: BrinsonResult | None, path: Path,
) -> None:
  """Single-file HTML with ECharts CDN — no build step needed."""
  path.parent.mkdir(parents=True, exist_ok=True)
  payload = result_to_dict(r, brinson)
  json_blob = json.dumps(payload, ensure_ascii=False)
  html = _HTML_TEMPLATE.replace("__DATA__", json_blob)
  path.write_text(html, encoding="utf-8")


_HTML_TEMPLATE = """<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8" />
<title>GrowthStock — Backtest Report</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js"></script>
<style>
  body { background:#0a0a0a;color:#e4e4e7;font:14px/1.5 -apple-system,BlinkMacSystemFont,sans-serif;margin:0;padding:24px;max-width:1200px;margin:0 auto;}
  h1,h2 { margin:24px 0 8px;letter-spacing:.02em; }
  .stats { display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0; }
  .stat { background:#141414;border:1px solid #262626;border-radius:8px;padding:10px 14px; }
  .stat .l { color:#71717a;font-size:11px;text-transform:uppercase; }
  .stat .v { font:600 22px/1.2 ui-monospace,monospace;margin-top:4px; }
  .pos { color:#10b981; } .neg { color:#ef4444; }
  table { width:100%;border-collapse:collapse;font-size:12px;margin-top:8px;}
  th,td { padding:6px 8px;border-bottom:1px solid #262626;text-align:right; }
  th:first-child,td:first-child { text-align:left; }
  #nav-chart,#brinson-chart { width:100%;height:380px;background:#141414;border:1px solid #262626;border-radius:8px;margin:8px 0; }
  .hint { color:#71717a;font-size:11px; }
</style></head>
<body>
<h1>📈 GrowthStock Backtest Report</h1>
<div class="hint" id="period"></div>
<div class="stats" id="stats"></div>

<h2>NAV vs Benchmark</h2>
<div id="nav-chart"></div>

<h2>Brinson Attribution</h2>
<div id="brinson-chart"></div>
<table id="brinson-table"></table>

<h2>Per-period returns</h2>
<table id="periods"></table>

<script>
const DATA = __DATA__;
document.getElementById('period').textContent =
  `${DATA.start_date} → ${DATA.end_date} · ${DATA.rebalance_dates.length} rebalances`;

const stats = DATA.stats;
const pct = (v, d=2) => (v*100).toFixed(d) + '%';
const f = (v) => v.toFixed(2);
const cells = [
  ['Total return', pct(stats.total_return), stats.total_return>0 ? 'pos' : 'neg'],
  ['Bench return', pct(stats.benchmark_return)],
  ['Annual return', pct(stats.annual_return), stats.annual_return>0 ? 'pos' : 'neg'],
  ['Annual vol', pct(stats.annual_vol)],
  ['Sharpe', f(stats.sharpe), stats.sharpe>1 ? 'pos' : ''],
  ['Max drawdown', pct(stats.max_drawdown), 'neg'],
  ['Info ratio', f(stats.information_ratio)],
  ['Hit rate', pct(stats.hit_rate, 0)],
];
document.getElementById('stats').innerHTML = cells.map(c =>
  `<div class="stat"><div class="l">${c[0]}</div><div class="v ${c[2]||''}">${c[1]}</div></div>`
).join('');

// NAV chart
const navChart = echarts.init(document.getElementById('nav-chart'));
const portDates = DATA.nav.portfolio.map(p => p.date);
const portVal = DATA.nav.portfolio.map(p => p.value);
const benchDict = Object.fromEntries(DATA.nav.benchmark.map(p => [p.date, p.value]));
const benchVal = portDates.map(d => benchDict[d] || null);
navChart.setOption({
  backgroundColor: 'transparent',
  legend: { textStyle:{color:'#a1a1aa'}, top:8 },
  tooltip: { trigger:'axis' },
  grid: { left:50, right:30, top:40, bottom:40 },
  xAxis: { type:'category', data:portDates, axisLine:{lineStyle:{color:'#404040'}}, axisLabel:{color:'#a1a1aa'} },
  yAxis: { type:'value', axisLine:{lineStyle:{color:'#404040'}}, axisLabel:{color:'#a1a1aa'} },
  series: [
    { name:'Portfolio', type:'line', data:portVal, showSymbol:false, lineStyle:{color:'#22d3ee',width:2} },
    { name:'Benchmark', type:'line', data:benchVal, showSymbol:false, lineStyle:{color:'#71717a',width:1.5,type:'dashed'} },
  ],
});

// Brinson
if (DATA.brinson) {
  const b = DATA.brinson;
  const inds = Object.keys(b.by_industry || {});
  const alloc = inds.map(i => (b.by_industry[i].allocation||0)*100);
  const sel = inds.map(i => (b.by_industry[i].selection||0)*100);
  const interact = inds.map(i => (b.by_industry[i].interaction||0)*100);
  const brinChart = echarts.init(document.getElementById('brinson-chart'));
  brinChart.setOption({
    backgroundColor:'transparent', tooltip:{trigger:'axis'},
    legend:{ textStyle:{color:'#a1a1aa'}, top:8 },
    grid: { left:60, right:30, top:40, bottom:60 },
    xAxis: { type:'category', data:inds, axisLine:{lineStyle:{color:'#404040'}}, axisLabel:{color:'#a1a1aa',rotate:30} },
    yAxis: { type:'value', axisLabel:{ color:'#a1a1aa', formatter:'{value}%' } },
    series: [
      { name:'Allocation', type:'bar', stack:'a', data:alloc, itemStyle:{color:'#22d3ee'} },
      { name:'Selection', type:'bar', stack:'a', data:sel, itemStyle:{color:'#10b981'} },
      { name:'Interaction', type:'bar', stack:'a', data:interact, itemStyle:{color:'#f59e0b'} },
    ],
  });
  const rows = inds.map(i => {
    const x = b.by_industry[i];
    return `<tr><td>${i}</td><td>${pct(x.wp)}</td><td>${pct(x.wb)}</td><td>${pct(x.rp)}</td><td>${pct(x.rb)}</td><td>${pct(x.allocation)}</td><td>${pct(x.selection)}</td><td>${pct(x.total)}</td></tr>`;
  }).join('');
  document.getElementById('brinson-table').innerHTML =
    `<thead><tr><th>行业</th><th>w_p</th><th>w_b</th><th>r_p</th><th>r_b</th><th>Alloc</th><th>Sel</th><th>Total</th></tr></thead>` +
    `<tbody>${rows}</tbody>`;
}

const perRows = DATA.per_period.map(p => {
  const cls = p.period_return>0?'pos':'neg';
  return `<tr><td>${p.rebalance_date}</td><td class="${cls}">${pct(p.period_return)}</td><td>${pct(p.turnover,0)}</td><td>${p.n_holdings}</td></tr>`;
}).join('');
document.getElementById('periods').innerHTML =
  `<thead><tr><th>Rebalance</th><th>Return</th><th>Turnover</th><th>Holdings</th></tr></thead><tbody>${perRows}</tbody>`;
</script>
</body></html>
"""
