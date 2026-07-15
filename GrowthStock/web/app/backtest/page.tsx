"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import dynamic from "next/dynamic";
import { useState } from "react";
import { api, BacktestSummary } from "@/lib/api";
import { Card, CardTitle } from "@/components/Card";
import { pct } from "@/lib/utils";

const ReactECharts = dynamic(() => import("echarts-for-react"), { ssr: false });

const HIDDEN_INDUSTRIES = new Set([
  "元器件", "塑料", "超市连锁", "区域地产", "汽车整车",
]);
const FALLBACK_PRESETS = ["光模块", "电池", "储能", "人形机器人", "稀土永磁", "半导体"];

export default function BacktestPage() {
  const today = new Date().toISOString().slice(0, 10);
  const oneYearAgo = new Date(Date.now() - 365 * 24 * 3600 * 1000).toISOString().slice(0, 10);
  const [start, setStart] = useState(oneYearAgo);
  const [end, setEnd] = useState(today);
  const [freq, setFreq] = useState<"monthly" | "quarterly">("monthly");
  const [industries, setIndustries] = useState<string[]>(["光模块", "储能"]);
  const [showAll, setShowAll] = useState(false);

  const { data: kg } = useQuery({
    queryKey: ["kg-industries"],
    queryFn: () => api.kgIndustries(),
    staleTime: 5 * 60_000,
  });

  const allIndustries: string[] = kg
    ? Object.entries(kg.industries)
        .filter(([k, v]) => (v as number) >= 2 && !HIDDEN_INDUSTRIES.has(k))
        .sort((a, b) => (b[1] as number) - (a[1] as number))
        .map(([k]) => k)
    : FALLBACK_PRESETS;
  const visible = showAll ? allIndustries : allIndustries.slice(0, 12);

  const mut = useMutation({
    mutationFn: () => api.runBacktest({
      start, end, frequency: freq, include_industries: industries,
    }),
  });

  const toggle = (k: string) =>
    setIndustries(industries.includes(k) ? industries.filter(x => x !== k) : [...industries, k]);

  return (
    <div className="space-y-5">
      <Card>
        <CardTitle>Backtest</CardTitle>
        <div className="flex flex-wrap gap-4 items-end">
          <Field label="Start" value={start} onChange={setStart} />
          <Field label="End" value={end} onChange={setEnd} />
          <div>
            <label className="block text-xs text-zinc-500 mb-1">Frequency</label>
            <select
              value={freq}
              onChange={(e) => setFreq(e.target.value as any)}
              className="bg-bg border border-border rounded px-3 py-1.5 text-sm"
            >
              <option value="monthly">Monthly</option>
              <option value="quarterly">Quarterly</option>
            </select>
          </div>
        </div>

        <div className="mt-4">
          <div className="flex items-baseline justify-between mb-2">
            <span className="text-xs text-zinc-500">
              Force include industries — 已选 {industries.length}
              {kg ? ` · KG 共 ${allIndustries.length} 行业` : ""}
            </span>
            <button
              type="button"
              onClick={() => setShowAll(!showAll)}
              className="text-[11px] text-accent hover:text-cyan-200"
            >
              {showAll ? "收起 ▲" : `显示全部 (${allIndustries.length}) ▼`}
            </button>
          </div>
          <div className="flex flex-wrap gap-2">
            {visible.map((k) => {
              const count = kg?.industries[k];
              return (
                <button
                  key={k}
                  type="button"
                  onClick={() => toggle(k)}
                  title={count ? `${count} 条 KG 边` : undefined}
                  className={`px-2.5 py-1 rounded text-xs border flex items-center gap-1 ${
                    industries.includes(k)
                      ? "border-accent bg-accent/10 text-accent"
                      : "border-border text-zinc-400"
                  }`}
                >
                  <span>{k}</span>
                  {count ? <span className="text-[10px] opacity-60">·{count}</span> : null}
                </button>
              );
            })}
          </div>
        </div>

        <button
          disabled={mut.isPending}
          onClick={() => mut.mutate()}
          className="mt-5 px-5 py-2 bg-accent text-bg font-semibold rounded text-sm hover:bg-cyan-300 disabled:opacity-50"
        >
          {mut.isPending ? "Running…" : "▶ Run Backtest"}
        </button>
        {mut.error ? (
          <div className="mt-2 text-rose-400 text-xs">{(mut.error as Error).message}</div>
        ) : null}
      </Card>

      {mut.data ? <BacktestResult data={mut.data} /> : null}
    </div>
  );
}

function Field({ label, value, onChange }: { label: string; value: string; onChange: (v: string) => void }) {
  return (
    <div>
      <label className="block text-xs text-zinc-500 mb-1">{label}</label>
      <input
        type="date" value={value}
        onChange={(e) => onChange(e.target.value)}
        className="bg-bg border border-border rounded px-3 py-1.5 text-sm font-mono"
      />
    </div>
  );
}

function BacktestResult({ data }: { data: BacktestSummary }) {
  const ds = data.nav_curve.map((p) => p.date);
  const port = data.nav_curve.map((p) => p.port);
  const bench = data.nav_curve.map((p) => p.bench);

  const option = {
    backgroundColor: "transparent",
    tooltip: { trigger: "axis" },
    legend: { textStyle: { color: "#a1a1aa" } },
    grid: { left: 50, right: 30, top: 40, bottom: 40 },
    xAxis: { type: "category", data: ds, axisLine: { lineStyle: { color: "#404040" } } },
    yAxis: { type: "value", axisLine: { lineStyle: { color: "#404040" } } },
    series: [
      { name: "Portfolio", type: "line", data: port, showSymbol: false,
        lineStyle: { color: "#22d3ee", width: 2 } },
      { name: "Benchmark", type: "line", data: bench, showSymbol: false,
        lineStyle: { color: "#71717a", width: 1.5, type: "dashed" } },
    ],
  };

  return (
    <div className="space-y-5">
      <Card>
        <CardTitle hint={`${data.rebalance_count} rebalances`}>Performance</CardTitle>
        <div className="grid grid-cols-4 gap-3 text-sm mb-4">
          <Metric label="Total return" value={pct(data.total_return)}
                  positive={data.total_return > 0} />
          <Metric label="Bench return" value={pct(data.benchmark_return)} />
          <Metric label="Annual return" value={pct(data.annual_return)}
                  positive={data.annual_return > 0} />
          <Metric label="Annual vol" value={pct(data.annual_vol)} />
          <Metric label="Sharpe" value={data.sharpe.toFixed(2)}
                  positive={data.sharpe > 1} />
          <Metric label="Max drawdown" value={pct(data.max_drawdown)} negative />
          <Metric label="Info ratio" value={data.information_ratio.toFixed(2)} />
          <Metric label="Hit rate" value={pct(data.hit_rate, 0)} />
        </div>
        <ReactECharts option={option} style={{ height: 320 }} />
      </Card>

      <Card>
        <CardTitle hint={`${data.per_period.length} periods`}>Per-period</CardTitle>
        <table className="w-full text-xs">
          <thead className="text-zinc-500">
            <tr className="border-b border-border">
              <th className="text-left py-2">Rebalance</th>
              <th className="text-right">Return</th>
              <th className="text-right">Turnover</th>
              <th className="text-right">Holdings</th>
            </tr>
          </thead>
          <tbody>
            {data.per_period.map((p, i) => (
              <tr key={i} className="border-b border-border/40">
                <td className="py-1.5 font-mono">{p.rebalance_date}</td>
                <td className={`text-right font-mono ${p.period_return > 0 ? "text-positive" : "text-negative"}`}>
                  {pct(p.period_return)}
                </td>
                <td className="text-right text-zinc-400">{pct(p.turnover, 0)}</td>
                <td className="text-right text-zinc-400">{p.n_holdings}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
    </div>
  );
}

function Metric({ label, value, positive, negative }: {
  label: string; value: string; positive?: boolean; negative?: boolean;
}) {
  const cls = positive ? "text-positive" : negative ? "text-negative" : "text-zinc-100";
  return (
    <div className="bg-bg/60 rounded px-3 py-2 border border-border">
      <div className="text-zinc-500 text-xs uppercase">{label}</div>
      <div className={`text-lg font-mono ${cls}`}>{value}</div>
    </div>
  );
}
