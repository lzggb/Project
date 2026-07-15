"use client";

import dynamic from "next/dynamic";
import { PortfolioResponse } from "@/lib/api";
import { Card, CardTitle } from "./Card";
import { pct } from "@/lib/utils";

const ReactECharts = dynamic(() => import("echarts-for-react"), { ssr: false });

export function PortfolioPanel({ portfolios }: { portfolios: Record<string, PortfolioResponse> }) {
  const methods = Object.keys(portfolios);
  if (methods.length === 0) {
    return <Card><CardTitle>Portfolios</CardTitle><div className="text-zinc-500 text-sm">none</div></Card>;
  }
  const blended = portfolios["black_litterman"] || portfolios[methods[0]];

  const industryDist = blended.industry_distribution;
  const pieOption = {
    backgroundColor: "transparent",
    tooltip: { trigger: "item" },
    legend: { textStyle: { color: "#a1a1aa" }, bottom: 0 },
    series: [{
      name: "Industry weight",
      type: "pie",
      radius: ["45%", "70%"],
      itemStyle: { borderColor: "#0a0a0a", borderWidth: 2 },
      label: { color: "#d4d4d8", formatter: "{b}\n{d}%" },
      data: Object.entries(industryDist).map(([name, value]) => ({ name, value })),
    }],
  };

  return (
    <Card>
      <CardTitle hint={`${methods.length} methods × ${blended.picks.length} picks`}>
        Portfolio · {blended.method}
      </CardTitle>

      <div className="grid grid-cols-4 gap-4 mb-4 text-sm">
        <Metric label="E[r]" value={pct(blended.expected_return)} positive={blended.expected_return > 0} />
        <Metric label="E[σ]" value={pct(blended.expected_volatility)} />
        <Metric label="Sharpe" value={blended.sharpe.toFixed(2)} positive={blended.sharpe > 0} />
        <Metric label="HHI" value={blended.hhi.toFixed(3)} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="bg-bg/60 rounded p-3">
          <ReactECharts option={pieOption} style={{ height: 280 }} />
        </div>

        <div className="bg-bg/60 rounded p-3 max-h-[300px] overflow-y-auto">
          <table className="w-full text-xs">
            <thead className="text-zinc-500">
              <tr>
                <th className="text-left py-1">Code</th>
                <th className="text-left">Name</th>
                <th className="text-left">下游</th>
                <th className="text-right">Weight</th>
                <th className="text-right">Score</th>
              </tr>
            </thead>
            <tbody>
              {blended.picks.map((p) => (
                <tr key={p.ts_code} className="border-t border-border/40">
                  <td className="py-1 font-mono">{p.ts_code}</td>
                  <td>{p.name}</td>
                  <td className="text-zinc-400">{p.downstream_industry}</td>
                  <td className="text-right text-accent">{pct(p.target_weight)}</td>
                  <td className="text-right">{p.composite_score.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Method comparison */}
      <div className="mt-4 flex gap-4 text-xs">
        {methods.map((m) => {
          const p = portfolios[m];
          return (
            <div key={m} className="bg-bg/60 rounded px-3 py-2 border border-border">
              <div className="text-zinc-500 uppercase">{m}</div>
              <div>E[r] <span className="text-zinc-200">{pct(p.expected_return)}</span></div>
              <div>Sharpe <span className="text-zinc-200">{p.sharpe.toFixed(2)}</span></div>
            </div>
          );
        })}
      </div>
    </Card>
  );
}

function Metric({ label, value, positive }: { label: string; value: string; positive?: boolean }) {
  return (
    <div className="bg-bg/60 rounded px-3 py-2 border border-border">
      <div className="text-zinc-500 text-xs">{label}</div>
      <div className={`text-lg font-mono ${positive ? "text-positive" : "text-zinc-100"}`}>{value}</div>
    </div>
  );
}
