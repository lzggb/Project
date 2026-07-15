"use client";

import { useState } from "react";
import { Card, CardTitle } from "./Card";
import { RationaleChips } from "./RationaleChips";
import { pct } from "@/lib/utils";

interface Pick {
  ts_code: string;
  name: string;
  downstream_industry: string;
  composite_score: number;
  health_score: number;
  target_weight: number;
  thesis?: string;
  catalysts?: string[];
  risks?: string[];
  total_score?: number;
}

export function FinalPicksTable({ picks }: { picks: Pick[] }) {
  const [expanded, setExpanded] = useState<string | null>(null);
  return (
    <Card>
      <CardTitle hint={`${picks.length} picks passed risk filter`}>
        Final Picks · 投资逻辑
      </CardTitle>
      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead className="text-zinc-500 uppercase">
            <tr className="border-b border-border">
              <th className="text-left py-2">#</th>
              <th className="text-left">Code</th>
              <th className="text-left">Name</th>
              <th className="text-left">下游</th>
              <th className="text-right">Composite</th>
              <th className="text-right">Health</th>
              <th className="text-right">Weight</th>
              <th className="text-left pl-3">理由</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            {picks.slice(0, 20).map((p, i) => {
              const key = p.ts_code;
              const open = expanded === key;
              return (
                <>
                  <tr key={key} className="border-b border-border/40 hover:bg-bg/40">
                    <td className="py-2 text-zinc-500">{i + 1}</td>
                    <td className="font-mono">{p.ts_code}</td>
                    <td>{p.name}</td>
                    <td className="text-zinc-400">{p.downstream_industry}</td>
                    <td className="text-right font-mono">{p.composite_score.toFixed(1)}</td>
                    <td className="text-right font-mono">{p.health_score.toFixed(1)}</td>
                    <td className="text-right text-accent">{pct(p.target_weight)}</td>
                    <td className="pl-3 text-zinc-400 text-[11px] max-w-[380px] truncate">
                      {p.thesis || "—"}
                    </td>
                    <td>
                      <button
                        type="button"
                        onClick={() => setExpanded(open ? null : key)}
                        className="text-[11px] text-accent hover:text-cyan-200"
                      >
                        {open ? "▲" : "▼"}
                      </button>
                    </td>
                  </tr>
                  {open ? (
                    <tr key={`${key}-detail`} className="bg-bg/40">
                      <td colSpan={9} className="px-3 py-2 border-b border-border/40">
                        {p.thesis ? (
                          <p className="text-xs text-zinc-300 leading-relaxed">{p.thesis}</p>
                        ) : null}
                        <RationaleChips drivers={p.catalysts} className="mt-2" />
                        {p.risks && p.risks.length > 0 ? (
                          <div className="mt-2">
                            <div className="text-[10px] uppercase text-rose-400 mb-1">风险</div>
                            <RationaleChips drivers={p.risks} />
                          </div>
                        ) : null}
                      </td>
                    </tr>
                  ) : null}
                </>
              );
            })}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
