"use client";

import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { Card, CardTitle } from "./Card";

export function CostCard() {
  const { data } = useQuery({
    queryKey: ["cost"],
    queryFn: () => api.cost(),
    refetchInterval: 15000,
  });

  if (!data) return null;
  const cache = data.cache as any;
  const tiers = cache?.by_tier || {};
  const tracingOn = (data as any).tracing?.enabled;
  const mode = (data as any).mode;

  return (
    <Card className="mt-4">
      <CardTitle hint={`mode: ${mode}`}>LLM / Tracing</CardTitle>
      <div className="grid grid-cols-4 gap-3 text-sm">
        <Stat label="Session $" value={`$${data.session_cost_usd.toFixed(4)}`} />
        <Stat label="Lifetime $"
              value={`$${((data as any).lifetime_cost_usd || 0).toFixed(4)}`} />
        <Stat label="Cache rows" value={(cache?.total_rows ?? 0).toString()} />
        <Stat label="LangSmith" value={tracingOn ? "🟢 on" : "○ off"}
              accent={tracingOn} />
      </div>
      {Object.keys(tiers).length > 0 && (
        <table className="w-full text-xs mt-3">
          <thead className="text-zinc-500"><tr>
            <th className="text-left py-1">Tier</th>
            <th className="text-right">Rows</th>
            <th className="text-right">In</th>
            <th className="text-right">Out</th>
            <th className="text-right">Cost</th>
          </tr></thead>
          <tbody>
            {Object.entries(tiers).map(([tier, t]: any) => (
              <tr key={tier} className="border-t border-border/30">
                <td className="py-1 text-zinc-300">{tier}</td>
                <td className="text-right">{t.n}</td>
                <td className="text-right text-zinc-400">{t.tokens_in}</td>
                <td className="text-right text-zinc-400">{t.tokens_out}</td>
                <td className="text-right font-mono">${(t.cost_usd || 0).toFixed(4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </Card>
  );
}

function Stat({ label, value, accent }: {
  label: string; value: string; accent?: boolean;
}) {
  return (
    <div className="bg-bg/60 rounded px-3 py-2 border border-border">
      <div className="text-zinc-500 text-xs uppercase">{label}</div>
      <div className={`text-base font-mono ${accent ? "text-accent" : "text-zinc-100"}`}>
        {value}
      </div>
    </div>
  );
}
