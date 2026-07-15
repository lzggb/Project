"use client";

import { RunDetail } from "@/lib/api";
import { Card } from "./Card";
import { statusBadge } from "@/lib/utils";

export function RunSummary({ run }: { run: RunDetail }) {
  return (
    <Card>
      <div className="flex flex-wrap items-baseline gap-4 mb-3">
        <h1 className="text-lg font-mono">{run.run_id}</h1>
        <span className={statusBadge(run.status)}>{run.status}</span>
        <span className="text-xs text-zinc-500">
          as_of <span className="font-mono text-zinc-300">{run.as_of_date}</span>
        </span>
        {run.duration_seconds ? (
          <span className="text-xs text-zinc-500">
            ⏱ {run.duration_seconds.toFixed(1)}s
          </span>
        ) : null}
      </div>
      <div className="grid grid-cols-4 gap-3 text-sm">
        <Stat label="Hot industries" value={run.hot_industries.length} />
        <Stat label="Emerging" value={run.emerging_industries.length} />
        <Stat label="Upstream candidates"
              value={Object.values(run.upstream_per_industry).reduce(
                (s, v) => s + v.length, 0)} />
        <Stat label="Final picks" value={run.final_picks.length} accent />
      </div>
      {run.error ? (
        <div className="mt-3 px-3 py-2 rounded bg-rose-700/20 border border-rose-700/40 text-rose-300 text-xs">
          {run.error}
        </div>
      ) : null}
    </Card>
  );
}

function Stat({ label, value, accent }: { label: string; value: number; accent?: boolean }) {
  return (
    <div className="bg-bg/60 rounded px-3 py-2 border border-border">
      <div className="text-zinc-500 text-xs uppercase tracking-wider">{label}</div>
      <div className={`text-xl font-mono ${accent ? "text-accent" : "text-zinc-100"}`}>{value}</div>
    </div>
  );
}
