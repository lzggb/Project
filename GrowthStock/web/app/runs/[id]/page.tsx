"use client";

import { useQuery } from "@tanstack/react-query";
import { useParams } from "next/navigation";
import { Card, CardTitle } from "@/components/Card";
import { EmergingIndustriesPanel } from "@/components/EmergingIndustriesPanel";
import { FinalPicksTable } from "@/components/FinalPicksTable";
import { HotIndustriesPanel } from "@/components/HotIndustriesPanel";
import { IndustryUpstreamPanel } from "@/components/IndustryUpstreamPanel";
import { PortfolioPanel } from "@/components/PortfolioPanel";
import { RunStream } from "@/components/RunStream";
import { RunSummary } from "@/components/RunSummary";
import { api } from "@/lib/api";

export default function RunPage() {
  const params = useParams<{ id: string }>();
  const runId = params.id;
  const { data: run, isLoading, error } = useQuery({
    queryKey: ["run", runId],
    queryFn: () => api.getRun(runId),
    refetchInterval: (q) => {
      const r = q.state.data;
      return r && (r.status === "running" || r.status === "queued") ? 1500 : 30000;
    },
  });

  if (isLoading) return <div className="text-zinc-500">Loading…</div>;
  if (error) return <div className="text-rose-400">Error: {(error as Error).message}</div>;
  if (!run) return null;

  const active = run.status === "running" || run.status === "queued";

  return (
    <div className="space-y-5">
      <RunSummary run={run} />

      {active ? (
        <Card>
          <CardTitle>Live Stream</CardTitle>
          <RunStream runId={runId} active={true} />
        </Card>
      ) : null}

      <EmergingIndustriesPanel items={run.emerging_industries || []} />

      <HotIndustriesPanel
        industries={run.hot_industries}
        meta={run.industries_with_meta}
      />

      <IndustryUpstreamPanel upstream={run.upstream_per_industry} />

      <FinalPicksTable picks={run.final_picks} />

      <PortfolioPanel portfolios={run.portfolios} />

      <Card>
        <CardTitle hint={`${run.messages.length} entries`}>Run Log</CardTitle>
        <div className="font-mono text-xs text-zinc-400 max-h-72 overflow-y-auto space-y-0.5">
          {run.messages.map((m, i) => (
            <div key={i}>{m}</div>
          ))}
        </div>
      </Card>
    </div>
  );
}
