"use client";

import { Card, CardTitle } from "./Card";
import { RationaleChips } from "./RationaleChips";

interface Emerging {
  industry: string;
  resonance_score: number;
  confidence: number;
  thesis?: string;
  near_term_count: number;
  mid_term_count: number;
  long_term_count: number;
  signal_source_counts: Record<string, number>;
  rationale?: string;
  rationale_drivers?: string[];
}

export function EmergingIndustriesPanel({ items }: { items: Emerging[] }) {
  if (!items || items.length === 0) return null;
  return (
    <Card>
      <CardTitle hint={`Stage 0 信号雷达`}>Emerging Industries · 领先信号</CardTitle>
      <div className="space-y-3">
        {items.map((ei) => (
          <div key={ei.industry} className="rounded border border-border bg-bg/40 p-3">
            <div className="flex flex-wrap items-baseline justify-between gap-2 mb-2">
              <div className="font-medium text-zinc-100">
                <span className="text-accent">●</span> {ei.industry}
              </div>
              <div className="text-[11px] text-zinc-500 font-mono">
                共振 {ei.resonance_score.toFixed(2)} · 置信 {(ei.confidence * 100).toFixed(0)}%
              </div>
            </div>
            <RationaleChips text={ei.rationale} drivers={ei.rationale_drivers} />
            {ei.thesis ? (
              <p className="mt-1.5 text-[11px] text-zinc-500 italic">{ei.thesis}</p>
            ) : null}
          </div>
        ))}
      </div>
    </Card>
  );
}
