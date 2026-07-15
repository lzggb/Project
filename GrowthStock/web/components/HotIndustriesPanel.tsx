"use client";

import { Card, CardTitle } from "./Card";

interface Props {
  industries: string[];
  meta?: {
    industry: string;
    type: string;
    composite_score: number;
    max_weight: number;
    priority: string;
    thesis?: string;
  }[];
}

const TYPE_COLORS: Record<string, string> = {
  validated: "border-accent/40 text-accent bg-accent/10",
  double_confirmed: "border-emerald-500/40 text-emerald-300 bg-emerald-500/10",
  emerging: "border-amber-500/40 text-amber-300 bg-amber-500/10",
};

export function HotIndustriesPanel({ industries, meta }: Props) {
  if (industries.length === 0) return null;
  const metaByName: Record<string, any> = {};
  for (const m of meta || []) metaByName[m.industry] = m;
  return (
    <Card>
      <CardTitle hint="Stage 1 + Fusion 验证">Hot Industries</CardTitle>
      <div className="flex flex-wrap gap-2">
        {industries.map((i) => {
          const m = metaByName[i];
          const colors = m ? TYPE_COLORS[m.type] || TYPE_COLORS.validated : TYPE_COLORS.validated;
          return (
            <div key={i} className={`rounded border px-3 py-1.5 text-sm ${colors}`}>
              <div className="flex items-baseline gap-2">
                <span>{i}</span>
                {m ? (
                  <span className="text-[10px] opacity-70">
                    · {m.type} · max {(m.max_weight * 100).toFixed(0)}%
                  </span>
                ) : null}
              </div>
              {m?.thesis ? (
                <div className="mt-1 text-[10px] opacity-70 max-w-[260px]">
                  {m.thesis}
                </div>
              ) : null}
            </div>
          );
        })}
      </div>
    </Card>
  );
}
