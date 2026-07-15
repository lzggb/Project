"use client";

import { useState } from "react";
import { Card, CardTitle } from "./Card";
import { RationaleChips } from "./RationaleChips";

interface UpstreamRow {
  ts_code: string;
  name: string;
  segments?: string[];
  relation_strength: number;
  confidence: number;
  discovered_from?: string[];
  is_financial_verified?: boolean;
  is_double_confirmed?: boolean;
  rationale?: string;
  rationale_drivers?: string[];
  evidence?: { source_type: string; quote: string; publish_date: string }[];
}

interface Props {
  upstream: Record<string, UpstreamRow[]>;
}

export function IndustryUpstreamPanel({ upstream }: Props) {
  const industries = Object.keys(upstream);
  const [active, setActive] = useState<string | null>(industries[0] || null);
  const [expanded, setExpanded] = useState<string | null>(null);

  if (industries.length === 0) {
    return (
      <Card>
        <CardTitle>Upstream</CardTitle>
        <div className="text-zinc-500 text-sm">none</div>
      </Card>
    );
  }

  const items = active ? upstream[active] || [] : [];
  return (
    <Card>
      <CardTitle hint={`${industries.length} industries`}>
        Stage 2 — Upstream Suppliers
      </CardTitle>
      <div className="flex flex-wrap gap-2 mb-3">
        {industries.map((k) => (
          <button
            key={k}
            type="button"
            onClick={() => { setActive(k); setExpanded(null); }}
            className={`px-2.5 py-1 rounded text-xs border ${
              active === k
                ? "border-accent bg-accent/10 text-accent"
                : "border-border text-zinc-400 hover:border-zinc-500"
            }`}
          >
            {k} <span className="text-zinc-500">({upstream[k].length})</span>
          </button>
        ))}
      </div>

      <table className="w-full text-xs">
        <thead className="text-zinc-500">
          <tr className="border-b border-border">
            <th className="text-left py-2">Code</th>
            <th className="text-left">Name</th>
            <th className="text-left">环节</th>
            <th className="text-right">Strength</th>
            <th className="text-right">Conf</th>
            <th className="text-center">F</th>
            <th className="text-center">D</th>
            <th className="text-left pl-3">Sources</th>
            <th></th>
          </tr>
        </thead>
        <tbody>
          {items.map((c, idx) => {
            const key = `${c.ts_code}-${idx}`;
            const open = expanded === key;
            return (
              <>
                <tr key={key} className="border-b border-border/40">
                  <td className="py-1.5 font-mono">{c.ts_code}</td>
                  <td>{c.name}</td>
                  <td className="text-zinc-400">{(c.segments || []).join(", ")}</td>
                  <td className="text-right font-mono">{c.relation_strength.toFixed(2)}</td>
                  <td className="text-right font-mono">{c.confidence.toFixed(2)}</td>
                  <td className="text-center text-positive">{c.is_financial_verified ? "✓" : ""}</td>
                  <td className="text-center text-accent">{c.is_double_confirmed ? "✓" : ""}</td>
                  <td className="pl-3 text-zinc-500 text-[11px]">{(c.discovered_from || []).join(", ")}</td>
                  <td>
                    <button
                      type="button"
                      onClick={() => setExpanded(open ? null : key)}
                      className="text-[11px] text-accent hover:text-cyan-200"
                    >
                      {open ? "收起 ▲" : "理由 ▼"}
                    </button>
                  </td>
                </tr>
                {open ? (
                  <tr key={`${key}-detail`} className="bg-bg/40">
                    <td colSpan={9} className="px-3 py-2 border-b border-border/40">
                      <RationaleChips
                        text={c.rationale}
                        drivers={c.rationale_drivers}
                      />
                      {c.evidence && c.evidence.length > 0 ? (
                        <details className="mt-2">
                          <summary className="text-[11px] text-zinc-500 cursor-pointer hover:text-zinc-300">
                            原文引用 ({c.evidence.length})
                          </summary>
                          <ul className="mt-2 space-y-1.5">
                            {c.evidence.slice(0, 5).map((e, i) => (
                              <li key={i} className="text-[11px] text-zinc-400">
                                <span className="text-zinc-500">[{e.source_type} | {e.publish_date}]</span>
                                <span className="ml-2">{e.quote}</span>
                              </li>
                            ))}
                          </ul>
                        </details>
                      ) : null}
                    </td>
                  </tr>
                ) : null}
              </>
            );
          })}
        </tbody>
      </table>
    </Card>
  );
}
