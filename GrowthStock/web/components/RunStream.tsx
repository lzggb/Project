"use client";

import { useEffect, useRef, useState } from "react";
import { streamRun } from "@/lib/api";

export function RunStream({ runId, active }: { runId: string; active: boolean }) {
  const [lines, setLines] = useState<string[]>([]);
  const boxRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!active) return;
    const es = streamRun(runId, (m) => {
      setLines((prev) => [...prev, `[${m.seq}] ${m.message}`]);
    });
    return () => es.close();
  }, [runId, active]);

  useEffect(() => {
    if (boxRef.current) boxRef.current.scrollTop = boxRef.current.scrollHeight;
  }, [lines]);

  if (!active && lines.length === 0) return null;

  return (
    <div
      ref={boxRef}
      className="bg-bg border border-border rounded-md p-3 max-h-72 overflow-y-auto font-mono text-xs text-zinc-400 space-y-0.5"
    >
      {lines.length === 0 ? (
        <div className="text-zinc-600">waiting for messages…</div>
      ) : (
        lines.map((l, i) => <div key={i}>{l}</div>)
      )}
    </div>
  );
}
