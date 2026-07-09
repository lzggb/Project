"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { api, RunRequest, streamRun } from "@/lib/api";
import { Card, CardTitle } from "./Card";

// Single-edge SW-naming conflicts (no real upstream data) — hide from picker
const HIDDEN_INDUSTRIES = new Set([
  "元器件", "塑料", "超市连锁", "区域地产", "汽车整车",
]);

const FALLBACK_PRESETS = [
  "光模块", "电池", "储能", "人形机器人", "稀土永磁",
  "半导体", "CPO / 数据中心", "IGBT / 功率半导体",
];

export function NewRunForm() {
  const router = useRouter();
  const qc = useQueryClient();
  const today = new Date().toISOString().slice(0, 10);
  const [asOf, setAsOf] = useState(today);
  const [industries, setIndustries] = useState<string[]>(["光模块", "储能"]);
  const [council, setCouncil] = useState(false);
  const [stage0, setStage0] = useState(true);
  const [showAll, setShowAll] = useState(false);
  const [filter, setFilter] = useState("");
  const [refreshingRunId, setRefreshingRunId] = useState<string | null>(null);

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

  const filtered = filter
    ? allIndustries.filter((i) => i.toLowerCase().includes(filter.toLowerCase()))
    : allIndustries;
  const visible = showAll ? filtered : filtered.slice(0, 12);

  const mutation = useMutation({
    mutationFn: (req: RunRequest) => api.createRun(req),
    onSuccess: (handle) => {
      qc.invalidateQueries({ queryKey: ["runs"] });
      router.push(`/runs/${handle.run_id}`);
    },
  });

  // Lightweight refresh: run only Stage 0/2 to update the KG candidate pool
  // without triggering scoring / portfolio construction. Stays on this page.
  const refreshKg = useMutation({
    mutationFn: () =>
      api.createRun({
        as_of_date: asOf,
        force_include_industries: [],
        enable_council: false,
        enable_stage0: true,
        enable_stage2: true,
        enable_stage3: false,
        enable_stage4: false,
      }),
    onSuccess: (handle) => {
      setRefreshingRunId(handle.run_id);
      qc.invalidateQueries({ queryKey: ["runs"] });
    },
  });

  useEffect(() => {
    if (!refreshingRunId) return;
    let cancelled = false;

    const finish = () => {
      if (cancelled) return;
      qc.invalidateQueries({ queryKey: ["kg-industries"] });
      qc.invalidateQueries({ queryKey: ["runs"] });
      setRefreshingRunId(null);
    };

    // Primary path: SSE `done` event fires as soon as backend finishes.
    const es = streamRun(refreshingRunId, () => {}, finish);

    // Fallback: poll every 5s so we still recover if the SSE connection
    // dies (HMR remount, sleep/wake, proxy timeout, etc.).
    const poll = setInterval(async () => {
      try {
        const run = await api.getRun(refreshingRunId);
        if (run.status === "succeeded" || run.status === "failed") finish();
      } catch {
        /* ignore transient fetch errors — next tick will retry */
      }
    }, 5000);

    return () => {
      cancelled = true;
      es.close();
      clearInterval(poll);
    };
  }, [refreshingRunId, qc]);

  const toggle = (k: string) =>
    setIndustries(industries.includes(k)
      ? industries.filter((x) => x !== k)
      : [...industries, k]);

  return (
    <Card>
      <CardTitle hint={kg ? `KG: ${allIndustries.length} 行业可选 / ${kg.total_edges} 条边` : ""}>
        启动新 Run
      </CardTitle>
      <div className="flex flex-wrap gap-4 items-end">
        <div>
          <label className="block text-xs text-zinc-500 mb-1">As-of date</label>
          <input
            type="date"
            value={asOf}
            onChange={(e) => setAsOf(e.target.value)}
            className="bg-bg border border-border rounded px-3 py-1.5 text-sm font-mono"
          />
        </div>
        <label className="flex items-center gap-2 text-sm cursor-pointer">
          <input type="checkbox" checked={council} onChange={(e) => setCouncil(e.target.checked)} />
          LLM Council
        </label>
        <label className="flex items-center gap-2 text-sm cursor-pointer">
          <input type="checkbox" checked={stage0} onChange={(e) => setStage0(e.target.checked)} />
          Stage 0 雷达
        </label>
      </div>

      <div className="mt-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-2">
          <span className="text-xs text-zinc-500">
            Force include industries (KG seed) — 已选 {industries.length}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => refreshKg.mutate()}
              disabled={refreshKg.isPending || refreshingRunId !== null}
              title="跑一次 Stage 0/1/2 (~2-3 min)，刷新 KG 行业候选池"
              className="text-[11px] px-2 py-0.5 rounded border border-accent/40 text-accent hover:bg-accent/10 disabled:opacity-50"
            >
              {refreshingRunId
                ? "⏳ 更新中..."
                : refreshKg.isPending
                  ? "启动中..."
                  : "🔄 刷新候选池"}
            </button>
            <input
              type="text"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder="筛选..."
              className="bg-bg border border-border rounded px-2 py-0.5 text-xs w-32"
            />
            <button
              type="button"
              onClick={() => setShowAll(!showAll)}
              className="text-[11px] text-accent hover:text-cyan-200"
            >
              {showAll ? "收起 ▲" : `显示全部 (${allIndustries.length}) ▼`}
            </button>
          </div>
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
                    : "border-border text-zinc-400 hover:border-zinc-500"
                }`}
              >
                <span>{k}</span>
                {count ? (
                  <span className="text-[10px] opacity-60">·{count}</span>
                ) : null}
              </button>
            );
          })}
          {visible.length === 0 ? (
            <span className="text-xs text-zinc-500">无匹配行业</span>
          ) : null}
        </div>
      </div>

      <button
        type="button"
        disabled={mutation.isPending}
        onClick={() => mutation.mutate({
          as_of_date: asOf,
          force_include_industries: industries,
          enable_council: council,
          enable_stage0: stage0,
          enable_stage2: true,
          enable_stage3: true,
          enable_stage4: true,
        })}
        className="mt-5 px-5 py-2 bg-accent text-bg font-semibold rounded text-sm hover:bg-cyan-300 disabled:opacity-50"
      >
        {mutation.isPending ? "Launching..." : "▶ Launch Run"}
      </button>
      {mutation.error ? (
        <div className="mt-2 text-rose-400 text-xs">{(mutation.error as Error).message}</div>
      ) : null}
      {refreshKg.error ? (
        <div className="mt-2 text-rose-400 text-xs">
          刷新失败: {(refreshKg.error as Error).message}
        </div>
      ) : null}
      {refreshingRunId ? (
        <div className="mt-2 text-xs text-zinc-500">
          候选池更新中 ({refreshingRunId.slice(0, 8)}…) — 完成后自动刷新，无需等待
        </div>
      ) : null}
    </Card>
  );
}
