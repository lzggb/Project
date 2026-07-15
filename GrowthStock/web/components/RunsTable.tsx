"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { useState } from "react";
import { api } from "@/lib/api";
import { statusBadge } from "@/lib/utils";

export function RunsTable() {
  const queryClient = useQueryClient();
  const [pendingId, setPendingId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const { data, isLoading } = useQuery({
    queryKey: ["runs"],
    queryFn: () => api.listRuns(30),
    refetchInterval: (q) => {
      const rs = q.state.data;
      return rs && rs.some((r) => r.status === "running" || r.status === "queued") ? 2000 : 10000;
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (id: string) => api.deleteRun(id),
    onMutate: (id) => {
      setPendingId(id);
      setError(null);
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["runs"] });
    },
    onError: (err: unknown) => {
      setError(err instanceof Error ? err.message : "delete failed");
    },
    onSettled: () => setPendingId(null),
  });

  const handleDelete = (id: string) => {
    if (!confirm(`确定删除运行 ${id.slice(0, 16)}… 吗？此操作不可恢复。`)) return;
    deleteMutation.mutate(id);
  };

  if (isLoading) return <div className="text-zinc-500">Loading…</div>;
  if (!data || data.length === 0) {
    return <div className="text-zinc-500 text-sm">No runs yet. Launch one above.</div>;
  }

  return (
    <div className="overflow-x-auto rounded-lg border border-border">
      {error && (
        <div className="px-4 py-2 text-xs text-red-400 border-b border-border">
          删除失败: {error}
        </div>
      )}
      <table className="w-full text-sm">
        <thead className="bg-bg/60 text-zinc-400">
          <tr>
            <th className="text-left px-4 py-2.5">Run</th>
            <th className="text-left px-4 py-2.5">As-of</th>
            <th className="text-left px-4 py-2.5">Status</th>
            <th className="text-right px-4 py-2.5">Industries</th>
            <th className="text-right px-4 py-2.5">Upstream</th>
            <th className="text-right px-4 py-2.5">Picks</th>
            <th className="text-right px-4 py-2.5">Duration</th>
            <th className="text-right px-4 py-2.5">Started</th>
            <th className="text-right px-4 py-2.5">Actions</th>
          </tr>
        </thead>
        <tbody>
          {data.map((r) => (
            <tr key={r.run_id} className="border-t border-border hover:bg-bg/40">
              <td className="px-4 py-2 font-mono text-xs">
                <Link href={`/runs/${r.run_id}`} className="text-accent hover:underline">
                  {r.run_id.slice(0, 16)}…
                </Link>
              </td>
              <td className="px-4 py-2 font-mono">{r.as_of_date}</td>
              <td className="px-4 py-2"><span className={statusBadge(r.status)}>{r.status}</span></td>
              <td className="px-4 py-2 text-right">{r.n_hot_industries}</td>
              <td className="px-4 py-2 text-right">{r.n_upstream_candidates}</td>
              <td className="px-4 py-2 text-right text-accent">{r.n_final_picks}</td>
              <td className="px-4 py-2 text-right text-zinc-400">
                {r.duration_seconds ? `${r.duration_seconds.toFixed(1)}s` : "—"}
              </td>
              <td className="px-4 py-2 text-right text-zinc-500 text-xs">
                {new Date(r.created_at).toLocaleString("zh-CN")}
              </td>
              <td className="px-4 py-2 text-right">
                <button
                  type="button"
                  onClick={() => handleDelete(r.run_id)}
                  disabled={pendingId === r.run_id}
                  className="text-xs text-red-400 hover:text-red-300 disabled:opacity-40 disabled:cursor-not-allowed"
                  title="删除该运行（包含日志与结果）"
                >
                  {pendingId === r.run_id ? "删除中…" : "删除"}
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
