import clsx, { type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export const pct = (v: number, frac = 2) => `${(v * 100).toFixed(frac)}%`;
export const fmt = (v: number, frac = 2) => v.toFixed(frac);

export function statusColor(status: string) {
  return {
    queued: "text-zinc-400",
    running: "text-cyan-400",
    succeeded: "text-emerald-400",
    failed: "text-rose-500",
  }[status] || "text-zinc-300";
}

export function statusBadge(status: string) {
  const c = {
    queued: "bg-zinc-700/40 text-zinc-300",
    running: "bg-cyan-700/30 text-cyan-300",
    succeeded: "bg-emerald-700/30 text-emerald-300",
    failed: "bg-rose-700/30 text-rose-300",
  }[status] || "bg-zinc-700/40 text-zinc-300";
  return `inline-block rounded px-2 py-0.5 text-xs ${c}`;
}
