/** Typed client for the GrowthStock API. */

export type RunStatus = "queued" | "running" | "succeeded" | "failed";

export interface RunRequest {
  as_of_date: string;
  top_industry?: number;
  top_final?: number;
  enable_council?: boolean;
  enable_stage0?: boolean;
  enable_stage2?: boolean;
  enable_stage3?: boolean;
  enable_stage4?: boolean;
  exclude_industries?: string[];
  force_include_industries?: string[];
}

export interface RunHandle {
  run_id: string;
  status: RunStatus;
  created_at: string;
}

export interface RunSummary {
  run_id: string;
  status: RunStatus;
  as_of_date: string;
  created_at: string;
  updated_at: string;
  duration_seconds: number | null;
  error: string | null;
  message_count: number;
  n_hot_industries: number;
  n_upstream_candidates: number;
  n_scored_upstreams: number;
  n_final_picks: number;
}

export interface PickResponse {
  ts_code: string;
  name: string;
  downstream_industry: string;
  total_score: number;
  health_score: number;
  composite_score: number;
  target_weight: number;
  thesis: string;
  catalysts: string[];
  risks: string[];
}

export interface PortfolioResponse {
  method: string;
  expected_return: number;
  expected_volatility: number;
  sharpe: number;
  hhi: number;
  industry_distribution: Record<string, number>;
  picks: PickResponse[];
}

export interface IndustryMeta {
  industry: string;
  type: string;
  composite_score: number;
  max_weight: number;
  priority: string;
  thesis?: string;
}

export interface RunDetail {
  run_id: string;
  status: RunStatus;
  as_of_date: string;
  created_at: string;
  updated_at: string;
  duration_seconds: number | null;
  error: string | null;
  messages: string[];
  hot_industries: string[];
  emerging_industries: any[];
  hot_stocks: any[];
  industries_with_meta?: IndustryMeta[];
  upstream_per_industry: Record<string, any[]>;
  scored_upstreams: any[];
  final_picks: PickResponse[];
  portfolios: Record<string, PortfolioResponse>;
}

export interface BacktestRequest {
  start: string;
  end: string;
  frequency?: "monthly" | "quarterly";
  include_industries?: string[];
}

export interface BacktestSummary {
  start_date: string;
  end_date: string;
  total_return: number;
  benchmark_return: number;
  annual_return: number;
  annual_vol: number;
  sharpe: number;
  max_drawdown: number;
  information_ratio: number;
  hit_rate: number;
  avg_turnover: number;
  rebalance_count: number;
  nav_curve: { date: string; port: number; bench: number | null }[];
  per_period: any[];
}

const BASE = "/api/v1";

async function jsonFetch<T>(input: string, init?: RequestInit): Promise<T> {
  const res = await fetch(input, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`${res.status}: ${txt}`);
  }
  return (await res.json()) as T;
}

export const api = {
  listRuns: (limit = 50) => jsonFetch<RunSummary[]>(`${BASE}/runs?limit=${limit}`),
  getRun: (id: string) => jsonFetch<RunDetail>(`${BASE}/runs/${id}`),
  createRun: (req: RunRequest) =>
    jsonFetch<RunHandle>(`${BASE}/runs`, { method: "POST", body: JSON.stringify(req) }),
  deleteRun: (id: string) =>
    jsonFetch<{ run_id: string; deleted: boolean; cancelled: boolean }>(
      `${BASE}/runs/${id}`,
      { method: "DELETE" },
    ),
  runBacktest: (req: BacktestRequest) =>
    jsonFetch<BacktestSummary>(`${BASE}/backtest`, {
      method: "POST",
      body: JSON.stringify(req),
    }),
  kgIndustries: () => jsonFetch<{ total_edges: number; industries: Record<string, number> }>(
    `${BASE}/kg/industries`
  ),
  cost: () => jsonFetch<{ session_cost_usd: number; cache: any }>(`${BASE}/cost`),
};

export function streamRun(
  runId: string, onMsg: (msg: { seq: number; message: string; ts: string }) => void,
  onDone?: () => void,
): EventSource {
  const es = new EventSource(`${BASE}/runs/${runId}/stream`);
  es.onmessage = (e) => {
    try {
      onMsg(JSON.parse(e.data));
    } catch {}
  };
  es.addEventListener("done", () => { onDone?.(); es.close(); });
  es.addEventListener("timeout", () => { onDone?.(); es.close(); });
  return es;
}
