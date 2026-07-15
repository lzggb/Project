# GrowthStock Web

Next.js 14 (App Router) + Tailwind + TanStack Query + ECharts.

## Setup

```bash
cd web
npm install     # or pnpm install / yarn

# Backend (separate terminal)
cd ..
.venv/bin/uvicorn growthstock.api.main:app --reload

# Web (this terminal)
npm run dev
```

Frontend at http://localhost:3000, API at http://127.0.0.1:8000.
`next.config.mjs` proxies `/api/v1/*` → `NEXT_PUBLIC_API_BASE` (default localhost:8000).

## Pages

- `/` Dashboard — list runs, launch new run with industry presets
- `/runs/[id]` Run detail — live SSE log, hot industries, upstream per industry, final picks, portfolio chart
- `/backtest` Backtest — start/end + monthly/quarterly, NAV vs benchmark, per-period table
