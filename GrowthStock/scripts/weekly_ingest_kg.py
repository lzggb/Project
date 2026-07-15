#!/usr/bin/env python
"""Weekly KG incremental ingestion.

Picks industries to refresh, runs web search → fetch → LLM extract via the
existing `ingest_many` orchestrator, then snapshots the KG.

Selection strategy (by default, can be overridden):
  1. Top-N most-represented industries (by edge count) — they evolve fastest
  2. Industries with stale edges (no new evidence in the last N days)
  3. Optional --extra flags for ad-hoc additions (e.g. newly emerging themes)

Duplicate URLs are skipped automatically (list_ingested_urls in extractor).

Run weekly via cron (Sunday 02:00):
  0 2 * * 0  cd /path/to/GrowthStock && \
    ANTHROPIC_API_KEY=... ANTHROPIC_BASE_URL=... \
    uv run python scripts/weekly_ingest_kg.py >> data/logs/kg_weekly.log 2>&1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Avoid inheriting a shell ANTHROPIC_BASE_URL that points at a sub-proxy. The
# .env file (loaded by pydantic-settings) is the source of truth.
for key in ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
  if not os.environ.get(key, "").startswith(("https://api.aicodemirror.com", "sk-ant-")):
    os.environ.pop(key, None)


def _pick_industries_to_refresh(
  *,
  top_n_by_edges: int,
  stale_after_days: int,
  extras: list[str],
) -> list[str]:
  """Compose the refresh list: top-N by edge count + stale + extras (deduped)."""
  from growthstock.kg import get_kg_store

  kg = get_kg_store()
  edges = list(getattr(kg, "_edges", {}).values())   # noqa: SLF001
  if not edges:
    return list({*extras})

  counts: Counter[str] = Counter()
  latest_by_industry: dict[str, date] = {}
  for e in edges:
    counts[e.downstream_industry] += 1
    last = latest_by_industry.get(e.downstream_industry)
    if not last or (e.valid_from and e.valid_from > last):
      latest_by_industry[e.downstream_industry] = e.valid_from or date.today()

  top_industries = [name for name, _ in counts.most_common(top_n_by_edges)]

  cutoff = date.today() - timedelta(days=stale_after_days)
  stale = [name for name, ts in latest_by_industry.items() if ts < cutoff]

  combined: list[str] = []
  seen: set[str] = set()
  for name in extras + top_industries + stale:
    if name and name not in seen:
      seen.add(name)
      combined.append(name)
  return combined


async def _main(args: argparse.Namespace) -> None:
  from growthstock.config import DATA_DIR
  from growthstock.ingest.runner import ingest_many
  from growthstock.kg import get_kg_store

  industries = _pick_industries_to_refresh(
    top_n_by_edges=args.top_industries,
    stale_after_days=args.stale_after_days,
    extras=args.extra or [],
  )
  if args.limit:
    industries = industries[: args.limit]

  if not industries:
    print("no industries to refresh")
    return

  kg = get_kg_store()
  before_edges = len(kg)
  before_urls = _ingested_url_count()
  started_at = datetime.now()

  print(f"weekly ingest @ {started_at.isoformat()}")
  print(f"  industries ({len(industries)}): {industries}")
  print(f"  KG edges before: {before_edges}")
  print(f"  corpus URLs before: {before_urls}")

  stats_list = await ingest_many(
    industries,
    per_query=args.per_query,
    max_articles=args.max_articles,
    concurrency=args.concurrency,
    allow_any_domain=args.allow_any_domain,
    as_of=args.as_of,
  )

  total_searched = total_filtered = total_fetched = 0
  total_ingested = total_edges = 0
  for s in stats_list:
    total_searched += s.searched
    total_filtered += s.filtered
    total_fetched += s.fetched
    total_ingested += s.ingested
    total_edges += s.edges_written
    print(
      f"  [{s.industry}] searched={s.searched} filtered={s.filtered} "
      f"fetched={s.fetched} ingested={s.ingested} edges={s.edges_written}"
    )

  if args.persist:
    snap_path = DATA_DIR / "cache" / "kg_snapshot.pkl"
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    kg.snapshot(str(snap_path))
    print(f"\nsnapshot persisted: {snap_path}")

  after_edges = len(kg)
  after_urls = _ingested_url_count()
  elapsed = (datetime.now() - started_at).total_seconds()

  print("\nsummary:")
  print(f"  industries refreshed   : {len(industries)}")
  print(f"  search hits aggregated : {total_searched}")
  print(f"  after dedupe / domain  : {total_filtered}")
  print(f"  articles fetched       : {total_fetched}")
  print(f"  articles ingested      : {total_ingested}")
  print(f"  KG edges  before/after : {before_edges} → {after_edges} (+{after_edges - before_edges})")
  print(f"  corpus URLs before/after: {before_urls} → {after_urls} (+{after_urls - before_urls})")
  print(f"  elapsed: {elapsed:.1f}s")

  _append_run_log(
    started_at=started_at,
    industries=industries,
    total_searched=total_searched,
    total_filtered=total_filtered,
    total_fetched=total_fetched,
    total_ingested=total_ingested,
    edges_delta=after_edges - before_edges,
    urls_delta=after_urls - before_urls,
    elapsed=elapsed,
  )


def _ingested_url_count() -> int:
  from growthstock.ingest.extractor import list_ingested_urls
  return len(list_ingested_urls())


def _append_run_log(**fields) -> None:
  """Persist per-run summary for trend monitoring."""
  log_dir = ROOT / "data" / "logs"
  log_dir.mkdir(parents=True, exist_ok=True)
  log_file = log_dir / "kg_weekly_runs.jsonl"
  fields["started_at"] = fields["started_at"].isoformat()
  with log_file.open("a", encoding="utf-8") as f:
    f.write(json.dumps(fields, ensure_ascii=False, default=str) + "\n")


def _parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(description="Weekly KG incremental ingestion")
  p.add_argument("--top-industries", type=int, default=15,
                 help="Refresh top-N most-represented KG industries")
  p.add_argument("--stale-after-days", type=int, default=14,
                 help="Also refresh industries with no new edge in N days")
  p.add_argument("--extra", action="append", default=[],
                 help="Extra industry names to refresh (repeat flag for many)")
  p.add_argument("--limit", type=int, default=20,
                 help="Hard cap on industries refreshed this run")
  p.add_argument("--per-query", type=int, default=8)
  p.add_argument("--max-articles", type=int, default=4,
                 help="Articles to extract per industry (kept low to budget LLM cost)")
  p.add_argument("--concurrency", type=int, default=3)
  p.add_argument("--allow-any-domain", action="store_true",
                 help="Skip the publisher allowlist (use with care)")
  p.add_argument("--as-of", default=str(date.today()))
  p.add_argument("--persist", dest="persist", default=True,
                 action=argparse.BooleanOptionalAction,
                 help="Snapshot KG after ingest (use --no-persist to dry-run)")
  return p.parse_args()


if __name__ == "__main__":
  asyncio.run(_main(_parse_args()))
