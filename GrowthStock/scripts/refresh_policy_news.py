#!/usr/bin/env python
"""Daily cron — pull cctv_news (新闻联播) and append to policy_live.jsonl.

Tushare cctv_news is rate-limited to 1 call/minute, so we can't fetch from
inside the pipeline. This script runs out-of-band (daily cron / manual).

Strategy:
  - On first run: backfill 60 days (sleeps 60s between calls, ~1 hour total)
  - On subsequent runs: only fetch days not yet cached (typically 1-2 calls)
  - Append-only — existing entries are preserved (dedup by date+title)

Cron suggestion (daily 07:30 local):
  30 7 * * *  cd /path/to/GrowthStock && \
    TUSHARE_TOKEN=... uv run python scripts/refresh_policy_news.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Strip inherited proxy env so Tushare auth doesn't leak through
for k in ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
  if not os.environ.get(k, "").startswith(("https://api.aicodemirror.com", "sk-ant-")):
    os.environ.pop(k, None)


def _existing_dates(cache_file: Path) -> set[str]:
  """Read all dates already present in the cache."""
  if not cache_file.exists():
    return set()
  seen: set[str] = set()
  with cache_file.open("r", encoding="utf-8") as f:
    for line in f:
      try:
        row = json.loads(line)
        d = row.get("publish_date")
        if d:
          seen.add(str(d)[:10])
      except json.JSONDecodeError:
        continue
  return seen


def _matches_policy_issuer(text: str) -> bool:
  from growthstock.stages.stage0_radar.radars.policy_radar import _POLICY_ISSUERS
  return any(k in text for k in _POLICY_ISSUERS)


def main(args: argparse.Namespace) -> None:
  from growthstock.config import DATA_DIR, get_settings
  import tushare as ts

  cache_file = DATA_DIR / "cache" / "policy_live.jsonl"
  cache_file.parent.mkdir(parents=True, exist_ok=True)

  ts.set_token(get_settings().tushare_token)
  pro = ts.pro_api()

  today = date.today() if args.as_of is None else date.fromisoformat(args.as_of)
  cutoff = today - timedelta(days=args.lookback_days)
  existing = _existing_dates(cache_file)
  print(f"cache currently covers {len(existing)} unique dates")

  # Build list of dates to fetch (newest-first so first run gets recent first)
  fetch_dates: list[date] = []
  cur = today
  while cur >= cutoff:
    if cur.strftime("%Y-%m-%d") not in existing:
      fetch_dates.append(cur)
    cur -= timedelta(days=1)

  if not fetch_dates:
    print("no new dates to fetch")
    return

  print(f"fetching {len(fetch_dates)} new dates "
        f"(will take ~{len(fetch_dates)} minutes due to 1/min rate limit)")

  appended = 0
  for i, d in enumerate(fetch_dates, 1):
    if i > 1:
      time.sleep(args.sleep_seconds)        # ≥60s to respect rate limit
    yyyymmdd = d.strftime("%Y%m%d")
    try:
      df = pro.cctv_news(date=yyyymmdd)
    except Exception as exc:
      print(f"  [{i}/{len(fetch_dates)}] {yyyymmdd}: ERROR {exc}")
      continue
    if df is None or df.empty:
      print(f"  [{i}/{len(fetch_dates)}] {yyyymmdd}: empty")
      continue

    kept = 0
    with cache_file.open("a", encoding="utf-8") as f:
      for row in df.to_dict(orient="records"):
        title = (row.get("title") or "").strip()
        content = (row.get("content") or "").strip()
        if not title:
          continue
        if not _matches_policy_issuer(title + content):
          continue
        rec = {
          "source": "新闻联播",
          "title": title[:200],
          "content": content[:1800],
          "url": None,
          "publish_date": d.isoformat(),
        }
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        kept += 1
        appended += 1
    print(f"  [{i}/{len(fetch_dates)}] {yyyymmdd}: {len(df)} items, {kept} policy-flagged")

  print(f"\ntotal new policy items appended: {appended}")


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--lookback-days", type=int, default=60)
  p.add_argument("--sleep-seconds", type=int, default=62,
                 help="Sleep between cctv_news calls (rate limit is 1/min)")
  p.add_argument("--as-of", default=None,
                 help="ISO date; defaults to today")
  main(p.parse_args())
