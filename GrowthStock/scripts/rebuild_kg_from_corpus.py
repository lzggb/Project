#!/usr/bin/env python
"""Rebuild KG from already-ingested research reports JSONL.

Reads data/corpus/research_reports.jsonl, re-extracts each row through
extract_and_write — but because LLM cache (sqlite) holds the prior Sonnet
responses, this is effectively free and fast.

Use this after accidentally losing the snapshot, or to re-process content
with an updated extraction pipeline.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Clear shell env that might point at a stale proxy
for key in ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
  os.environ.pop(key, None)


async def main() -> None:
  from growthstock.config import DATA_DIR
  from growthstock.ingest.extractor import (
    INGESTED_FILE,
    extract_and_write,
  )
  from growthstock.ingest.fetcher import RawArticle
  from growthstock.kg import get_kg_store

  jsonl = INGESTED_FILE
  if not jsonl.exists():
    print(f"❌ {jsonl} not found"); return

  before = len(get_kg_store())
  print(f"Reading {jsonl}")
  rows: list[dict] = []
  with jsonl.open("r", encoding="utf-8") as f:
    for line in f:
      line = line.strip()
      if not line:
        continue
      try:
        rows.append(json.loads(line))
      except json.JSONDecodeError:
        continue
  print(f"  → {len(rows)} corpus rows")

  written_total = 0
  for i, r in enumerate(rows, 1):
    try:
      pub = date.fromisoformat(r["publish_date"])
    except Exception:
      pub = date.today()
    art = RawArticle(
      url=r.get("doc_id", ""),
      title=r.get("title", ""),
      content=r.get("content", ""),
      domain=r.get("domain") or "",
      publish_date=pub,
      fetched_at=datetime.utcnow(),
      length=len(r.get("content") or ""),
    )
    industry = r.get("industry") or ""
    if not industry or not art.content:
      continue
    res = await extract_and_write(art, industry, write_corpus=False)
    written_total += res.written_edges
    if i % 10 == 0:
      print(f"  [{i}/{len(rows)}] {industry}: +{res.written_edges} edges "
            f"(total {written_total})")

  after = len(get_kg_store())
  print(f"\n✓ KG: {before} → {after} edges (+{after - before})")
  snap = Path(DATA_DIR / "cache" / "kg_snapshot.pkl")
  snap.parent.mkdir(parents=True, exist_ok=True)
  get_kg_store().snapshot(str(snap))
  print(f"✓ Snapshot saved: {snap}")


if __name__ == "__main__":
  asyncio.run(main())
