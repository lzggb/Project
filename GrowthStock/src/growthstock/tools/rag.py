"""Point-in-time RAG retriever — strict temporal filter to avoid look-ahead bias.

MVP keeps everything in-memory + local files. Production should plug in Milvus.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

from growthstock.config import DATA_DIR
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


CORPUS_PATH = DATA_DIR / "corpus"


@dataclass
class CorpusDoc:
  doc_id: str
  title: str
  content: str
  publish_date: date
  source_type: Literal[
    "research_report", "earnings_call", "announcement",
    "inquiry_letter", "litigation", "news", "policy",
  ]
  ts_code: str | None = None
  industry: str | None = None
  url: str | None = None
  # Extended metadata from ingest pipeline (optional)
  domain: str | None = None
  ingested_segments: list = field(default_factory=list)


@dataclass
class TemporalRAG:
  """Strict point-in-time RAG. publish_date <= as_of_date is enforced everywhere."""

  docs: list[CorpusDoc] = field(default_factory=list)
  _by_ts_code: dict[str, list[CorpusDoc]] = field(default_factory=dict)
  _by_industry: dict[str, list[CorpusDoc]] = field(default_factory=dict)
  _by_source: dict[str, list[CorpusDoc]] = field(default_factory=dict)

  @classmethod
  def from_local(cls, path: Path = CORPUS_PATH) -> "TemporalRAG":
    """Load JSONL corpus if exists, else empty corpus (MVP)."""
    rag = cls()
    if not path.exists():
      logger.info(f"corpus dir not found {path}; using empty RAG")
      return rag
    import dataclasses
    known_fields = {f.name for f in dataclasses.fields(CorpusDoc)}
    for fp in path.glob("*.jsonl"):
      with fp.open("r", encoding="utf-8") as f:
        for line in f:
          if not line.strip():
            continue
          try:
            d = json.loads(line)
            d["publish_date"] = to_date(d["publish_date"])
            # Drop any field the dataclass doesn't recognize (forward compat)
            clean = {k: v for k, v in d.items() if k in known_fields}
            rag.add(CorpusDoc(**clean))
          except Exception as exc:
            logger.debug(f"corpus row skipped {fp.name}: {exc}")
    return rag

  def add(self, doc: CorpusDoc) -> None:
    self.docs.append(doc)
    if doc.ts_code:
      self._by_ts_code.setdefault(doc.ts_code, []).append(doc)
    if doc.industry:
      self._by_industry.setdefault(doc.industry, []).append(doc)
    self._by_source.setdefault(doc.source_type, []).append(doc)

  async def retrieve(
    self,
    *,
    as_of: str | date,
    ts_code: str | None = None,
    industry: str | None = None,
    source_types: list[str] | None = None,
    query: str | None = None,
    top_k: int = 10,
  ) -> list[CorpusDoc]:
    """Filter by entity + time + source type. Keyword scan for ranking (BM25-lite).

    Strict rule: publish_date <= as_of (no look-ahead).
    """
    as_of_d = to_date(as_of)

    pool: list[CorpusDoc] = []
    if ts_code and ts_code in self._by_ts_code:
      pool.extend(self._by_ts_code[ts_code])
    elif industry and industry in self._by_industry:
      pool.extend(self._by_industry[industry])
    else:
      pool = list(self.docs)

    # Broaden: if industry filter yielded few docs, also include keyword-matched
    # docs from the full corpus so we don't starve LLM extraction.
    if industry and len(pool) < top_k:
      kw = industry.lower()
      for d in self.docs:
        if d in pool:
          continue
        text = (d.title + " " + d.content).lower()
        if kw and kw in text:
          pool.append(d)

    pool = [d for d in pool if d.publish_date <= as_of_d]
    if source_types:
      allowed = set(source_types)
      pool = [d for d in pool if d.source_type in allowed]

    if query:
      kws = [w.lower() for w in query.split() if w]
      def score(d: CorpusDoc) -> float:
        text = (d.title + " " + d.content).lower()
        hits = sum(text.count(k) for k in kws)
        # recency boost: 0~1
        days_ago = (as_of_d - d.publish_date).days
        recency = max(0.0, 1.0 - days_ago / 365.0)
        return hits + recency
      pool.sort(key=score, reverse=True)
    else:
      pool.sort(key=lambda d: d.publish_date, reverse=True)

    return pool[:top_k]

  def __len__(self) -> int:
    return len(self.docs)


_singleton: TemporalRAG | None = None


def get_rag() -> TemporalRAG:
  global _singleton
  if _singleton is None:
    _singleton = TemporalRAG.from_local()
  return _singleton


async def retrieve_context(
  *,
  as_of: str | date,
  ts_code: str | None = None,
  industry: str | None = None,
  source_types: list[str] | None = None,
  query: str | None = None,
  top_k: int = 10,
) -> str:
  """Concatenated text summary for prompt injection. Empty string when no hits."""
  docs = await get_rag().retrieve(
    as_of=as_of, ts_code=ts_code, industry=industry,
    source_types=source_types, query=query, top_k=top_k,
  )
  if not docs:
    return "(无可检索语料 — 请基于代码/财务因子做保守判断)"
  parts = [f"[{d.source_type} | {d.publish_date} | {d.title}]\n{d.content[:500]}" for d in docs]
  return "\n\n---\n\n".join(parts)
