"""Top-level orchestrator: per-industry search → fetch → extract → KG/corpus."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import date

from growthstock.ingest.extractor import (
  IngestionResult,
  extract_and_write,
  list_ingested_urls,
)
from growthstock.ingest.fetcher import RawArticle, domain_allowed, fetch_article
from growthstock.ingest.search import SearchHit, get_search_provider
from growthstock.utils.logger import logger


QUERY_TEMPLATES = [
  "{industry} 产业链 深度研报",
  "{industry} 上游 供应商 上市公司",
  "{industry} 核心环节 受益股",
]


def _industry_keyword_variants(industry: str) -> list[str]:
  """Split compound industry names like '国产GPU / 算力芯片' into match tokens.

  Each segment with len ≥ 2 is kept; very short tokens drop out to avoid false
  positives (e.g. an "AI" substring matching every article). The original name
  is always included as the strongest match.
  """
  out: list[str] = [industry]
  parts = [p.strip() for p in industry.replace("/", " ").replace("、", " ").split()]
  for p in parts:
    if len(p) >= 2 and p not in out:
      out.append(p)
  return out


@dataclass
class IndustryRunStats:
  industry: str
  searched: int = 0
  filtered: int = 0
  fetched: int = 0
  ingested: int = 0
  edges_written: int = 0
  results: list[IngestionResult] = field(default_factory=list)
  errors: list[str] = field(default_factory=list)


async def _search_all(industry: str, per_query: int) -> list[SearchHit]:
  provider = get_search_provider()
  out: list[SearchHit] = []
  seen: set[str] = set()
  for tmpl in QUERY_TEMPLATES:
    q = tmpl.format(industry=industry)
    hits = await provider.search(q, max_results=per_query)
    for h in hits:
      if h.url in seen:
        continue
      seen.add(h.url)
      out.append(h)
  return out


async def ingest_industry(
  industry: str,
  *,
  per_query: int = 8,
  max_articles: int = 6,
  allow_any_domain: bool = False,
  as_of: str | date | None = None,
  concurrency: int = 4,
) -> IndustryRunStats:
  """Search → fetch → extract for one industry. Returns stats."""
  stats = IndustryRunStats(industry=industry)
  hits = await _search_all(industry, per_query)
  stats.searched = len(hits)

  already = list_ingested_urls()
  filtered = []
  for h in hits:
    if h.url in already:
      continue
    if not allow_any_domain and not domain_allowed(h.url):
      continue
    filtered.append(h)
  stats.filtered = len(filtered)
  if not filtered:
    logger.info(f"[ingest] {industry}: no new domain-allowed hits")
    return stats

  sem = asyncio.Semaphore(concurrency)

  # Compound industry names (e.g. "国产GPU / 算力芯片") rarely appear verbatim
  # in articles. Split on `/` / spaces to derive core keyword variants so the
  # filter accepts any substring match.
  industry_keywords = _industry_keyword_variants(industry)

  async def _process(hit: SearchHit) -> RawArticle | None:
    async with sem:
      art = await fetch_article(hit.url)
      if art is None:
        return None
      stats.fetched += 1
      # bias: keep articles that mention any keyword variant, a hint match,
      # or any A-share ticker (LLM is the final relevance gate)
      blob = art.content + " " + art.title
      if (
        not any(kw in blob for kw in industry_keywords)
        and not art.hint_keywords
      ):
        return None
      try:
        res = await extract_and_write(art, industry, as_of=as_of)
        stats.results.append(res)
        if res.written_edges:
          stats.ingested += 1
          stats.edges_written += res.written_edges
        if res.error:
          stats.errors.append(res.error)
        return art
      except Exception as exc:
        logger.warning(f"extract crashed for {hit.url}: {exc}")
        stats.errors.append(str(exc))
        return art

  picked = filtered[:max_articles]
  await asyncio.gather(*(_process(h) for h in picked))
  logger.info(
    f"[ingest] {industry}: searched={stats.searched} filtered={stats.filtered} "
    f"fetched={stats.fetched} ingested={stats.ingested} edges={stats.edges_written}"
  )
  return stats


async def ingest_many(
  industries: list[str], **kwargs,
) -> list[IndustryRunStats]:
  return await asyncio.gather(
    *(ingest_industry(ind, **kwargs) for ind in industries),
    return_exceptions=False,
  )
