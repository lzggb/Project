"""LLM-driven extraction of supply chain edges from fetched articles.

Reuses Stage 2 Path B prompt style but writes results directly to:
  - data/corpus/ingested_<industry>.jsonl  (research_report corpus)
  - KG store                                 (SupplyEdge per company)

Each company written carries source url + quote evidence so downstream stages
can show the rationale.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from growthstock.config import DATA_DIR
from growthstock.ingest.fetcher import RawArticle
from growthstock.kg import get_kg_store
from growthstock.kg.store import SupplyEdge
from growthstock.schemas import Evidence
from growthstock.tools.entity_resolver import Company, get_entity_resolver
from growthstock.tools.llm_provider import get_llm_provider
from growthstock.utils.logger import logger


CORPUS_DIR = DATA_DIR / "corpus"
INGESTED_FILE = CORPUS_DIR / "research_reports.jsonl"

EXTRACT_PROMPT = """⚠️ 严格时间约束: 假设当前日期 {as_of}, 不要使用未来信息。

【任务】从以下文章中抽取**A 股上市公司**与**{industry}**产业链的供应关系。

【文章】
URL: {url}
标题: {title}
发布日期: {pub_date}
正文:
{content}

【规则】
1. 只抽取**明确提及**的 A 股上市公司
2. 公司必须给出原文引用 evidence_quote (≤50 字, 必须是原文片段)
3. 严禁联想或补充背景知识
4. 若公司不在该产业链内, 跳过
5. relation_strength: 1.0 主营 / 0.7 重要 / 0.4 一般 / 0.2 边缘

【输出 JSON】
{{
  "upstream_segments": [
    {{
      "segment_name": "如 光芯片 / PCB / 电池",
      "description": "≤30字定位",
      "key_technologies": ["..."],
      "key_materials": ["..."],
      "key_companies": [
        {{
          "name": "公司原文名称",
          "evidence_quote": "≤50字原文片段",
          "relation_strength": 0.0-1.0,
          "business_exposure_hint": "主营|重要|部分|试产"
        }}
      ]
    }}
  ]
}}
"""


@dataclass
class IngestionResult:
  url: str
  industry: str
  segments_count: int = 0
  companies_count: int = 0
  written_edges: int = 0
  resolved: list[str] = None
  unresolved: list[str] = None
  error: str | None = None

  def __post_init__(self):
    if self.resolved is None:
      self.resolved = []
    if self.unresolved is None:
      self.unresolved = []


def _exposure_floor(hint: str | None) -> float:
  return {"主营": 0.85, "重要": 0.65, "部分": 0.40, "试产": 0.20}.get(
    (hint or "").strip(), 0.0,
  )


async def extract_and_write(
  article: RawArticle, industry: str, *, as_of: str | date | None = None,
  write_corpus: bool = True,
) -> IngestionResult:
  """Extract upstream edges and persist to KG. Optionally skip corpus append
  (use write_corpus=False when rebuilding KG from an existing corpus)."""
  as_of_str = str(as_of or date.today())
  prompt = EXTRACT_PROMPT.format(
    as_of=as_of_str, industry=industry,
    url=article.url, title=article.title,
    pub_date=article.publish_date.isoformat(),
    content=article.content[:6000],
  )
  try:
    data, _stats = await get_llm_provider().complete_json(
      system="你是顶级证券分析师, 严守原文引用纪律。",
      user=prompt,
      tier="sonnet",
      temperature=0.0,
    )
  except Exception as exc:
    logger.warning(f"LLM extract failed for {article.url}: {exc}")
    return IngestionResult(url=article.url, industry=industry, error=str(exc))

  segments = data.get("upstream_segments") or []
  if not segments:
    return IngestionResult(url=article.url, industry=industry)

  resolver = get_entity_resolver()
  await resolver.ensure_loaded()
  store = get_kg_store()

  result = IngestionResult(url=article.url, industry=industry,
                          segments_count=len(segments))
  for seg in segments:
    segment_name = (seg.get("segment_name") or "").strip() or "未分类环节"
    for c in seg.get("key_companies") or []:
      raw_name = (c.get("name") or "").strip()
      quote = (c.get("evidence_quote") or "").strip()
      if not raw_name or not quote:
        continue
      result.companies_count += 1
      company: Company | None = await resolver.resolve(raw_name)
      if company is None:
        result.unresolved.append(raw_name)
        continue
      result.resolved.append(company.ts_code)

      strength = max(
        float(c.get("relation_strength", 0.4) or 0.4),
        _exposure_floor(c.get("business_exposure_hint")),
      )
      strength = max(0.0, min(1.0, strength))
      edge = SupplyEdge(
        upstream_ts_code=company.ts_code,
        upstream_name=company.name,
        downstream_industry=industry,
        segment=segment_name,
        strength=strength,
        confidence=0.70,                      # default for fresh research
        valid_from=article.publish_date,
        valid_to=None,
        evidence=[Evidence(
          source_type="research_report",
          doc_id=article.url,
          quote=quote[:200],
          publish_date=article.publish_date,
          url=article.url,
          extracted_by="llm-sonnet",
        )],
        extraction_methods=["research_report"],
      )
      store.upsert_supply(edge)
      result.written_edges += 1

  if write_corpus:
    _append_corpus_row(article, industry, segments)
  logger.info(
    f"ingested {article.url[:60]}… → {result.written_edges} edges "
    f"({len(result.resolved)} resolved, {len(result.unresolved)} unresolved)"
  )
  return result


def _append_corpus_row(article: RawArticle, industry: str, segments: list) -> None:
  CORPUS_DIR.mkdir(parents=True, exist_ok=True)
  row = {
    "doc_id": article.url,
    "title": article.title,
    "content": article.content[:2000],
    "publish_date": article.publish_date.isoformat(),
    "source_type": "research_report",
    "ts_code": None,
    "industry": industry,
    "domain": article.domain,
    "ingested_segments": [s.get("segment_name") for s in segments],
  }
  with INGESTED_FILE.open("a", encoding="utf-8") as f:
    f.write(json.dumps(row, ensure_ascii=False) + "\n")


def list_ingested_urls() -> set[str]:
  """URLs already processed — used to skip duplicates."""
  if not INGESTED_FILE.exists():
    return set()
  out: set[str] = set()
  with INGESTED_FILE.open("r", encoding="utf-8") as f:
    for line in f:
      try:
        r = json.loads(line)
        if r.get("doc_id"):
          out.add(r["doc_id"])
      except json.JSONDecodeError:
        continue
  return out
