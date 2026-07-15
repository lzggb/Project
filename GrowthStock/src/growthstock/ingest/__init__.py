"""Web-search-driven research report ingestion.

Pipeline:
  1. SearchProvider   — web search (DuckDuckGo HTML, Bing HTML, Tavily, Serper)
  2. Fetcher          — httpx GET with sane defaults + headers
  3. Extractor        — trafilatura (or fallback) for main-article text
  4. LLM extractor    — Claude turns prose → structured upstream graph
  5. KG writer        — append SupplyEdge + JSONL corpus row
"""

from growthstock.ingest.search import (
  SearchHit,
  SearchProvider,
  get_search_provider,
)
from growthstock.ingest.fetcher import RawArticle, fetch_article

__all__ = [
  "SearchProvider",
  "SearchHit",
  "get_search_provider",
  "RawArticle",
  "fetch_article",
]
