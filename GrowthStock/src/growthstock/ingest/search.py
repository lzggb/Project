"""Search providers — pluggable, no API key required by default.

DuckDuckGoProvider parses the public HTML SERP (no key, low rate). For higher
volume use Tavily or Serper by configuring TAVILY_API_KEY / SERPER_API_KEY.
"""

from __future__ import annotations

import os
import re
import urllib.parse
from dataclasses import dataclass
from typing import Protocol

import httpx

from growthstock.utils.logger import logger
from growthstock.utils.rate_limiter import (
  default_headers,
  fetch_with_retry,
  with_rate_limit,
)


@dataclass
class SearchHit:
  url: str
  title: str
  snippet: str = ""
  domain: str = ""
  source: str = ""           # which provider returned it


class SearchProvider(Protocol):
  name: str
  async def search(self, query: str, *, max_results: int = 10) -> list[SearchHit]: ...


def _domain(url: str) -> str:
  try:
    return urllib.parse.urlparse(url).netloc
  except Exception:
    return ""


class DuckDuckGoProvider:
  """Parse https://html.duckduckgo.com/html/ — robust, no JS needed."""

  name = "duckduckgo"

  async def search(self, query: str, *, max_results: int = 10) -> list[SearchHit]:
    url = "https://html.duckduckgo.com/html/"
    resp = await fetch_with_retry(url, method="POST", data={"q": query}, max_retries=2)
    if resp is None or resp.status_code >= 400:
      return []
    return self._parse(resp.text, max_results)

  @staticmethod
  def _parse(html: str, limit: int) -> list[SearchHit]:
    out: list[SearchHit] = []
    # Each result is a div.result with anchor `result__a` and snippet `result__snippet`
    pattern = re.compile(
      r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)</a>'
      r'[\s\S]*?<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)</a>',
      re.IGNORECASE,
    )
    for m in pattern.finditer(html):
      raw_url, raw_title, raw_snippet = m.groups()
      # DDG wraps the real URL in /l/?uddg=...
      url = _unwrap_ddg(raw_url)
      title = _strip_html(raw_title).strip()
      snippet = _strip_html(raw_snippet).strip()
      if not url or not title:
        continue
      out.append(SearchHit(
        url=url, title=title[:200], snippet=snippet[:400],
        domain=_domain(url), source="duckduckgo",
      ))
      if len(out) >= limit:
        break
    return out


class BingProvider:
  """Parse https://www.bing.com/search — HTML scrape; backup provider."""

  name = "bing"

  async def search(self, query: str, *, max_results: int = 10) -> list[SearchHit]:
    # cn.bing.com + mkt=zh-CN: keeps Chinese queries intact (www.bing.com
    # may default to English locale and tokenize on the first character).
    params = {
      "q": query, "count": str(max_results),
      "setlang": "zh-CN", "mkt": "zh-CN",
    }
    resp = await fetch_with_retry(
      "https://cn.bing.com/search", params=params, max_retries=2,
    )
    if resp is None or resp.status_code >= 400:
      return []
    return self._parse(resp.text, max_results)

  @staticmethod
  def _parse(html: str, limit: int) -> list[SearchHit]:
    out: list[SearchHit] = []
    # Bing wraps each organic result in <li class="b_algo">
    item_pattern = re.compile(r'<li[^>]*class="[^"]*b_algo[^"]*"[\s\S]*?</li>', re.IGNORECASE)
    link_pattern = re.compile(
      r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>([\s\S]*?)</a>',
      re.IGNORECASE,
    )
    snippet_pattern = re.compile(r'<p[^>]*>([\s\S]*?)</p>', re.IGNORECASE)
    for item in item_pattern.findall(html):
      lm = link_pattern.search(item)
      if not lm:
        continue
      url, title = lm.group(1), _strip_html(lm.group(2)).strip()
      sm = snippet_pattern.search(item)
      snippet = _strip_html(sm.group(1)).strip() if sm else ""
      out.append(SearchHit(
        url=url, title=title[:200], snippet=snippet[:400],
        domain=_domain(url), source="bing",
      ))
      if len(out) >= limit:
        break
    return out


class BaiduProvider:
  """Parse https://www.baidu.com/s with redirect-target resolution.

  Baidu SERP wraps every link in /link?url=… that 302-redirects to the real
  target. We resolve those in parallel so SearchHit.url/domain are accurate.
  """

  name = "baidu"

  async def search(self, query: str, *, max_results: int = 10) -> list[SearchHit]:
    params = {"wd": query, "rn": str(max_results)}
    serp_url = "https://www.baidu.com/s"
    try:
      async with httpx.AsyncClient(
        timeout=20.0, headers=default_headers(), follow_redirects=False,
      ) as client:
        # Rate-limit the SERP request itself
        resp = await with_rate_limit(
          serp_url, lambda: client.get(serp_url, params=params),
        )
        if resp is None or resp.status_code >= 400:
          return []
        raw_hits = self._parse(resp.text, max_results)
        # Resolve baidu /link?url=… redirects with rate-limited concurrency
        import asyncio
        resolved = await asyncio.gather(
          *(self._resolve_real_url(client, h) for h in raw_hits),
          return_exceptions=False,
        )
        return [h for h in resolved if h is not None]
    except Exception as exc:
      logger.warning(f"baidu search failed: {exc}")
      return []

  @staticmethod
  async def _resolve_real_url(
    client: "httpx.AsyncClient", h: SearchHit,
  ) -> SearchHit | None:
    if "baidu.com/link?" not in h.url:
      return h
    try:
      r = await with_rate_limit(
        h.url, lambda: client.get(h.url, follow_redirects=False),
      )
      if r is None:
        return None
      target = r.headers.get("location")
      if target and target.startswith("http"):
        return SearchHit(
          url=target, title=h.title, snippet=h.snippet,
          domain=_domain(target), source="baidu",
        )
    except Exception:
      pass
    return None

  @staticmethod
  def _parse(html: str, limit: int) -> list[SearchHit]:
    out: list[SearchHit] = []
    fallback = re.compile(
      r'<h3[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>([\s\S]*?)</a>',
      re.IGNORECASE,
    )
    seen: set[str] = set()
    for m in fallback.finditer(html):
      raw_url, raw_title = m.group(1), m.group(2)
      url = raw_url if raw_url.startswith("http") else "https://www.baidu.com" + raw_url
      if url in seen:
        continue
      seen.add(url)
      title = _strip_html(raw_title).strip()
      if not url or not title:
        continue
      out.append(SearchHit(
        url=url, title=title[:200], snippet="",
        domain=_domain(url), source="baidu",
      ))
      if len(out) >= limit:
        break
    return out


class TavilyProvider:
  """Tavily.com — paid; quality JSON results when TAVILY_API_KEY is set."""

  name = "tavily"

  def __init__(self, api_key: str | None = None) -> None:
    self.api_key = api_key or os.environ.get("TAVILY_API_KEY", "")

  @property
  def ready(self) -> bool:
    return bool(self.api_key)

  async def search(self, query: str, *, max_results: int = 10) -> list[SearchHit]:
    if not self.ready:
      return []
    try:
      async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(
          "https://api.tavily.com/search",
          json={"api_key": self.api_key, "query": query,
                "search_depth": "basic", "max_results": max_results},
        )
        data = resp.json()
    except Exception as exc:
      logger.warning(f"tavily search failed: {exc}")
      return []
    return [
      SearchHit(
        url=r.get("url", ""), title=r.get("title", "")[:200],
        snippet=r.get("content", "")[:400],
        domain=_domain(r.get("url", "")), source="tavily",
      )
      for r in (data.get("results") or [])
    ]


def _strip_html(s: str) -> str:
  return re.sub(r"<[^>]+>", "", s)


def _unwrap_ddg(url: str) -> str:
  """DDG SERP wraps targets like //duckduckgo.com/l/?uddg=https%3A…"""
  m = re.search(r"uddg=([^&]+)", url)
  if not m:
    return url if url.startswith("http") else "https:" + url
  try:
    return urllib.parse.unquote(m.group(1))
  except Exception:
    return url


class CascadeProvider:
  """Try providers in order until one returns ≥1 hit.

  Default chain: Bing → Baidu → DuckDuckGo. (Bing is more reliable for
  Chinese queries than Baidu's HTML SERP which throttles aggressively.)
  Tavily is prepended when its API key is configured.
  """

  name = "cascade"

  def __init__(self, providers: list["SearchProvider"]) -> None:
    self._providers = providers

  async def search(self, query: str, *, max_results: int = 10) -> list[SearchHit]:
    for p in self._providers:
      try:
        hits = await p.search(query, max_results=max_results)
      except Exception as exc:
        logger.warning(f"cascade: {p.name} raised {exc}")
        continue
      if hits:
        if p.name != self._providers[0].name:
          logger.info(f"cascade: {p.name} returned {len(hits)} hits (after fallback)")
        return hits
    return []


def get_search_provider(name: str | None = None) -> SearchProvider:
  """Factory: cascade (default) | bing | baidu | duckduckgo | tavily.

  The cascade tries Bing → Baidu → DuckDuckGo so a single SERP block doesn't
  kill the ingest run. Override via GROWTHSTOCK_SEARCH env var when needed.
  """
  selected = (name or os.environ.get("GROWTHSTOCK_SEARCH", "cascade")).lower()
  if selected == "bing":
    return BingProvider()
  if selected == "baidu":
    return BaiduProvider()
  if selected == "duckduckgo":
    return DuckDuckGoProvider()
  if selected == "tavily":
    p = TavilyProvider()
    if p.ready:
      return p
    logger.info("Tavily key missing — falling back to cascade")
  chain: list[SearchProvider] = []
  tavily = TavilyProvider()
  if tavily.ready:
    chain.append(tavily)
  chain.extend([BingProvider(), BaiduProvider(), DuckDuckGoProvider()])
  return CascadeProvider(chain)
