"""HTTP fetcher + trafilatura-based content extraction.

Hard cap on page size; sanitizes obvious junk; emits a normalized RawArticle.
Domain filtering picks only finance/research sources to keep noise down.
"""

from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass, field
from datetime import date, datetime

import httpx

from growthstock.utils.logger import logger
from growthstock.utils.rate_limiter import default_headers, fetch_with_retry


_MAX_PAGE_BYTES = 800_000

_RESEARCH_DOMAINS_ALLOW = {
  # 财经媒体
  "xueqiu.com", "eastmoney.com", "10jqka.com.cn", "cninfo.com.cn",
  "sina.com.cn", "finance.sina.com.cn", "hexun.com", "jrj.com.cn",
  "stcn.com", "yicai.com", "21jingji.com", "stockstar.com",
  "cls.cn", "ce.cn", "caixin.com", "wallstreetcn.com", "163.com",
  # 研报/数据
  "cnstock.com", "ce.cn", "p5w.net", "ifind.com.cn", "tushare.pro",
  "tonghuashun.com", "p2eye.com", "research.cicc.com",
  # 智库 / 行业网站
  "iresearch.com.cn", "ccidcom.com", "miit.gov.cn", "ndrc.gov.cn",
  "yzcc.com", "ndchen.com",
}

# UA / headers come from rate_limiter.default_headers() — rotated per call.


@dataclass
class RawArticle:
  url: str
  title: str
  content: str
  domain: str
  publish_date: date
  fetched_at: datetime
  source_type: str = "research_report"
  length: int = 0
  hint_keywords: list[str] = field(default_factory=list)


def _domain(url: str) -> str:
  try:
    return urllib.parse.urlparse(url).netloc.lower().lstrip("www.")
  except Exception:
    return ""


def domain_allowed(url: str, allow: set[str] | None = None) -> bool:
  d = _domain(url)
  allow = allow or _RESEARCH_DOMAINS_ALLOW
  return any(d == a or d.endswith("." + a) for a in allow)


def _extract_with_trafilatura(html: str, url: str) -> tuple[str, str, str | None]:
  """Returns (title, body_text, iso_date)."""
  try:
    import trafilatura

    result = trafilatura.extract(
      html, url=url, include_comments=False, include_tables=True,
      output_format="json", with_metadata=True,
    )
    if not result:
      return "", "", None
    import json
    data = json.loads(result)
    return (
      str(data.get("title") or "")[:300],
      str(data.get("text") or "")[:8000],
      data.get("date"),
    )
  except Exception as exc:
    logger.debug(f"trafilatura failed for {url}: {exc}")
    return "", "", None


def _simple_extract(html: str) -> tuple[str, str]:
  """Heuristic fallback when trafilatura returns nothing."""
  title_m = re.search(r"<title[^>]*>([\s\S]*?)</title>", html, re.IGNORECASE)
  title = re.sub(r"\s+", " ", title_m.group(1)).strip() if title_m else ""
  body = re.sub(r"<script[\s\S]*?</script>", " ", html, flags=re.IGNORECASE)
  body = re.sub(r"<style[\s\S]*?</style>", " ", body, flags=re.IGNORECASE)
  body = re.sub(r"<[^>]+>", " ", body)
  body = re.sub(r"\s+", " ", body).strip()
  return title[:300], body[:8000]


_TICKER_HINT_RE = re.compile(r"([036]\d{5}\.(?:SH|SZ|BJ))")
_INDUSTRY_HINTS = re.compile(
  "(光模块|电池|储能|半导体|稀土|人形机器人|CPO|风电|光伏|"
  "IGBT|SiC|CXO|创新药|脑机接口|低空经济|医美|宠物|"
  "化工新材料|PCB|连接器|轨道交通|特高压|AIoT|"
  "传感器|激光设备|3D打印|半导体封测|卫星互联网|"
  "钠离子电池|固态电池|算力)",
)


async def fetch_article(url: str, *, timeout: float = 20.0) -> RawArticle | None:
  """Single-URL fetch + extract. Returns None on permanent failure.

  Routes through the per-domain RateLimiter so search/article fetches don't
  hammer one host. UA rotated automatically.
  """
  domain = _domain(url)
  resp = await fetch_with_retry(url, timeout=timeout, max_retries=3)
  if resp is None:
    return None
  if resp.status_code >= 400:
    logger.debug(f"fetch {resp.status_code} for {url}")
    return None
  if len(resp.content) > _MAX_PAGE_BYTES:
    return None
  try:
    html = resp.text
  except Exception:
    return None

  title, content, iso = _extract_with_trafilatura(html, url)
  if not content or len(content) < 200:
    title2, content2 = _simple_extract(html)
    title, content = title or title2, content2

  if not content or len(content) < 200:
    return None

  pub = _parse_iso_date(iso) or date.today()
  return RawArticle(
    url=url, title=title or domain, content=content,
    domain=domain, publish_date=pub,
    fetched_at=datetime.utcnow(),
    length=len(content),
    hint_keywords=sorted(set(_INDUSTRY_HINTS.findall(content))),
  )


def _parse_iso_date(s: str | None) -> date | None:
  if not s:
    return None
  for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ"):
    try:
      return datetime.strptime(s[:len(fmt)], fmt).date()
    except ValueError:
      continue
  return None
