"""Per-domain rate limiting + retry/backoff + UA rotation.

Why this exists:
- Baidu/Bing/DDG fingerprint scrapers; without delays + UA rotation they 429.
- Concurrent ingest jobs would otherwise hammer the same domain.
- 429/503 deserves exponential backoff, not immediate failure.

Usage:
  client = await rate_limited_client(url, jitter=True)
  resp = await client.get(url)
  # OR:
  resp = await fetch_with_retry(url)
"""

from __future__ import annotations

import asyncio
import random
import urllib.parse
from collections import defaultdict
from dataclasses import dataclass
from typing import Awaitable, Callable

import httpx

from growthstock.utils.logger import logger


# Per-domain config: (min_delay_seconds, max_concurrent_in_flight)
_DOMAIN_CONFIG: dict[str, tuple[float, int]] = {
  # Search engines — strict
  "baidu.com": (1.5, 1),
  "bing.com": (1.5, 1),
  "cn.bing.com": (1.5, 1),
  "duckduckgo.com": (2.0, 1),
  "html.duckduckgo.com": (2.0, 1),
  # Financial media — gentler
  "eastmoney.com": (0.8, 2),
  "xueqiu.com": (1.0, 2),
  "sina.com.cn": (0.6, 3),
  "finance.sina.com.cn": (0.6, 3),
  "10jqka.com.cn": (0.8, 2),
  "cls.cn": (1.0, 2),
  "caixin.com": (1.0, 2),
  # Default for unlisted
  "_default": (0.4, 4),
}


# Pool of plausible UAs rotated per request — keeps fingerprint diverse.
_USER_AGENTS: tuple[str, ...] = (
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.6 Safari/605.1.15",
  "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0 Safari/537.36",
  "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:123.0) Gecko/20100101 Firefox/123.0",
  "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0 Safari/537.36",
  "Mozilla/5.0 (iPhone; CPU iPhone OS 16_6 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.6 Mobile/15E148 Safari/604.1",
)


def random_user_agent() -> str:
  return random.choice(_USER_AGENTS)


def default_headers(*, override_ua: str | None = None) -> dict[str, str]:
  return {
    "User-Agent": override_ua or random_user_agent(),
    "Accept": (
      "text/html,application/xhtml+xml,application/xml;q=0.9,"
      "image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.5",
    "Accept-Encoding": "gzip, deflate",
    "Cache-Control": "no-cache",
  }


def _normalize_domain(url: str) -> str:
  try:
    netloc = urllib.parse.urlparse(url).netloc.lower()
    return netloc.removeprefix("www.")
  except Exception:
    return ""


def _domain_policy(url: str) -> tuple[float, int]:
  d = _normalize_domain(url)
  if not d:
    return _DOMAIN_CONFIG["_default"]
  # Match exact, then suffix
  if d in _DOMAIN_CONFIG:
    return _DOMAIN_CONFIG[d]
  for k, cfg in _DOMAIN_CONFIG.items():
    if k.startswith("_"):
      continue
    if d.endswith("." + k):
      return cfg
  return _DOMAIN_CONFIG["_default"]


@dataclass
class _DomainState:
  semaphore: asyncio.Semaphore
  last_request_at: float = 0.0
  consecutive_429: int = 0
  cooldown_until: float = 0.0


class RateLimiter:
  """Singleton coordinating per-domain delays + concurrency."""

  def __init__(self) -> None:
    self._lock = asyncio.Lock()
    self._states: dict[str, _DomainState] = {}

  def _state(self, domain: str) -> _DomainState:
    if domain not in self._states:
      # Resolve via suffix matching so subdomains inherit the parent policy
      max_in_flight = _DOMAIN_CONFIG["_default"][1]
      if domain in _DOMAIN_CONFIG:
        max_in_flight = _DOMAIN_CONFIG[domain][1]
      else:
        for k, cfg in _DOMAIN_CONFIG.items():
          if k.startswith("_"):
            continue
          if domain.endswith("." + k):
            max_in_flight = cfg[1]
            break
      self._states[domain] = _DomainState(
        semaphore=asyncio.Semaphore(max_in_flight),
      )
    return self._states[domain]

  async def acquire(self, url: str, *, jitter: bool = True) -> "_AcquiredSlot":
    domain = _normalize_domain(url) or "_default"
    min_delay, _ = _domain_policy(url)
    state = self._state(domain)

    await state.semaphore.acquire()

    now = asyncio.get_event_loop().time()
    if state.cooldown_until > now:
      wait = state.cooldown_until - now
      logger.info(f"rate_limiter: {domain} cooldown {wait:.1f}s")
      await asyncio.sleep(wait)

    # Enforce minimum delay between requests to the same domain
    async with self._lock:
      elapsed = now - state.last_request_at
      delay = max(0.0, min_delay - elapsed)
      if jitter:
        delay += random.uniform(0.05, 0.3) * min_delay
      state.last_request_at = now + delay

    if delay > 0:
      await asyncio.sleep(delay)

    return _AcquiredSlot(limiter=self, domain=domain)

  def report_response(self, domain: str, status: int) -> None:
    state = self._state(domain)
    now = asyncio.get_event_loop().time()
    if status == 429 or status == 503:
      state.consecutive_429 += 1
      # Exponential cooldown: 5s, 15s, 45s, 120s, 300s cap
      cooldown = min(300.0, 5.0 * (3 ** (state.consecutive_429 - 1)))
      state.cooldown_until = now + cooldown
      logger.warning(
        f"rate_limiter: {domain} got {status}, cooldown {cooldown:.0f}s "
        f"(consecutive={state.consecutive_429})"
      )
    elif 200 <= status < 400:
      state.consecutive_429 = 0


class _AcquiredSlot:
  """Idempotent slot — first release() returns the semaphore, later calls no-op."""

  def __init__(self, limiter: "RateLimiter", domain: str) -> None:
    self.limiter = limiter
    self.domain = domain
    self._released = False

  async def __aenter__(self) -> "_AcquiredSlot":
    return self

  async def __aexit__(self, *exc) -> None:
    self.release()

  def release(self) -> None:
    if self._released:
      return
    self._released = True
    state = self.limiter._states.get(self.domain)
    if state:
      state.semaphore.release()

  def report(self, status: int) -> None:
    self.limiter.report_response(self.domain, status)


_singleton: RateLimiter | None = None


def get_rate_limiter() -> RateLimiter:
  global _singleton
  if _singleton is None:
    _singleton = RateLimiter()
  return _singleton


async def fetch_with_retry(
  url: str,
  *,
  method: str = "GET",
  params: dict | None = None,
  data: dict | None = None,
  timeout: float = 20.0,
  max_retries: int = 3,
  client: httpx.AsyncClient | None = None,
  headers: dict | None = None,
) -> httpx.Response | None:
  """Single-request fetch with rate limiting + retry + UA rotation.

  Returns None after all retries exhaust (caller decides next step). 429/503
  triggers exponential backoff via RateLimiter cooldown.
  """
  limiter = get_rate_limiter()
  hdrs = headers or default_headers()

  owns_client = client is None
  if owns_client:
    client = httpx.AsyncClient(timeout=timeout, follow_redirects=True)

  attempt = 0
  try:
    while attempt < max_retries:
      attempt += 1
      slot = await limiter.acquire(url, jitter=True)
      try:
        resp = await client.request(method, url, params=params, data=data, headers=hdrs)
        slot.report(resp.status_code)
        if resp.status_code in (429, 503):
          # The limiter has been informed; back off this attempt.
          continue
        if resp.status_code >= 500:
          await asyncio.sleep(min(8.0, 0.5 * (2 ** attempt)))
          continue
        return resp
      except (httpx.TimeoutException, httpx.ConnectError, httpx.ReadError) as exc:
        logger.debug(f"fetch_with_retry transient {url}: {exc}")
        await asyncio.sleep(min(8.0, 0.5 * (2 ** attempt)))
      finally:
        slot.release()
  finally:
    if owns_client:
      await client.aclose()

  logger.warning(f"fetch_with_retry exhausted {max_retries} attempts: {url}")
  return None


async def with_rate_limit(
  url: str,
  fn: Callable[[], Awaitable["httpx.Response"]],
) -> "httpx.Response | None":
  """Wrap a custom request callable with per-domain rate limiting + cooldown.

  Use when you already have an httpx.AsyncClient and just need the
  coordination layer (e.g. follow_redirects=False for redirect resolution).
  """
  limiter = get_rate_limiter()
  slot = await limiter.acquire(url, jitter=True)
  try:
    resp = await fn()
    slot.report(resp.status_code)
    return resp
  finally:
    slot.release()
