"""Anthropic Claude provider with retries, concurrency limiting, cost tracking.

Routes by tier: 'haiku' for fan-out agents, 'sonnet' for supervisor / synthesis.
JSON-only mode uses tool-use response formatting for reliability.

Three operating modes:
  - Live   : real Anthropic API (uses ANTHROPIC_BASE_URL when set, e.g. proxies)
  - Mock   : deterministic JSON responses for offline dev / CI / no-key
  - Auto   : try live, on 401/403/permission-denied auto-fall-back to mock
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from anthropic import (
  APIStatusError,
  AsyncAnthropic,
  AuthenticationError,
  PermissionDeniedError,
)
from tenacity import (
  AsyncRetrying,
  retry_if_exception,
  stop_after_attempt,
  wait_exponential,
)

from growthstock.config import get_settings, get_stage_config
from growthstock.tools.cache import get_cache
from growthstock.tools.llm_cache_sqlite import get_sqlite_llm_cache, make_key
from growthstock.tools.llm_mock import generate_mock as _generate_mock
from growthstock.tools.tracing import setup_tracing, trace_span
from growthstock.utils.logger import logger

setup_tracing()


_STRUCT_AFTER = frozenset(":,}]\n\r")


def _is_transient_error(exc: BaseException) -> bool:
  """Only retry on TRANSIENT errors (rate limit, timeout, 5xx). Auth / permission
  errors (401 / 403) are not going to succeed on retry — retrying them wastes
  minutes on exponential backoff for every candidate before the outer handler
  falls back to mock mode.
  """
  # Explicitly do NOT retry auth-class errors.
  if isinstance(exc, (AuthenticationError, PermissionDeniedError)):
    return False
  if isinstance(exc, APIStatusError):
    code = getattr(exc, "status_code", None) or 0
    if code in (401, 403, 404, 422):
      return False
    # 429 rate limit and 5xx server errors ARE transient.
    return code == 429 or (500 <= code < 600)
  # Network / timeout errors — treat as transient. Anything else (like
  # ValidationError from our own code) is a programming bug, no retry.
  from anthropic import APIConnectionError, APITimeoutError
  return isinstance(exc, (APIConnectionError, APITimeoutError))


def _escape_inner_quotes(s: str) -> str:
  """One-pass repair: escape `"` inside JSON string values that aren't structural.

  Scans the text byte-by-byte. We're "inside a string" once we hit `"` after
  `:`, `,`, `[`, or `{`. While inside, an unescaped `"` is taken as the closing
  quote ONLY if the next non-space char is one of `,}]` or newline; otherwise
  it's content and we escape it. This salvages thesis content like
  `"是 "卖铲人" 标的"` → `"是 \"卖铲人\" 标的"`.
  """
  out: list[str] = []
  in_string = False
  for i, ch in enumerate(s):
    if not in_string:
      out.append(ch)
      if ch == '"':
        # Are we opening a string? Look back for structural context.
        j = len(out) - 2
        while j >= 0 and out[j] in " \t\n\r":
          j -= 1
        prev = out[j] if j >= 0 else ""
        if prev in (":", ",", "[", "{"):
          in_string = True
      continue

    # inside a string
    if ch == "\\":
      out.append(ch)
      # also append the escaped char if any
      continue
    if ch == '"':
      # Is this the real terminator?
      k = i + 1
      while k < len(s) and s[k] in " \t":
        k += 1
      nxt = s[k] if k < len(s) else ""
      if nxt in _STRUCT_AFTER or nxt == "":
        out.append('"')
        in_string = False
      else:
        # content quote → escape
        out.append('\\"')
      continue
    out.append(ch)
  return "".join(out)


def _extract_json(text: str) -> dict:
  """Robust JSON extractor — handles markdown fences + inner-quote contamination."""
  if not text:
    return {}
  s = text.strip()
  # 1) Strip ``` ... ``` fences (Sonnet often wraps in ```json … ```)
  if s.startswith("```"):
    s = re.sub(r"^```(?:json|JSON)?\s*", "", s)
    s = re.sub(r"```\s*$", "", s)
    s = s.strip()
  # 2) Direct parse
  try:
    return json.loads(s)
  except json.JSONDecodeError:
    pass
  # 3) Substring match — first balanced { ... }
  m = re.search(r"\{[\s\S]*\}", s)
  if not m:
    logger.warning(f"llm json parse failed (no obj); raw={text[:200]}")
    return {}
  candidate = m.group(0)
  try:
    return json.loads(candidate)
  except json.JSONDecodeError:
    pass
  # 4) Salvage: escape inner double-quotes inside string values
  try:
    repaired = _escape_inner_quotes(candidate)
    return json.loads(repaired)
  except json.JSONDecodeError:
    pass
  logger.warning(f"llm json parse failed; raw={text[:200]}")
  return {}


Tier = Literal["haiku", "sonnet", "opus"]


@dataclass
class CallStats:
  model: str
  input_tokens: int = 0
  output_tokens: int = 0
  cost_usd: float = 0.0
  cached: bool = False                       # local SQLite cache hit
  latency_ms: float = 0.0
  cache_read_input_tokens: int = 0           # Anthropic prompt-cache READ
  cache_creation_input_tokens: int = 0       # Anthropic prompt-cache WRITE


@dataclass
class LLMProvider:
  """Thin async wrapper with cache + retry + concurrency limit + mock fallback."""

  client: AsyncAnthropic
  cfg: dict[str, Any]
  mock_mode: bool = False                  # force mock
  auto_fallback: bool = True               # auto-flip to mock on auth/perm failures
  _semaphores: dict[str, asyncio.Semaphore] = field(default_factory=dict)
  _stats_log: list[CallStats] = field(default_factory=list)
  _live_dead: bool = False                 # set True once we've fallen back

  def _sem(self, tier: Tier) -> asyncio.Semaphore:
    if tier not in self._semaphores:
      limit = int(self.cfg["concurrency"].get(tier, 4))
      self._semaphores[tier] = asyncio.Semaphore(limit)
    return self._semaphores[tier]

  def _model_id(self, tier: Tier) -> str:
    return self.cfg["models"][tier]["id"]

  def _calc_cost(
    self,
    tier: Tier,
    in_tokens: int,
    out_tokens: int,
    cache_read: int = 0,
    cache_write: int = 0,
  ) -> float:
    # Anthropic prompt-cache rates: write=1.25x base input, read=0.1x base input.
    m = self.cfg["models"][tier]
    base_in = m["cost_per_million_input"]
    return (
      in_tokens * base_in / 1_000_000
      + out_tokens * m["cost_per_million_output"] / 1_000_000
      + cache_write * base_in * 1.25 / 1_000_000
      + cache_read * base_in * 0.10 / 1_000_000
    )

  @staticmethod
  def _cache_key(tier: str, system: str, user: str, schema_hint: str | None) -> dict:
    return {
      "tier": tier,
      "system": hashlib.sha1(system.encode()).hexdigest()[:16],
      "user": hashlib.sha1(user.encode()).hexdigest()[:16],
      "schema": (schema_hint or "")[:32],
    }

  def _should_mock(self) -> bool:
    return self.mock_mode or self._live_dead

  async def complete(
    self,
    *,
    system: str,
    user: str,
    tier: Tier = "haiku",
    temperature: float = 0.0,
    max_tokens: int | None = None,
    use_cache: bool = True,
    cache_user_prefix: str | None = None,
  ) -> tuple[str, CallStats]:
    """Plain text completion. SQLite persistent cache + auth-error mock fallback.

    `cache_user_prefix`: when set, sent as a separate user block ahead of `user`
    with `cache_control={"type": "ephemeral"}` so Anthropic prompt-caching can
    reuse the static prefix across calls. Total prompt text is identical to
    `cache_user_prefix + user` (preserves SQLite cache key compatibility).
    """
    cache_cfg = self.cfg.get("cache", {})
    use_persistent = use_cache and cache_cfg.get("enabled", True) and temperature == 0.0
    sqlite_cache = get_sqlite_llm_cache() if use_persistent else None
    # SQLite key spans the full prompt (prefix + user) so split/merge is transparent.
    sqlite_user = (cache_user_prefix + "\n" + user) if cache_user_prefix else user
    cache_key = make_key(tier, system, sqlite_user) if use_persistent else None
    ttl = int(cache_cfg.get("ttl_seconds", 86400))

    if sqlite_cache and cache_key:
      hit = sqlite_cache.get(cache_key, ttl_seconds=ttl)
      if hit is not None:
        return hit.response, CallStats(
          model=hit.model or self._model_id(tier),
          input_tokens=hit.input_tokens,
          output_tokens=hit.output_tokens,
          cost_usd=hit.cost_usd, cached=True,
        )

    if self._should_mock():
      mock_text = _generate_mock(system, sqlite_user)
      stats = CallStats(model=f"mock::{self._model_id(tier)}")
      return mock_text, stats

    model = self._model_id(tier)
    max_tok = max_tokens or self.cfg["models"][tier]["max_tokens"]

    # Build user content: single string, or two blocks with cache_control on the prefix.
    if cache_user_prefix:
      user_content: Any = [
        {"type": "text", "text": cache_user_prefix,
         "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": user},
      ]
    else:
      user_content = user

    async def _call() -> tuple[str, CallStats]:
      import time

      t0 = time.perf_counter()
      async with self._sem(tier):
        resp = await self.client.messages.create(
          model=model,
          system=system,
          messages=[{"role": "user", "content": user_content}],
          temperature=temperature,
          max_tokens=max_tok,
        )
      latency = (time.perf_counter() - t0) * 1000.0
      text = "".join(b.text for b in resp.content if b.type == "text")
      cache_read = int(getattr(resp.usage, "cache_read_input_tokens", 0) or 0)
      cache_write = int(getattr(resp.usage, "cache_creation_input_tokens", 0) or 0)
      stats = CallStats(
        model=model,
        input_tokens=resp.usage.input_tokens,
        output_tokens=resp.usage.output_tokens,
        cost_usd=self._calc_cost(
          tier, resp.usage.input_tokens, resp.usage.output_tokens,
          cache_read=cache_read, cache_write=cache_write,
        ),
        latency_ms=latency,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_write,
      )
      return text, stats

    retry_cfg = self.cfg["defaults"]["retry"]
    try:
      async for attempt in AsyncRetrying(
        stop=stop_after_attempt(retry_cfg["max_attempts"]),
        wait=wait_exponential(
          multiplier=retry_cfg["initial_wait"], max=retry_cfg["max_wait"]
        ),
        # Only retry TRANSIENT errors. Auth / permission errors fall through
        # immediately so the outer handler can flip to mock mode without
        # burning minutes on exponential backoff per candidate.
        retry=retry_if_exception(_is_transient_error),
        reraise=True,
      ):
        with attempt:
          text, stats = await _call()
          self._stats_log.append(stats)
          if sqlite_cache and cache_key:
            sqlite_cache.set(
              cache_key, tier=tier, model=stats.model,
              response=text,
              input_tokens=stats.input_tokens,
              output_tokens=stats.output_tokens,
              cost_usd=stats.cost_usd,
            )
          return text, stats
    except (AuthenticationError, PermissionDeniedError) as exc:
      if self.auto_fallback:
        logger.warning(f"LLM auth/perm error → switching to mock mode: {exc}")
        self._live_dead = True
        mock_text = _generate_mock(system, sqlite_user)
        return mock_text, CallStats(model=f"mock::{self._model_id(tier)}")
      raise
    except APIStatusError as exc:
      if exc.status_code in (401, 403) and self.auto_fallback:
        logger.warning(f"LLM {exc.status_code} → switching to mock mode")
        self._live_dead = True
        mock_text = _generate_mock(system, sqlite_user)
        return mock_text, CallStats(model=f"mock::{self._model_id(tier)}")
      raise

    raise RuntimeError("unreachable")

  async def complete_json(
    self,
    *,
    system: str,
    user: str,
    tier: Tier = "haiku",
    temperature: float = 0.0,
    max_tokens: int | None = None,
    cache_user_prefix: str | None = None,
  ) -> tuple[dict, CallStats]:
    """Force JSON output with light cleanup. Falls back to {} on hard failure.

    Refusal-resistant: for stock-scoring prompts a model occasionally returns a
    safety refusal ("我无法提供投资建议…") instead of JSON, which _extract_json
    turns into {} and silently zeroes the candidate's score. We (1) frame the
    task as pure quantitative data structuring for research so it does not read
    as investment advice, and (2) retry once with a blunt reminder when the
    first response yields no JSON object.
    """
    full_system = (
      system
      + "\n\n本任务是对量化因子数据做结构化打分，仅用于研究与回测，不构成投资建议。"
      "你是一个 JSON 接口：只输出一个合法 JSON 对象，禁止任何前后文字、"
      "markdown 代码围栏、免责声明，也不要拒绝作答。"
      "\n\nIMPORTANT: respond with ONLY a single valid JSON object. No prose, "
      "no markdown fences, no refusal. Start your response with `{`."
    )
    text, stats = await self.complete(
      system=full_system,
      user=user,
      tier=tier,
      temperature=temperature,
      max_tokens=max_tokens,
      cache_user_prefix=cache_user_prefix,
    )
    parsed = _extract_json(text)
    if parsed:
      return parsed, stats

    # No JSON object → likely a refusal or malformed output. complete()'s retry
    # only covers transient transport errors, not this. Retry once with a blunt
    # reminder appended to the user turn; a non-zero temperature both varies the
    # phrasing and bypasses the temperature==0 SQLite cache (avoids replaying a
    # cached refusal).
    logger.warning(
      f"complete_json: no JSON object (len={len(text or '')}), retrying once. "
      f"head={(text or '')[:120]!r}"
    )
    retry_user = (
      user
      + "\n\n[系统提醒] 上一次未返回合法 JSON。请严格只输出一个 JSON 对象，"
      "以 `{` 开头、`}` 结尾，禁止任何解释、免责声明或拒绝作答。"
    )
    text2, stats2 = await self.complete(
      system=full_system,
      user=retry_user,
      tier=tier,
      temperature=max(temperature, 0.5),
      max_tokens=max_tokens,
      cache_user_prefix=cache_user_prefix,
    )
    parsed2 = _extract_json(text2)
    if not parsed2:
      logger.warning(
        f"complete_json: still no JSON after retry, giving up. "
        f"head={(text2 or '')[:120]!r}"
      )
    # Count both calls' cost so accounting stays honest.
    stats2.cost_usd = stats.cost_usd + stats2.cost_usd
    return parsed2, stats2

  async def batch_complete_json(
    self,
    requests: list[dict],
    *,
    tier: Tier = "haiku",
    concurrency: int | None = None,
  ) -> list[tuple[dict, CallStats]]:
    """Batch JSON requests. Each `req` is {'system': ..., 'user': ...}.

    Respects per-tier concurrency limits set in llm.yaml. SQLite cache hits
    bypass the semaphore entirely (no API call needed).
    """
    sem_n = concurrency or int(self.cfg["concurrency"].get(tier, 4))
    sem = asyncio.Semaphore(sem_n)

    async def _one(r: dict) -> tuple[dict, CallStats]:
      async with sem:
        return await self.complete_json(
          system=r["system"], user=r["user"],
          tier=tier, temperature=float(r.get("temperature", 0.0)),
        )

    return await asyncio.gather(*[_one(r) for r in requests])

  def total_cost(self) -> float:
    return sum(s.cost_usd for s in self._stats_log)

  def reset_stats(self) -> None:
    self._stats_log.clear()

  def cache_stats(self) -> dict:
    return get_sqlite_llm_cache().stats()


_singleton: LLMProvider | None = None


def get_llm_provider() -> LLMProvider:
  """Singleton, lazy-initialized.

  Modes:
    - LLM_MOCK env / settings.llm_mock=true  → pure mock
    - ANTHROPIC_BASE_URL set                 → use proxy/router endpoint
    - missing key                            → pure mock
    - auth/permission errors at runtime       → auto-fallback to mock
  """
  global _singleton
  if _singleton is None:
    cfg = get_stage_config("llm")
    settings = get_settings()
    api_key = settings.anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY", "")
    # base_url: prefer explicit settings, then env; ignore inherited shell value
    # only if both are unset.
    base_url = settings.anthropic_base_url or os.environ.get("ANTHROPIC_BASE_URL", "")
    forced_mock = bool(
      settings.llm_mock
      or os.environ.get("LLM_MOCK", "").lower() in ("1", "true", "yes")
      or not api_key
    )

    kwargs: dict[str, Any] = {"api_key": api_key or "missing"}
    if base_url:
      kwargs["base_url"] = base_url
    client = AsyncAnthropic(**kwargs)

    _singleton = LLMProvider(client=client, cfg=cfg, mock_mode=forced_mock)
    if forced_mock:
      logger.info("LLMProvider initialized in MOCK mode (no key / LLM_MOCK=true)")
    elif base_url:
      logger.info(f"LLMProvider live via base_url={base_url}")
    else:
      logger.info("LLMProvider live mode (default Anthropic endpoint)")
  return _singleton


def reset_llm_provider() -> None:
  """Drop the singleton — used by tests."""
  global _singleton
  _singleton = None
