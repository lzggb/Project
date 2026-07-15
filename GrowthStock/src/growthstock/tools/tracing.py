"""LangSmith tracing integration.

When LANGCHAIN_TRACING_V2=true + LANGCHAIN_API_KEY is set, langgraph runs are
auto-traced. This module:
  - bootstraps env vars from our settings
  - exposes `trace_span()` context manager for arbitrary spans (LLM, KG queries, ...)
  - falls back to no-op when LangSmith is not configured
"""

from __future__ import annotations

import contextlib
import os
import time
from typing import Any, Iterator

from growthstock.config import get_settings
from growthstock.utils.logger import logger


_initialized = False
_active = False


def setup_tracing() -> bool:
  """Idempotent setup. Returns True when tracing is active."""
  global _initialized, _active
  if _initialized:
    return _active
  _initialized = True

  settings = get_settings()
  if not settings.langchain_tracing_v2:
    return False
  api_key = settings.langchain_api_key or os.environ.get("LANGCHAIN_API_KEY", "")
  if not api_key:
    logger.info("LangSmith disabled — LANGCHAIN_API_KEY missing")
    return False

  os.environ["LANGCHAIN_TRACING_V2"] = "true"
  os.environ["LANGCHAIN_API_KEY"] = api_key
  os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project or "growthstock"

  try:
    # Importing langsmith ensures the SDK is wired up
    import langsmith                                # noqa: F401
    _active = True
    logger.info(f"LangSmith tracing enabled (project={os.environ['LANGCHAIN_PROJECT']})")
  except ImportError:
    logger.warning("LangSmith not installed; tracing not enabled")
    _active = False
  return _active


def is_active() -> bool:
  return _active


@contextlib.contextmanager
def trace_span(name: str, **tags: Any) -> Iterator[dict]:
  """Lightweight manual span. Cost is recorded into a local dict regardless of LS."""
  if not _initialized:
    setup_tracing()
  ctx: dict = {"name": name, "tags": tags, "started_at": time.monotonic()}
  if _active:
    try:
      from langsmith.run_helpers import trace as ls_trace

      with ls_trace(name=name, tags=[str(v) for v in tags.values()]):
        yield ctx
    except Exception:
      yield ctx
  else:
    yield ctx
  ctx["duration_seconds"] = time.monotonic() - ctx["started_at"]
