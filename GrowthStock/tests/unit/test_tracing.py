"""Unit tests for LangSmith tracing wrapper."""

from __future__ import annotations

import os

import pytest

from growthstock.tools import tracing


def test_tracing_disabled_when_no_envs(monkeypatch):
  monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
  monkeypatch.setenv("LANGCHAIN_API_KEY", "")
  tracing._initialized = False
  tracing._active = False
  enabled = tracing.setup_tracing()
  assert enabled is False
  assert tracing.is_active() is False


def test_trace_span_yields_context_even_when_disabled():
  tracing._initialized = False
  tracing._active = False
  with tracing.trace_span("test_span", run_id="abc") as ctx:
    assert ctx["name"] == "test_span"
    assert ctx["tags"] == {"run_id": "abc"}
  assert "duration_seconds" not in ctx or ctx.get("duration_seconds", 0) >= 0


def test_setup_is_idempotent():
  tracing._initialized = False
  first = tracing.setup_tracing()
  second = tracing.setup_tracing()
  assert first == second
