"""Centralized configuration loader.

Loads YAML configs + .env at import time. Single source of truth.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"


class Settings(BaseSettings):
  """Environment-driven settings."""

  model_config = SettingsConfigDict(
    env_file=str(PROJECT_ROOT / ".env"),
    env_file_encoding="utf-8",
    extra="ignore",
  )

  # LLM
  anthropic_api_key: str = ""
  anthropic_base_url: str = ""            # optional: for proxy / OpenRouter / DeepSeek-compatible endpoints
  anthropic_model_haiku: str = "claude-haiku-4-5-20251001"
  anthropic_model_sonnet: str = "claude-sonnet-4-6"
  anthropic_model_opus: str = "claude-opus-4-7"

  # LLM mock — deterministic offline mode for dev/CI/no-key environments
  llm_mock: bool = False

  # Market data
  tushare_token: str = ""

  # Storage
  sqlite_path: str = str(DATA_DIR / "growthstock.db")
  redis_url: str = "redis://localhost:6379/0"

  # Checkpoint
  checkpoint_backend: str = "sqlite"
  postgres_url: str = ""

  # KG (optional)
  neo4j_uri: str = ""
  neo4j_user: str = ""
  neo4j_password: str = ""

  # Tracing
  langchain_tracing_v2: bool = False
  langchain_api_key: str = ""
  langchain_project: str = "growthstock"

  # Logging
  log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
  return Settings()


def _load_yaml(name: str) -> dict[str, Any]:
  path = CONFIG_DIR / name
  if not path.exists():
    raise FileNotFoundError(f"Config not found: {path}")
  with path.open("r", encoding="utf-8") as f:
    return yaml.safe_load(f) or {}


@lru_cache(maxsize=8)
def get_stage_config(stage: str) -> dict[str, Any]:
  """Load a stage YAML by short name: 'stage0' | 'stage1' | 'llm'."""
  return _load_yaml(f"{stage}.yaml")


def ensure_data_dirs() -> None:
  for sub in ("cache", "signals"):
    (DATA_DIR / sub).mkdir(parents=True, exist_ok=True)
