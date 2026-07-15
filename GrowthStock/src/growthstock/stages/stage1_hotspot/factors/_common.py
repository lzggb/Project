"""Shared helpers for factor computation."""

from __future__ import annotations

import polars as pl


def zscore(expr: pl.Expr) -> pl.Expr:
  """Cross-sectional z-score (single snapshot)."""
  return (expr - expr.mean()) / (expr.std() + 1e-9)


def winsorize(expr: pl.Expr, lower: float = 0.01, upper: float = 0.99) -> pl.Expr:
  """Clip to quantile range."""
  return expr.clip(expr.quantile(lower), expr.quantile(upper))


def normalize(expr: pl.Expr) -> pl.Expr:
  """Winsorize → z-score in one step."""
  return zscore(winsorize(expr))


def latest_n_per_code(df: pl.DataFrame, n: int, code_col: str = "ts_code") -> pl.DataFrame:
  """For each ts_code, keep the most recent n rows (sorted by date)."""
  return (
    df.sort([code_col, "date"], descending=[False, True])
      .group_by(code_col, maintain_order=True)
      .head(n)
  )


def return_n_days(df: pl.DataFrame, n: int) -> pl.DataFrame:
  """Per-code return over the trailing n days: (close[-1] / close[-n] - 1)."""
  recent = latest_n_per_code(df, n + 1).sort(["ts_code", "date"])
  return (
    recent.group_by("ts_code")
          .agg(
            (pl.col("close").last() / pl.col("close").first() - 1.0).alias(f"ret_{n}d")
          )
  )
