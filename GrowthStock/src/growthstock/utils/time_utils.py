"""Time utilities — trading-day arithmetic and decay functions."""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta


def to_date(value: str | date | datetime) -> date:
  if isinstance(value, date) and not isinstance(value, datetime):
    return value
  if isinstance(value, datetime):
    return value.date()
  if isinstance(value, str):
    return datetime.strptime(value, "%Y-%m-%d").date()
  raise TypeError(f"Unsupported date input: {type(value)}")


def days_between(start: str | date, end: str | date) -> int:
  return (to_date(end) - to_date(start)).days


def exp_time_decay(event_date: date, as_of: date, half_life_days: float) -> float:
  """Exponential decay: 0 < value <= 1, equal to 1 at event_date."""
  days = max(0, days_between(event_date, as_of))
  return math.exp(-math.log(2) * days / half_life_days)


def trading_days_before(as_of: str | date, n: int) -> date:
  """Approximate: business days only (no holiday calendar)."""
  d = to_date(as_of)
  remaining = n
  while remaining > 0:
    d -= timedelta(days=1)
    if d.weekday() < 5:
      remaining -= 1
  return d
