"""Industry-rank persistence: track top-N over time so we can reward stable
hot industries and penalize one-day-wonders.

Storage format (JSONL, one snapshot per line):
    {"as_of": "2026-06-10", "ranking": ["半导体", "电池", ...]}

Where list position == rank (0 = top). Industries absent from a snapshot are
treated as "not in top-N for that day" — i.e., effective rank = top_n + 5
for stability calculations.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from growthstock.config import DATA_DIR
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


HISTORY_FILE = DATA_DIR / "cache" / "industry_rank_history.jsonl"

# Industries missing from a past snapshot get this synthetic rank for the
# purpose of stability/trend computations. Picked above any plausible top_n.
ABSENT_RANK = 99


@dataclass(frozen=True)
class Snapshot:
  as_of: date
  ranking: list[str]                                       # position == rank

  def rank_of(self, industry: str) -> int:
    try:
      return self.ranking.index(industry)
    except ValueError:
      return ABSENT_RANK


def _load_history(path: Path = HISTORY_FILE) -> list[Snapshot]:
  if not path.exists():
    return []
  snaps: list[Snapshot] = []
  try:
    with path.open("r", encoding="utf-8") as f:
      for line in f:
        line = line.strip()
        if not line:
          continue
        try:
          obj = json.loads(line)
          snaps.append(Snapshot(
            as_of=to_date(obj["as_of"]),
            ranking=list(obj.get("ranking") or []),
          ))
        except Exception as exc:
          logger.debug(f"skip malformed history line: {exc}")
  except Exception as exc:
    logger.warning(f"failed to load industry rank history: {exc}")
  return snaps


def _append_snapshot(snap: Snapshot, path: Path = HISTORY_FILE) -> None:
  try:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
      f.write(json.dumps({
        "as_of": snap.as_of.isoformat(),
        "ranking": snap.ranking,
      }, ensure_ascii=False) + "\n")
  except Exception as exc:
    logger.warning(f"failed to append rank snapshot: {exc}")


def _recent_snapshots(
  history: list[Snapshot], as_of: date, days: int,
) -> list[Snapshot]:
  """Snapshots strictly before ``as_of`` within the last ``days`` calendar days."""
  out = [s for s in history if 0 < (as_of - s.as_of).days <= days]
  return sorted(out, key=lambda s: s.as_of)


def compute_persistence_multipliers(
  industries: list[str],
  as_of: date,
  *,
  lookback_days: int = 10,
  new_entry_penalty: float = 0.8,
  trend_boost: float = 1.2,
  min_appearances_for_stable: int = 2,
  history: list[Snapshot] | None = None,
) -> dict[str, float]:
  """Return industry → multiplier in [new_entry_penalty, trend_boost].

  Rules:
    - 0 or 1 appearances in last ``lookback_days`` snapshots → ``new_entry_penalty``
      (brand-new or rare hot industries get a mild haircut to avoid one-day wonders).
    - Monotonic rank improvement (each newer snapshot strictly better-ranked, or
      better-or-equal with strict improvement at endpoints) → ``trend_boost``.
    - Otherwise → 1.0 (no change).
  """
  if history is None:
    history = _load_history()
  recent = _recent_snapshots(history, as_of, lookback_days)
  out: dict[str, float] = {}

  for ind in industries:
    appearances = [s.rank_of(ind) for s in recent]
    in_top = [r for r in appearances if r != ABSENT_RANK]
    if len(in_top) < min_appearances_for_stable:
      out[ind] = new_entry_penalty
      continue
    # Strict improvement across the appearance sequence (rank goes DOWN).
    improving = all(
      in_top[k] >= in_top[k + 1] for k in range(len(in_top) - 1)
    ) and in_top[0] > in_top[-1]
    out[ind] = trend_boost if improving else 1.0
  return out


def record_top_n(industries: list[str], as_of: date | str) -> None:
  """Append a snapshot of today's top-N industries to history."""
  _append_snapshot(Snapshot(as_of=to_date(as_of), ranking=list(industries)))
