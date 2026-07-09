"""Configurable red-line engine.

Each rule has shape:
  { id: str, rule: "metric op value", severity: hard_block|warning, reason: str }

Compound rules with ``AND`` are supported (all conditions must hit):
  rule: "receivable_days_yoy > 0.30 AND revenue_yoy < 0.0"

We parse the rule into safe ``(metric_name, op, threshold)`` triples — never
call eval() on user input. Supported operators: >, <, >=, <=, ==, !=.
String operators only support == / != with literal values.
"""

from __future__ import annotations

import operator
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from growthstock.config import get_stage_config
from growthstock.utils.logger import logger


OPS: dict[str, Callable[[Any, Any], bool]] = {
  ">": operator.gt,
  "<": operator.lt,
  ">=": operator.ge,
  "<=": operator.le,
  "==": operator.eq,
  "!=": operator.ne,
}

# Split compound rules on the ``AND`` keyword (case-insensitive, whitespace-
# padded so ``brand == 'AND'`` string literals aren't split by mistake).
_AND_SPLIT_RE = re.compile(r"\s+AND\s+", re.IGNORECASE)

# Single-condition parser: <metric> <op> <value>
_COND_RE = re.compile(
  r"^\s*([a-z_][a-z0-9_]*)\s*(>=|<=|==|!=|>|<)\s*(.+?)\s*$",
  re.IGNORECASE,
)


@dataclass(frozen=True)
class Condition:
  metric: str
  op: str
  threshold: Any


@dataclass(frozen=True)
class CompiledRule:
  id: str
  conditions: tuple[Condition, ...]                  # non-empty; rule fires when ALL hit
  severity: str
  reason: str

  @property
  def metric(self) -> str:                           # back-compat single-cond convenience
    return self.conditions[0].metric


def _parse_threshold(raw: str) -> Any:
  raw = raw.strip()
  if raw.startswith("'") and raw.endswith("'"):
    return raw[1:-1]
  if raw.startswith('"') and raw.endswith('"'):
    return raw[1:-1]
  try:
    return float(raw)
  except ValueError:
    return raw


def _parse_condition(text: str) -> Condition | None:
  m = _COND_RE.match(text)
  if not m:
    return None
  metric, op, raw_value = m.groups()
  if op not in OPS:
    return None
  return Condition(
    metric=metric.lower(),
    op=op,
    threshold=_parse_threshold(raw_value),
  )


def _parse_rule_text(text: str) -> tuple[Condition, ...] | None:
  parts = _AND_SPLIT_RE.split(text)
  conds: list[Condition] = []
  for part in parts:
    c = _parse_condition(part)
    if c is None:
      return None
    conds.append(c)
  return tuple(conds) if conds else None


def compile_rules() -> list[CompiledRule]:
  cfg = get_stage_config("stage4").get("red_lines", []) or []
  out: list[CompiledRule] = []
  for entry in cfg:
    text = entry.get("rule", "")
    conds = _parse_rule_text(text)
    if not conds:
      logger.warning(f"red_line: cannot parse rule '{text}', skipped")
      continue
    out.append(CompiledRule(
      id=entry.get("id", conds[0].metric),
      conditions=conds,
      severity=entry.get("severity", "warning"),
      reason=entry.get("reason", entry.get("id", "")),
    ))
  return out


def _condition_hits(metrics: dict[str, Any], c: Condition) -> bool | None:
  """Return True/False if evaluable, None if metric missing / eval error."""
  if c.metric not in metrics:
    return None
  try:
    return OPS[c.op](metrics[c.metric], c.threshold)
  except Exception as exc:
    logger.debug(f"cond {c.metric} {c.op} eval failed: {exc}")
    return None


def evaluate_rules(
  metrics: dict[str, Any], rules: list[CompiledRule] | None = None,
) -> tuple[list[str], list[str]]:
  """Returns (hard_blocks, warnings) — lists of human-readable reasons.

  Compound rules require ALL conditions to be evaluable and hit. If any
  required metric is missing the rule is silently skipped (do not block
  on incomplete data — the responsibility for computing rule inputs lies
  with the upstream data_prep layer).
  """
  rules = rules or compile_rules()
  hard: list[str] = []
  warn: list[str] = []
  for r in rules:
    hits = [_condition_hits(metrics, c) for c in r.conditions]
    if None in hits:                                 # any missing metric → skip rule
      continue
    if not all(hits):                                # any condition false → skip
      continue
    if r.severity == "hard_block":
      hard.append(f"[{r.id}] {r.reason}")
    else:
      warn.append(f"[{r.id}] {r.reason}")
  return hard, warn
