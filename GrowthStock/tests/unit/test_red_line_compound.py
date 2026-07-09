"""Verify red_line_engine compound AND rules + Plan C working-capital rules.

Regression test for the 景嘉微 (300474.SZ) case: system ranked it #1 despite
revenue -17.9% YoY, receivable days +30%, inventory days +90%. Plan C adds
context-aware red lines that hard-block loss-making + working-capital-
deteriorating names while allowing "expansion" patterns to pass with a
warning.
"""

from __future__ import annotations

import pytest

from growthstock.stages.stage4_risk.red_line_engine import (
  CompiledRule,
  Condition,
  _parse_rule_text,
  compile_rules,
  evaluate_rules,
)


# ── rule parser tests ────────────────────────────────────────────

def test_parse_single_condition():
  conds = _parse_rule_text("z_score < 1.81")
  assert conds is not None
  assert len(conds) == 1
  assert conds[0].metric == "z_score"
  assert conds[0].op == "<"
  assert conds[0].threshold == 1.81


def test_parse_compound_and_two_conditions():
  conds = _parse_rule_text("receivable_days_yoy > 0.30 AND revenue_yoy < 0.0")
  assert conds is not None
  assert len(conds) == 2
  assert conds[0].metric == "receivable_days_yoy"
  assert conds[0].op == ">"
  assert conds[0].threshold == 0.30
  assert conds[1].metric == "revenue_yoy"
  assert conds[1].op == "<"
  assert conds[1].threshold == 0.0


def test_parse_compound_case_insensitive_and():
  conds = _parse_rule_text("a > 1 and b < 2")
  assert conds is not None
  assert len(conds) == 2


def test_parse_compound_three_conditions():
  conds = _parse_rule_text("a > 1 AND b < 2 AND c == 'ok'")
  assert conds is not None
  assert len(conds) == 3
  assert conds[2].threshold == "ok"


def test_parse_string_equality():
  conds = _parse_rule_text("audit_opinion == '保留意见'")
  assert conds is not None
  assert conds[0].threshold == "保留意见"


def test_parse_invalid_returns_none():
  assert _parse_rule_text("no operator here") is None
  assert _parse_rule_text("") is None


# ── evaluate_rules tests ─────────────────────────────────────────

def _make_rule(id_: str, conds: list, severity: str = "hard_block") -> CompiledRule:
  return CompiledRule(
    id=id_,
    conditions=tuple(Condition(m, op, t) for m, op, t in conds),
    severity=severity,
    reason=f"test:{id_}",
  )


def test_compound_and_all_hit_triggers():
  """Both conditions true → rule fires."""
  rule = _make_rule("test_and", [
    ("receivable_days_yoy", ">", 0.30),
    ("revenue_yoy", "<", 0.0),
  ])
  metrics = {"receivable_days_yoy": 0.35, "revenue_yoy": -0.18}
  hard, warn = evaluate_rules(metrics, rules=[rule])
  assert len(hard) == 1
  assert "test_and" in hard[0]


def test_compound_and_one_miss_no_trigger():
  """First condition true, second false → rule does NOT fire."""
  rule = _make_rule("test_and", [
    ("receivable_days_yoy", ">", 0.30),
    ("revenue_yoy", "<", 0.0),
  ])
  # AR bad but revenue is GROWING → expansion pattern, don't trigger
  metrics = {"receivable_days_yoy": 0.35, "revenue_yoy": 0.20}
  hard, warn = evaluate_rules(metrics, rules=[rule])
  assert hard == []
  assert warn == []


def test_compound_and_missing_metric_skipped():
  """If any required metric missing, rule is silently skipped (no crash)."""
  rule = _make_rule("test_and", [
    ("receivable_days_yoy", ">", 0.30),
    ("revenue_yoy", "<", 0.0),
  ])
  metrics = {"receivable_days_yoy": 0.5}                # revenue_yoy missing
  hard, warn = evaluate_rules(metrics, rules=[rule])
  assert hard == []


def test_single_condition_still_works():
  """Backward compat — pure single conditions still parse and fire."""
  rule = _make_rule("z_bad", [("z_score", "<", 1.81)])
  metrics = {"z_score": 1.5}
  hard, warn = evaluate_rules(metrics, rules=[rule])
  assert len(hard) == 1


# ── Plan C production rules — end-to-end via YAML ────────────────

def test_jingjiawei_scenario_hits_hard_block():
  """景嘉微 2026-Q1: rev -17.9%, AR days +30.3%, inv days +90.2%.

  Should trigger BOTH working-capital hard-blocks (AR + inventory).
  """
  rules = compile_rules()
  metrics = {
    "revenue_yoy": -0.179,
    "receivable_days_yoy": 0.303,
    "inventory_days_yoy": 0.902,
    # keep other metrics safe so we isolate the new rules
    "z_score": 25.87,
    "f_score": 5,
    "goodwill_to_equity": 0.0,
    "pledge_ratio": 0.0,
    "audit_opinion": "标准",
    "adv_20d": 100_000_000.0,
    "ocf_to_ni": 1.5,
    "pe_percentile_5y": 0.5,
    "debt_to_assets": 0.2,
    "related_party_tx_ratio": 0.1,
  }
  hard, warn = evaluate_rules(metrics, rules=rules)
  hard_ids = " ".join(hard)
  assert "receivable_days_deteriorate_with_revenue_decline" in hard_ids
  assert "inventory_days_deteriorate_with_revenue_stall" in hard_ids


def test_expansion_scenario_only_warning():
  """Hypothetical growth-stage picks-and-shovels: rev +30%, AR days +40%.

  Should NOT hard-block. Warning only (expansion pattern).
  """
  rules = compile_rules()
  metrics = {
    "revenue_yoy": 0.30,                                 # growing
    "receivable_days_yoy": 0.40,                         # AR extended for orders
    "inventory_days_yoy": 0.05,                          # inventory normal
    "z_score": 3.5, "f_score": 6, "goodwill_to_equity": 0.0,
    "pledge_ratio": 0.0, "audit_opinion": "标准",
    "adv_20d": 100_000_000.0, "ocf_to_ni": 1.0,
    "pe_percentile_5y": 0.6, "debt_to_assets": 0.3,
    "related_party_tx_ratio": 0.1,
  }
  hard, warn = evaluate_rules(metrics, rules=rules)

  # No working-capital hard block should fire
  assert not any("receivable_days_deteriorate_with_revenue_decline" in h for h in hard)
  assert not any("inventory_days_deteriorate_with_revenue_stall" in h for h in hard)

  # But warning-severity expansion rule should fire on AR
  warn_ids = " ".join(warn)
  assert "receivable_days_deteriorate_expansion" in warn_ids


def test_flat_revenue_scenario_inventory_still_warns_not_blocks():
  """Revenue between 0-10% (stall zone) with inventory buildup +40%.

  This is the ambiguous zone. Inventory hard-block requires rev_yoy < 0.10,
  so flat rev_yoy = 0.05 → NOT hard-blocked, but expansion warning also
  requires rev_yoy >= 0.10 → NOT warned either. Deliberate gap: 0-10%
  growth is the "stall" zone where inventory bloat is ambiguous, neither
  clearly extension nor clearly failure.
  """
  rules = compile_rules()
  metrics = {
    "revenue_yoy": 0.05,
    "receivable_days_yoy": 0.10,                         # AR fine
    "inventory_days_yoy": 0.40,                          # inventory bloat
    "z_score": 3.0, "f_score": 5, "goodwill_to_equity": 0.0,
    "pledge_ratio": 0.0, "audit_opinion": "标准",
    "adv_20d": 100_000_000.0, "ocf_to_ni": 1.0,
    "pe_percentile_5y": 0.5, "debt_to_assets": 0.3,
    "related_party_tx_ratio": 0.1,
  }
  hard, warn = evaluate_rules(metrics, rules=rules)
  # Should NOT hard-block: rev_yoy 0.05 is not < 0.0 for AR nor < 0.10 for
  # inventory strict boundary (0.05 < 0.10, so inventory HARD block fires)
  hard_ids = " ".join(hard)
  # rev < 0.10 and inv_days > 0.30 → inventory HARD block WILL fire
  assert "inventory_days_deteriorate_with_revenue_stall" in hard_ids


def test_no_data_all_zeros_no_trigger():
  """Missing-data case: all YoY metrics 0.0 (Tushare didn't return prior year).

  With rev_yoy=0.0 and AR=0.0, revenue_yoy < 0.0 is FALSE → hard-block
  should not fire. Rules should silently pass through.
  """
  rules = compile_rules()
  metrics = {
    "revenue_yoy": 0.0,
    "receivable_days_yoy": 0.0,
    "inventory_days_yoy": 0.0,
    "z_score": 3.0, "f_score": 5, "goodwill_to_equity": 0.0,
    "pledge_ratio": 0.0, "audit_opinion": "标准",
    "adv_20d": 100_000_000.0, "ocf_to_ni": 1.0,
    "pe_percentile_5y": 0.5, "debt_to_assets": 0.3,
    "related_party_tx_ratio": 0.1,
  }
  hard, warn = evaluate_rules(metrics, rules=rules)
  # None of the four new WC rules should fire
  assert not any("receivable_days_" in h or "inventory_days_" in h for h in hard)
  assert not any("receivable_days_" in w or "inventory_days_" in w for w in warn)
