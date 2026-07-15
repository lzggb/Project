"""Unit tests for industry fusion."""

from __future__ import annotations

from growthstock.fusion import fuse_industries
from growthstock.schemas import EmergingIndustry
from growthstock.schemas.industry import IndustryType


def _ei(name: str, score: float = 5.0) -> EmergingIndustry:
  return EmergingIndustry(industry=name, resonance_score=score,
                          thesis="test", confidence=0.7)


def test_double_confirmed_when_both_lists_overlap():
  meta = fuse_industries(hot=["电池", "光模块"], emerging=[_ei("电池")])
  battery = next(m for m in meta if m.industry == "电池")
  assert battery.type == IndustryType.DOUBLE_CONFIRMED
  assert battery.max_weight >= 0.20


def test_validated_when_hot_only():
  meta = fuse_industries(hot=["白酒"], emerging=[])
  liquor = next(m for m in meta if m.industry == "白酒")
  assert liquor.type == IndustryType.VALIDATED


def test_emerging_when_signal_only():
  meta = fuse_industries(hot=[], emerging=[_ei("脑机接口", score=10)])
  bci = next(m for m in meta if m.industry == "脑机接口")
  assert bci.type == IndustryType.EMERGING
  assert bci.max_weight <= 0.10
