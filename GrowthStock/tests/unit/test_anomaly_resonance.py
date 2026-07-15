"""Unit tests for Stage 0 anomaly detection + resonance scoring."""

from __future__ import annotations

import uuid
from datetime import date, datetime

import pytest

from growthstock.schemas.signal import (
  IndustryImpact,
  InterpretedSignal,
  RawSignal,
  SignalSource,
  SourceTier,
)
from growthstock.stages.stage0_radar.anomaly_detector import (
  composite_anomaly,
  cusum_detect,
  filter_signals,
  zscore_anomaly,
)
from growthstock.stages.stage0_radar.resonance_scorer import score_emerging_industries


def _make_raw(source: SignalSource, score: float = 3.0) -> RawSignal:
  return RawSignal(
    signal_id=str(uuid.uuid4()),
    source=source,
    tier=SourceTier.T1,
    observed_at=datetime(2026, 6, 10),
    as_of_date=date(2026, 6, 10),
    title="test",
    content="test signal",
    raw_metrics={},
    anomaly_score=score,
  )


def test_zscore_anomaly_basic():
  values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
  assert zscore_anomaly(values, 11) > 1.0
  assert zscore_anomaly(values, 5) == pytest.approx(0.0, abs=0.5)


def test_cusum_detects_upshift():
  values = [1] * 10 + [5] * 5
  assert cusum_detect(values, k=0.5) > 0


def test_composite_anomaly_monotonic():
  low = composite_anomaly(z=1.0, cusum=1.0, recency_days=30)
  high = composite_anomaly(z=5.0, cusum=10.0, recency_days=0)
  assert high > low


def test_filter_signals_drops_below_threshold():
  signals = [_make_raw(SignalSource.RESEARCH_VISIT, 0.3),
             _make_raw(SignalSource.RESEARCH_VISIT, 5.0)]
  kept = filter_signals(signals)
  assert len(kept) == 1
  assert kept[0].anomaly_score >= 2.0


def test_resonance_requires_multiple_sources():
  imp_a = IndustryImpact(industry="电池", thesis="x", lag_months=6, strength=0.8)
  sig1 = InterpretedSignal(
    signal_id="1", source=SignalSource.POLICY, as_of_date=date(2026, 6, 10),
    summary="政策利好电池", first_order=[imp_a], confidence=0.8,
    raw_signal=_make_raw(SignalSource.POLICY),
  )
  # Same industry but only 1 source → should be dropped (min_sources_required=2)
  result = score_emerging_industries([sig1], as_of="2026-06-10")
  assert all(ei.industry != "电池" or len(ei.signal_source_counts) >= 2 for ei in result)


def test_resonance_combines_two_sources():
  imp = IndustryImpact(industry="光模块", thesis="x", lag_months=3, strength=0.9)
  s1 = InterpretedSignal(
    signal_id="a", source=SignalSource.OVERSEAS, as_of_date=date(2026, 6, 10),
    summary="英伟达 GTC", first_order=[imp], confidence=0.85,
    raw_signal=_make_raw(SignalSource.OVERSEAS),
  )
  s2 = InterpretedSignal(
    signal_id="b", source=SignalSource.TENDER, as_of_date=date(2026, 6, 5),
    summary="光模块大单", first_order=[imp], confidence=0.8,
    raw_signal=_make_raw(SignalSource.TENDER),
  )
  out = score_emerging_industries([s1, s2], as_of="2026-06-10")
  matches = [ei for ei in out if ei.industry == "光模块"]
  assert matches, "光模块 with 2 sources should pass resonance gate"
  assert matches[0].resonance_score > 0
