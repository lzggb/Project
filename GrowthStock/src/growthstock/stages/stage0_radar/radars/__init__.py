"""Radar implementations. Each radar returns `list[RawSignal]` for a given as_of date."""

from growthstock.stages.stage0_radar.radars.customs_radar import scan_customs
from growthstock.stages.stage0_radar.radars.overseas_radar import scan_overseas
from growthstock.stages.stage0_radar.radars.policy_radar import scan_policy
from growthstock.stages.stage0_radar.radars.research_visit_radar import scan_research_visit
from growthstock.stages.stage0_radar.radars.tender_radar import scan_tender


RADAR_REGISTRY = {
  "policy": scan_policy,
  "research_visit": scan_research_visit,
  "overseas": scan_overseas,
  "tender": scan_tender,
  "customs": scan_customs,
}

__all__ = ["RADAR_REGISTRY"]
