"""Service layer — shared pipeline/backtest orchestration for CLI and API.

Keeps `cli.py` and `api/` free of graph-execution boilerplate so both surfaces
construct the same input state, stream the same messages, and apply the same
guard rails.
"""

from growthstock.services.backtest import BacktestConfig, run_backtest
from growthstock.services.pipeline import PipelineConfig, run_pipeline

__all__ = [
  "BacktestConfig",
  "PipelineConfig",
  "run_backtest",
  "run_pipeline",
]
