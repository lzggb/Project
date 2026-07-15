"""Background async task runner for pipeline runs.

Single-process design — asyncio tasks, no Celery. Suitable for solo/dev/MVP.
Replace with arq/celery later if scaling beyond one machine.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from growthstock.api.models import RunRequest
from growthstock.api.run_store import RunStore, get_run_store
from growthstock.api.serializer import serialize_pipeline_result
from growthstock.services import PipelineConfig, run_pipeline
from growthstock.utils.logger import logger


_active_tasks: dict[str, asyncio.Task] = {}


async def execute_run(run_id: str, req: RunRequest) -> None:
  """Run the full pipeline in the background and persist results."""
  store = get_run_store()
  store.mark_running(run_id)
  store.append_message(run_id, f"[boot] starting run {run_id}")
  t0 = time.time()

  try:
    cfg = PipelineConfig(
      as_of_date=req.as_of_date,
      top_industry=req.top_industry,
      top_final=req.top_final,
      exclude_industries=tuple(req.exclude_industries),
      force_include_industries=tuple(req.force_include_industries),
      enable_council=req.enable_council,
      enable_stage0=req.enable_stage0,
      enable_stage2=req.enable_stage2,
      enable_stage3=req.enable_stage3,
      enable_stage4=req.enable_stage4,
      run_id=run_id,
    )
    final_state: dict[str, Any] = await run_pipeline(
      cfg, on_message=lambda m: store.append_message(run_id, m),
    )

    duration = time.time() - t0
    payload = serialize_pipeline_result(final_state)
    store.mark_succeeded(run_id, payload, duration)
    store.append_message(run_id, f"[done] succeeded in {duration:.1f}s")
    logger.info(f"run {run_id} succeeded in {duration:.1f}s")
  except Exception as exc:
    import traceback
    duration = time.time() - t0
    tb = traceback.format_exc()
    store.mark_failed(run_id, repr(exc), duration)
    store.append_message(run_id, f"[error] {exc}")
    # Write each traceback frame as a separate message so the UI can show
    # the full stack and we can locate the bad file:line.
    for line in tb.strip().splitlines()[-15:]:
      store.append_message(run_id, f"[trace] {line}")
    logger.exception(f"run {run_id} failed")
  finally:
    _active_tasks.pop(run_id, None)


def submit_run(run_id: str, req: RunRequest, *, store: RunStore | None = None) -> asyncio.Task:
  """Schedule an asyncio task. Returns the task handle."""
  task = asyncio.create_task(execute_run(run_id, req))
  _active_tasks[run_id] = task
  return task


def is_active(run_id: str) -> bool:
  task = _active_tasks.get(run_id)
  return bool(task and not task.done())


def cancel_run(run_id: str) -> bool:
  """Cancel the in-flight task for a run if any. Returns True if cancelled."""
  task = _active_tasks.pop(run_id, None)
  if task and not task.done():
    task.cancel()
    return True
  return False
