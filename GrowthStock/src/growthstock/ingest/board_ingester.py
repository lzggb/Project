"""AkShare-based board ingester — authoritative supply-chain constituents.

Uses concept boards from 同花顺/东财 (which maintain industrial chain taxonomies)
to populate KG SupplyEdges directly — orders of magnitude faster and more
accurate than LLM-based extraction.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import polars as pl

from growthstock.kg import get_kg_store
from growthstock.kg.store import SupplyEdge
from growthstock.schemas import Evidence
from growthstock.utils.logger import logger


# Board name (THS / EM) → (KG industry, segment)
# Each entry: board_name → (kg_industry, segment_in_kg, default_strength)
BOARD_MAPPING: dict[str, tuple[str, str, float]] = {
  # 直接命名命中
  "人形机器人": ("人形机器人", "整机产业链", 0.85),
  "机器人概念": ("机器人", "整机产业链", 0.85),
  "储能":        ("储能", "整机产业链", 0.85),
  "锂电池概念":  ("电池", "锂电池", 0.85),
  "BC电池":      ("电池", "BC 电池", 0.85),
  "钒电池":      ("电池", "钒电池", 0.85),
  "燃料电池":    ("电池", "燃料电池", 0.85),
  "动力电池回收": ("电池", "电池回收", 0.75),
  "钠离子电池":  ("钠离子电池", "整电池", 0.85),
  "固态电池":    ("固态电池", "整电池", 0.85),
  "TOPCON电池":  ("光伏", "TOPCon 电池", 0.85),
  "钙钛矿电池":  ("光伏", "钙钛矿电池", 0.85),
  "光伏概念":    ("光伏", "整产业链", 0.85),
  "光热发电":    ("光伏", "光热发电", 0.75),
  "光纤概念":    ("光模块", "光纤光缆", 0.80),
  "光刻机":      ("半导体", "光刻机", 0.90),
  "光刻胶":      ("半导体", "光刻胶", 0.90),
  "第三代半导体": ("SiC / 第三代半导体", "整产业链", 0.90),
  "共封装光学(CPO)": ("CPO / 数据中心", "CPO", 0.90),
  "低空经济":    ("低空经济", "整产业链", 0.85),
  "可控核聚变":  ("可控核聚变", "整产业链", 0.85),
  "脑机接口":    ("脑机接口", "整产业链", 0.85),
  "稀土永磁":    ("稀土永磁", "永磁材料", 0.90),
  "医美概念":    ("医美", "整产业链", 0.85),
  "风电":        ("风电", "整产业链", 0.85),
  # 更多板块(可能命中)
  "AI算力":      ("数字货币 / 算力", "AI 算力", 0.90),
  "智能驾驶":    ("智能驾驶 (扩展)", "整产业链", 0.85),
  "汽车智能化":  ("汽车智能化", "整产业链", 0.85),
  "MCU芯片":     ("半导体", "MCU", 0.85),
  "MLCC":        ("元器件 (电子上游)", "MLCC", 0.90),
  "PCB概念":     ("PCB", "整产业链", 0.85),
  "服务器":      ("CPO / 数据中心", "AI 服务器", 0.85),
  "数据中心":    ("CPO / 数据中心", "数据中心", 0.85),
  "工业4.0":     ("机器人", "工业自动化", 0.75),
  "宠物经济":    ("宠物经济", "整产业链", 0.85),
  "化工新材料":  ("化工新材料", "整产业链", 0.80),
  "传感器":      ("传感器", "整产业链", 0.85),
  "卫星导航":    ("卫星互联网", "卫星导航", 0.80),
  "卫星通信":    ("卫星互联网", "卫星通信", 0.85),
  "5G概念":      ("5G-A / 通信", "5G 设备", 0.80),
  "云计算":      ("数字货币 / 算力", "云计算", 0.80),
  "激光器":      ("激光设备", "激光器", 0.90),
  "激光":        ("激光设备", "激光器", 0.85),
  "3D打印":      ("3D 打印", "整产业链", 0.85),
  "半导体":      ("半导体", "整产业链", 0.85),
  "氢能源":      ("电池", "氢能", 0.75),
  "高速连接器":  ("元器件 (电子上游)", "高速连接器", 0.85),
  "存储芯片":    ("半导体", "存储芯片", 0.85),
}


@dataclass
class BoardIngestStats:
  board: str
  industry: str
  segment: str
  found: int = 0
  written: int = 0
  unresolved: list[str] = field(default_factory=list)


def _normalize_ts_code(code: Any, name: str = "") -> str | None:
  """Convert various AkShare code forms to ts_code 'NNNNNN.SH/SZ/BJ'."""
  s = str(code or "").strip()
  if not s:
    return None
  if "." in s:
    return s.upper()
  if not s.isdigit() or len(s) != 6:
    return None
  prefix = s[:3]
  if prefix.startswith(("60", "68", "9")):
    return f"{s}.SH"
  if prefix.startswith(("00", "30")):
    return f"{s}.SZ"
  if prefix.startswith(("83", "87", "88")):
    return f"{s}.BJ"
  return None


async def _retry(callable_, *, retries: int = 6, delay: float = 3.0):
  """AkShare's remote endpoints randomly close connections — retry with backoff."""
  last_exc = None
  for attempt in range(retries):
    try:
      loop = asyncio.get_event_loop()
      return await loop.run_in_executor(None, callable_)
    except Exception as exc:
      last_exc = exc
      wait = delay * (1.6 ** attempt)
      logger.debug(f"akshare retry {attempt + 1}/{retries} after {wait:.1f}s: {exc}")
      await asyncio.sleep(wait)
  if last_exc:
    raise last_exc


async def list_concept_boards_ths() -> pl.DataFrame:
  """THS 概念板块 (name, code) — comprehensive Chinese industrial taxonomy."""
  import akshare as ak

  df = await _retry(ak.stock_board_concept_name_ths)
  return pl.from_pandas(df) if df is not None else pl.DataFrame()


async def fetch_board_cons_em(board_name: str) -> pl.DataFrame:
  """EM concept board constituents — returns DF with stock code + name."""
  import akshare as ak

  df = await _retry(lambda: ak.stock_board_concept_cons_em(symbol=board_name))
  return pl.from_pandas(df) if df is not None else pl.DataFrame()


async def fetch_board_cons_industry_em(board_name: str) -> pl.DataFrame:
  """EM industry board constituents."""
  import akshare as ak

  df = await _retry(lambda: ak.stock_board_industry_cons_em(symbol=board_name))
  return pl.from_pandas(df) if df is not None else pl.DataFrame()


async def ingest_one_board(
  board_name: str,
  *,
  industry: str | None = None,
  segment: str | None = None,
  strength: float | None = None,
  source: str = "concept",                     # concept | industry
  confidence: float = 0.85,
) -> BoardIngestStats:
  """Pull constituents of one board → write SupplyEdges, return stats."""
  if industry is None:
    mapping = BOARD_MAPPING.get(board_name)
    if mapping is None:
      logger.debug(f"no KG mapping for board '{board_name}', skipping")
      return BoardIngestStats(board=board_name, industry="", segment="")
    industry, segment, default_strength = mapping
    strength = strength if strength is not None else default_strength
  else:
    segment = segment or industry
    strength = strength if strength is not None else 0.85

  stats = BoardIngestStats(board=board_name, industry=industry, segment=segment)
  try:
    fetch_fn = fetch_board_cons_em if source == "concept" else fetch_board_cons_industry_em
    df = await fetch_fn(board_name)
  except Exception as exc:
    logger.warning(f"board fetch failed for {board_name}: {exc}")
    return stats
  if df.is_empty():
    return stats

  # AkShare returns columns: 代码 / 名称 / 最新价 / 涨跌幅 ...
  code_col = next((c for c in df.columns if c.endswith("代码")), None)
  name_col = next((c for c in df.columns if c == "名称" or c.endswith("名称")), None)
  if code_col is None or name_col is None:
    logger.warning(f"unexpected columns for {board_name}: {df.columns}")
    return stats

  store = get_kg_store()
  today = date.today()
  doc_id = f"board::{source}::{board_name}::{today.isoformat()}"
  for row in df.iter_rows(named=True):
    raw_code = row.get(code_col)
    raw_name = row.get(name_col) or ""
    ts_code = _normalize_ts_code(raw_code, raw_name)
    if not ts_code:
      stats.unresolved.append(f"{raw_code}|{raw_name}")
      continue
    stats.found += 1

    edge = SupplyEdge(
      upstream_ts_code=ts_code,
      upstream_name=raw_name,
      downstream_industry=industry,
      segment=segment,
      strength=strength,
      confidence=confidence,
      valid_from=today,
      valid_to=None,
      evidence=[Evidence(
        source_type="research_report",                  # treat as authoritative
        doc_id=doc_id,
        quote=(f"{raw_name} 属于「{board_name}」"
               f"({source} 板块) 成分股。"),
        publish_date=today,
        url=f"https://q.10jqka.com.cn/{ts_code}" if "10jqka" in board_name else None,
        extracted_by="rule",
      )],
      extraction_methods=[f"board_{source}"],
    )
    store.upsert_supply(edge)
    stats.written += 1

  logger.info(
    f"board[{source}] {board_name} → KG industry='{industry}' segment='{segment}': "
    f"{stats.found} found, {stats.written} written"
  )
  return stats


async def ingest_all_mapped_boards(
  *, concurrency: int = 3,
) -> list[BoardIngestStats]:
  """Iterate BOARD_MAPPING and ingest all concept boards in parallel batches."""
  sem = asyncio.Semaphore(concurrency)

  async def _one(name: str) -> BoardIngestStats:
    async with sem:
      try:
        return await ingest_one_board(name, source="concept")
      except Exception as exc:
        logger.warning(f"board {name} crashed: {exc}")
        return BoardIngestStats(board=name, industry="", segment="")

  return await asyncio.gather(*[_one(b) for b in BOARD_MAPPING])
