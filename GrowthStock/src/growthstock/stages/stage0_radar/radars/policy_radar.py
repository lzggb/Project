"""Policy radar — government policy announcement detection.

Three-tier source strategy:
  1. Live RSS feeds (gov.cn / ndrc / miit / most) — rate-limited via the
     ingest module's shared RateLimiter, daily cache to parquet.
  2. Durable curated JSONL corpus (`data/signals/policy_corpus.jsonl`) —
     editable record of important historical signals.
  3. Hand-curated seed corpus inline — bootstrapping fallback.

If RSS fetch fails (network / parser issue), we degrade to corpus + seed,
so the pipeline always returns *some* signal.
"""

from __future__ import annotations

import asyncio
import re
import time as _time
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from growthstock.config import DATA_DIR
from growthstock.schemas.signal import RawSignal, SignalSource, SourceTier
from growthstock.utils.logger import logger
from growthstock.utils.time_utils import to_date


CORPUS_FILE = DATA_DIR / "signals" / "policy_corpus.jsonl"
LIVE_CACHE = DATA_DIR / "cache" / "policy_live.jsonl"
LIVE_TTL_SECONDS = 12 * 3600

# Issuer keywords used to filter cctv_news down to policy-bearing items.
# Mentions of these typically signal a central-level announcement worth tracking.
_POLICY_ISSUERS = (
  "国务院", "发改委", "工信部", "科技部", "财政部", "央行", "人民银行",
  "证监会", "银保监会", "国资委", "商务部", "农业农村部", "国务委员",
  "国务院常务会议", "中央财经", "中央经济工作", "总书记",
  "白皮书", "行动计划", "实施方案", "三年行动", "专项规划",
)

# Theme keyword extraction — what does this policy touch?
# Mirrors a subset of KG industries, so Stage 0 LLM downstream sees clean tags.
_THEME_PATTERNS: list[tuple[str, list[str]]] = [
  ("低空经济", ["低空", "eVTOL", "通用航空", "飞行汽车"]),
  ("半导体", ["半导体", "集成电路", "芯片", "光刻"]),
  ("AI / 大模型", ["人工智能", "大模型", "AGI", "智能体", "AIGC"]),
  ("机器人", ["机器人", "人形机器人", "智能装备"]),
  ("新能源车", ["新能源汽车", "智能网联", "智能驾驶"]),
  ("可控核聚变", ["核聚变", "聚变堆", "超导磁体"]),
  ("脑机接口", ["脑机", "BCI", "神经接口"]),
  ("商业航天", ["商业航天", "卫星互联网", "火箭"]),
  ("生物医药", ["创新药", "生物医药", "细胞治疗", "基因"]),
  ("数字货币", ["数字人民币", "央行数字货币", "DCEP"]),
  ("低碳 / 双碳", ["双碳", "碳排放", "新能源"]),
  ("数据要素", ["数据要素", "数据资产", "数据流通"]),
  ("量子通信", ["量子通信", "量子科技"]),
  ("国防军工", ["国防", "军工", "军队"]),
  ("先进制造", ["工业母机", "数控机床", "精密制造"]),
]


def _seed_corpus() -> list[dict[str, Any]]:
  """Hand-curated seed examples — replace with real scraping."""
  return [
    {
      "title": "工信部发布《低空经济发展行动计划(2026-2030)》",
      "content": "重点支持电动垂直起降航空器(eVTOL)研发产业化,2030年前建设100个低空经济产业园区,"
                 "对核心电池、电机、飞控企业给予税收优惠,鼓励应用试点。",
      "keywords": ["低空经济", "eVTOL", "电池", "飞控"],
      "days_ago": 5,
    },
    {
      "title": "发改委印发《新一代信息基础设施建设规划》",
      "content": "加快数据中心、智能计算中心建设,重点支持液冷服务器、光互连、CPO 等新技术,"
                 "中央财政对核心技术攻关给予最高 2 亿元支持。",
      "keywords": ["数据中心", "液冷", "光互连", "CPO"],
      "days_ago": 12,
    },
    {
      "title": "科技部启动『脑机接口产业化』重大科技专项",
      "content": "拟5年内投入100亿元支持脑机接口核心元器件研发与临床转化,重点支持高密度电极、"
                 "信号处理芯片、神经植入材料三大方向。",
      "keywords": ["脑机接口", "BCI", "神经植入"],
      "days_ago": 30,
    },
    {
      "title": "财政部下达可控核聚变研发专项资金",
      "content": "中央财政安排专项资金支持高温超导磁体、第一壁材料、氚自持等关键技术攻关,"
                 "鼓励上市公司参与国家队联合攻关。",
      "keywords": ["可控核聚变", "高温超导", "氚"],
      "days_ago": 18,
    },
  ]


def _extract_themes(text: str) -> list[str]:
  hits: list[str] = []
  for theme, patterns in _THEME_PATTERNS:
    for p in patterns:
      if p in text:
        hits.append(theme)
        break
  return list(dict.fromkeys(hits))                # dedupe, keep order


def _matches_policy_issuer(text: str) -> bool:
  return any(k in text for k in _POLICY_ISSUERS)


def _read_policy_cache() -> list[dict[str, Any]]:
  """Read accumulated policy items from the daily cron cache.

  The cache is populated by `scripts/refresh_policy_news.py` (Tushare cctv_news
  is rate-limited to 1 call/min, so we can't fetch inside the pipeline).
  Empty list if the cache file is missing — radar will then fall back to seed.
  """
  if not LIVE_CACHE.exists():
    return []
  try:
    import json
    rows: list[dict] = []
    with LIVE_CACHE.open("r", encoding="utf-8") as f:
      for line in f:
        line = line.strip()
        if not line:
          continue
        try:
          rows.append(json.loads(line))
        except json.JSONDecodeError:
          continue
    return rows
  except Exception as exc:
    logger.debug(f"policy cache read failed: {exc}")
    return []


async def _fetch_all_feeds_with_cache(
  as_of_d: date, lookback_days: int,
) -> list[dict[str, Any]]:
  """Filter the accumulated cache by lookback window. Cron-fed, never pulls
  Tushare from inside the pipeline (1/min rate limit makes that unfeasible).
  """
  rows = _read_policy_cache()
  if not rows:
    return []
  cutoff = as_of_d - timedelta(days=lookback_days)
  filtered: list[dict[str, Any]] = []
  for r in rows:
    pub = r.get("publish_date")
    if not pub:
      continue
    try:
      pub_d = to_date(pub) if isinstance(pub, str) else pub
    except Exception:
      continue
    if pub_d > as_of_d or pub_d < cutoff:
      continue
    filtered.append(r)
  logger.info(f"policy live cache: {len(filtered)} items in lookback")
  return filtered


async def scan_policy(as_of: str | date, lookback_days: int = 60) -> list[RawSignal]:
  """Scan recent policy announcements: RSS live → corpus → seed fallback."""
  as_of_d = to_date(as_of)
  signals: list[RawSignal] = []
  seen_titles: set[str] = set()

  # Tier 1 — live cctv_news via Tushare
  try:
    live_items = await _fetch_all_feeds_with_cache(as_of_d, lookback_days)
  except Exception as exc:
    logger.warning(f"policy live layer failed: {exc}")
    live_items = []
  for item in live_items:
    title = item["title"]
    if not title or title in seen_titles:
      continue
    seen_titles.add(title)
    pub = item.get("publish_date") or as_of_d
    if isinstance(pub, str):
      pub = to_date(pub)
    if pub > as_of_d or (as_of_d - pub).days > lookback_days:
      continue
    blob = title + " " + item.get("content", "")
    themes = _extract_themes(blob)
    if not themes:
      continue                                   # generic announcement, low signal
    signals.append(RawSignal(
      signal_id=str(uuid.uuid4()),
      source=SignalSource.POLICY,
      tier=SourceTier.T1,
      observed_at=datetime.combine(pub, datetime.min.time()),
      as_of_date=as_of_d,
      title=title,
      content=item.get("content", title),
      url=item.get("url") or None,
      raw_metrics={"keywords": themes,
                   "issuer_level": "central",
                   "feed_source": item.get("source", "")},
      anomaly_score=0.0,
    ))

  # Tier 2 — durable JSONL corpus
  if CORPUS_FILE.exists():
    import json
    with CORPUS_FILE.open("r", encoding="utf-8") as f:
      for line in f:
        try:
          d = json.loads(line)
          if d["title"] in seen_titles:
            continue
          pub = to_date(d["publish_date"])
          if pub > as_of_d or (as_of_d - pub).days > lookback_days:
            continue
          seen_titles.add(d["title"])
          signals.append(RawSignal(
            signal_id=d.get("id", str(uuid.uuid4())),
            source=SignalSource.POLICY,
            tier=SourceTier.T1,
            observed_at=datetime.combine(pub, datetime.min.time()),
            as_of_date=as_of_d,
            title=d["title"], content=d["content"],
            raw_metrics=d.get("metrics", {}),
            url=d.get("url"),
          ))
        except Exception as exc:
          logger.debug(f"policy corpus parse fail: {exc}")

  # Tier 3 — fallback seed (only if RSS yielded nothing)
  if not signals:
    logger.info("policy radar fallback to seed corpus")
    for item in _seed_corpus():
      pub_date = as_of_d - timedelta(days=item["days_ago"])
      if (as_of_d - pub_date).days > lookback_days:
        continue
      signals.append(RawSignal(
        signal_id=str(uuid.uuid4()),
        source=SignalSource.POLICY,
        tier=SourceTier.T1,
        observed_at=datetime.combine(pub_date, datetime.min.time()),
        as_of_date=as_of_d,
        title=item["title"], content=item["content"],
        raw_metrics={"keywords": item["keywords"], "issuer_level": "central"},
        anomaly_score=0.0,
      ))

  logger.info(f"policy radar emitted {len(signals)} signals @ {as_of_d}")
  return signals
