"""SW (申万) industry classification — Tushare-backed membership cache.

Provides a sync lookup from KG-canonical industry name → list of A-share
companies belonging to the matching SW L2/L3 industry. Used by Path A in
Stage 2 to ground supply-chain candidates in a real industry classification
(in addition to seed KG and web research).

The full SW membership table is fetched once via `index_member_all` per SW
L1 root, then persisted to `data/cache/sw_membership.parquet`. Reload happens
weekly via the same `weekly_ingest_kg` cron (see scripts/).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Iterable

import polars as pl

from growthstock.config import DATA_DIR
from growthstock.utils.logger import logger


_CACHE = DATA_DIR / "cache" / "sw_membership.parquet"

# SW L1 roots that contain most of the technology / industrial / pharma
# universe we care about. Tushare gives us 1 call per L1 root.
SW_L1_ROOTS: list[str] = [
  "801010.SI",   # 农林牧渔
  "801030.SI",   # 基础化工
  "801040.SI",   # 钢铁
  "801050.SI",   # 有色金属
  "801080.SI",   # 电子
  "801110.SI",   # 家用电器
  "801120.SI",   # 食品饮料
  "801130.SI",   # 纺织服饰
  "801140.SI",   # 轻工制造
  "801150.SI",   # 医药生物
  "801160.SI",   # 公用事业
  "801170.SI",   # 交通运输
  "801180.SI",   # 房地产
  "801200.SI",   # 商贸零售
  "801210.SI",   # 社会服务
  "801230.SI",   # 综合
  "801710.SI",   # 建筑材料
  "801720.SI",   # 建筑装饰
  "801730.SI",   # 电力设备
  "801740.SI",   # 国防军工
  "801750.SI",   # 计算机
  "801760.SI",   # 传媒
  "801770.SI",   # 通信
  "801780.SI",   # 银行
  "801790.SI",   # 非银金融
  "801880.SI",   # 汽车
  "801890.SI",   # 机械设备
  "801950.SI",   # 煤炭
  "801960.SI",   # 石油石化
  "801970.SI",   # 环保
  "801980.SI",   # 美容护理
]


# Manual map: KG canonical name → list of SW L2 / L3 names that materially
# overlap. Source of truth for Path A's "what SW industries belong to a
# KG theme" question. Keep names exactly as Tushare returns them.
_KG_TO_SW: dict[str, list[str]] = {
  "半导体": ["半导体", "半导体设备", "集成电路", "分立器件", "数字芯片设计", "模拟芯片设计"],
  "半导体封测": ["半导体", "集成电路封测"],
  "光模块": ["光学元件", "其他电子Ⅱ", "光学光电子"],
  "CPO / 数据中心": ["光学元件", "通信设备", "IT服务Ⅱ"],
  "PCB": ["印制电路板"],
  "IGBT / 功率半导体": ["分立器件", "半导体"],
  "SiC / 第三代半导体": ["半导体", "分立器件", "半导体材料"],
  "光刻胶 / 半导体材料": ["半导体材料", "电子化学品Ⅲ"],
  "大硅片 / 半导体硅片": ["半导体材料"],
  "电子特气 / 半导体气体": ["工业气体", "非金属材料Ⅱ"],
  "国产GPU / 算力芯片": ["数字芯片设计", "集成电路"],
  "HBM / 先进存储": ["集成电路", "数字芯片设计"],
  "传感器": ["其他电子Ⅱ", "集成电路", "电子零部件制造"],
  "元器件 (电子上游)": ["被动元件", "电子零部件制造", "其他电子Ⅱ"],
  "折叠屏 / 柔性显示": ["面板", "光学光电子"],
  "XR / AR-VR 硬件": ["消费电子零部件及组装", "其他电子Ⅱ"],
  "AIoT": ["其他电子Ⅱ", "电子零部件制造", "通信设备"],
  "智能座舱": ["汽车零部件", "其他电子Ⅱ"],
  "汽车智能化": ["汽车零部件", "其他电子Ⅱ"],
  "智能驾驶 (扩展)": ["汽车零部件", "其他电子Ⅱ"],
  "800V 高压平台 / 新能源车电控": ["汽车零部件", "分立器件"],
  "一体压铸 / 巨型压铸": ["汽车零部件", "金属新材料"],
  "电池": ["电池", "电池化学品"],
  "固态电池": ["电池", "电池化学品"],
  "钠离子电池": ["电池", "电池化学品"],
  "钒电池 / 液流电池": ["电池", "金属新材料"],
  "储能": ["电池", "电网设备"],
  "电池回收 / 锂资源回收": ["金属新材料", "电池"],
  "光伏": ["光伏设备", "光伏辅材"],
  "风电": ["风电零部件"],
  "海上风电 / 海工装备": ["风电零部件", "海洋装备Ⅱ", "船舶制造"],
  "氢能 / 燃料电池": ["电池", "电力设备", "工业气体"],
  "可控核聚变": ["其他电源设备Ⅱ", "电网设备", "半导体材料"],
  "特高压": ["电网设备", "电机Ⅱ"],
  "智能电网 / 配网": ["电网设备", "电力"],
  "5G-A / 通信": ["通信设备", "通信工程及服务"],
  "卫星互联网": ["通信设备", "航天装备Ⅱ"],
  "商业航天 / 火箭卫星": ["航天装备Ⅱ", "通信设备", "航空装备Ⅱ"],
  "低空经济": ["航空装备Ⅱ", "其他运输设备Ⅱ"],
  "eVTOL / 飞行汽车": ["航空装备Ⅱ", "汽车零部件"],
  "军工电子": ["航空装备Ⅱ", "其他军工Ⅱ", "兵器兵装Ⅱ", "地面兵装"],
  "稀土永磁": ["稀土", "金属新材料"],
  "钨钼 / 小金属": ["小金属", "稀有金属"],
  "化工新材料": ["化学制品", "化学纤维", "金属新材料"],
  "氟化工 / 含氟材料": ["氟化工", "化学制品"],
  "PEEK / 高分子材料": ["化学制品", "化学纤维"],
  "碳纤维 / 高性能纤维": ["化学纤维", "金属新材料"],
  "创新药 (CXO)": ["医疗服务", "化学制药"],
  "脑机接口": ["医疗器械", "其他电子Ⅱ"],
  "IVD / 体外诊断": ["医疗器械"],
  "GLP-1 / 减肥药 / 慢病药物": ["化学制药", "生物制品Ⅱ", "医疗服务"],
  "合成生物": ["生物制品Ⅱ", "化学制品", "医疗服务"],
  "医美": ["医疗服务", "化妆品"],
  "宠物经济": ["饲料", "中药Ⅱ", "化学制药"],
  "国产软件 / 鸿蒙生态": ["软件开发", "IT服务Ⅱ"],
  "IDC / 算力中心": ["IT服务Ⅱ", "通信设备"],
  "数字货币 / 算力": ["软件开发", "IT服务Ⅱ"],
  "量子计算": ["半导体", "通信设备", "软件开发"],
  "机器人": ["自动化设备", "汽车零部件", "通用设备"],
  "人形机器人": ["自动化设备", "电机Ⅱ", "传感器"],
  "机器视觉": ["其他电子Ⅱ", "自动化设备", "软件开发"],
  "工业母机 / 数控机床": ["机床工具", "自动化设备"],
  "激光设备": ["激光设备", "自动化设备"],
  "3D 打印": ["其他专用设备", "自动化设备"],
  "轨道交通": ["轨交设备Ⅱ", "通用设备"],
  # V7 — AGI / Agent / 具身智能细分
  "AGI 基础大模型 / 训练": ["软件开发", "IT服务Ⅱ", "通信设备"],
  "智能体 Agent / 工作流": ["软件开发", "IT服务Ⅱ"],
  "多模态 AIGC / 内容生成": ["游戏Ⅱ", "影视院线", "数字媒体", "软件开发"],
  "具身智能 / AI 机器人算法": ["软件开发", "自动化设备", "其他电子Ⅱ"],
  "数据要素 / AI 训练数据": ["软件开发", "IT服务Ⅱ"],
  # V8 — 财经重点缺口
  "油气勘探 / 页岩气": ["油服工程", "炼油化工", "油气开采Ⅱ"],
  "煤化工 / 现代煤化工": ["化学制品", "煤炭开采", "炼焦"],
  "锂电隔膜 / 铜箔 / 铝箔": ["电池", "金属新材料", "电池化学品"],
  "数字人民币 / 跨境支付": ["软件开发", "IT服务Ⅱ", "金融科技"],
  "中药创新药": ["中药Ⅱ", "化学制药", "医疗服务"],
  "海军装备 / 军船": ["船舶制造", "海洋装备Ⅱ", "航海装备Ⅱ", "其他军工Ⅱ"],
  "工业互联网 / IIoT": ["软件开发", "IT服务Ⅱ", "自动化设备"],
  "协作机器人": ["自动化设备", "通用设备", "电机Ⅱ"],
  "量子通信": ["通信设备", "通信工程及服务", "软件开发"],
  # V9 — 剩余 8 个主题
  "玻纤 / 风电叶片基础": ["玻璃玻纤", "非金属材料Ⅱ", "化学纤维"],
  "钛合金 / 高端钛材": ["金属新材料", "稀有金属", "小金属"],
  "装配式建筑 / 钢结构": ["钢结构", "房屋建设Ⅱ", "建筑装修"],
  "智慧城市 / 城市更新": ["软件开发", "IT服务Ⅱ", "房屋建设Ⅱ"],
  "跨境电商 / 出海消费": ["商业物业经营", "互联网电商", "其他社会服务", "饰品"],
  "农业种业 / 转基因": ["种植业", "饲料"],
  "抽水蓄能 / 大型储能": ["水力发电", "电网设备", "电力"],
  "区块链 / Web3": ["软件开发", "IT服务Ⅱ", "金融科技"],
}


def kg_to_sw_industries(kg_industry: str) -> list[str]:
  """KG-canonical name → list of SW L2/L3 industry names. Empty if unmapped."""
  return list(_KG_TO_SW.get(kg_industry, []))


# SW-L3 names that look granular enough to imply a real main-business match
# (heuristic: names containing one of these stems are treated as L3 even when
# the mapping interleaves L2/L3 strings). Kept conservative — false negatives
# fall through to the L2 bucket at 0.5 main_business_match.
_L3_HINT_TOKENS = (
  "芯片", "封测", "光刻", "气体", "硅片", "PCB", "印制",
  "化学品", "材料", "元件", "光学", "电池", "光伏", "风电",
  "零部件", "稀土", "永磁", "传感", "数控", "机床", "激光",
)


def kg_to_sw_l3_set(kg_industry: str) -> set[str]:
  """Subset of the KG→SW mapping that we treat as L3-level (granular) matches.

  Falls back to the full set when the heuristic can't tell L2 from L3 — this
  is safe because the L2 fallback in Path A still discounts the match.
  """
  raw = _KG_TO_SW.get(kg_industry, [])
  l3_like = {n for n in raw if any(tok in n for tok in _L3_HINT_TOKENS)}
  return l3_like if l3_like else set(raw)


def is_sw_cache_fresh(*, max_age_days: int = 30) -> bool:
  if not _CACHE.exists():
    return False
  import time
  age_days = (time.time() - _CACHE.stat().st_mtime) / 86400
  return age_days < max_age_days


def refresh_sw_membership(pro=None, *, force: bool = False) -> int:
  """Pull SW L1 → L2 → L3 → companies from Tushare and persist to parquet.

  Returns total row count written. Skips if cache fresh and not forced.
  """
  if not force and is_sw_cache_fresh(max_age_days=30):
    logger.info("SW membership cache fresh — skipping refresh")
    return _row_count_cached()
  if pro is None:
    import tushare as ts
    from growthstock.config import get_settings
    ts.set_token(get_settings().tushare_token)
    pro = ts.pro_api()
  import pandas as pd

  frames: list[pd.DataFrame] = []
  for code in SW_L1_ROOTS:
    try:
      df = pro.index_member_all(l1_code=code)
      if df is not None and not df.empty:
        frames.append(df)
        logger.debug(f"  SW L1={code}: {len(df)} rows")
    except Exception as exc:
      logger.warning(f"SW pull failed for {code}: {exc}")
  if not frames:
    return 0
  full = pl.from_pandas(pd.concat(frames, ignore_index=True))
  # Keep only currently active members
  full = full.filter(pl.col("out_date").is_null())
  _CACHE.parent.mkdir(parents=True, exist_ok=True)
  full.write_parquet(_CACHE)
  logger.info(f"SW membership cache refreshed: {full.height} active rows → {_CACHE}")
  return full.height


def _row_count_cached() -> int:
  try:
    return pl.read_parquet(_CACHE).height
  except Exception:
    return 0


def lookup_members(sw_industries: Iterable[str]) -> pl.DataFrame:
  """Return ts_code / name / l2_name / l3_name rows for the requested SW industries.

  Match is OR across `sw_industries` against either `l2_name` or `l3_name`.
  Empty DataFrame if cache missing or no matches.
  """
  if not _CACHE.exists():
    return pl.DataFrame()
  try:
    df = pl.read_parquet(_CACHE)
  except Exception:
    return pl.DataFrame()
  wanted = [s for s in sw_industries if s]
  if not wanted:
    return pl.DataFrame()
  mask = pl.col("l2_name").is_in(wanted) | pl.col("l3_name").is_in(wanted)
  return df.filter(mask).select(["ts_code", "name", "l2_name", "l3_name"]).unique()


def members_for_kg(kg_industry: str) -> pl.DataFrame:
  """Convenience: KG industry → DataFrame of SW members."""
  return lookup_members(kg_to_sw_industries(kg_industry))
