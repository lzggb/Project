# GrowthStock 📈

> Quantamental stock recommendation system for A-shares.
> **Stage 0** Early Signal Radar → **Stage 1** Hotspot Engine → **Fusion** →
> **Stage 2** Supply Chain → **Stage 3** Scoring → **Stage 4** Risk & Portfolio

Built on LangGraph for stateful, parallel, checkpointed multi-agent orchestration.

## 架构

```
┌─────────────────────────────────────────────┐
│ Stage 0 早期信号雷达                          │
│  policy / research_visit / overseas /        │
│  tender / customs   → emerging_industries    │
├─────────────────────────────────────────────┤
│ Stage 1 热门识别引擎                          │
│  7 quant factors (momentum/capital/...) +    │
│  5-agent LLM Council  → hot_industries       │
├─────────────────────────────────────────────┤
│ Fusion: validated / emerging /                │
│         double-confirmed   →  fused pool      │
├─────────────────────────────────────────────┤
│ Stage 2 供应链映射                            │
│  KG + 概念板块 + LLM 抽取 → upstream 候选     │
├─────────────────────────────────────────────┤
│ Stage 3 多因子打分                            │
│  exposure / elasticity / moat / growth        │
│    → scored_upstreams                         │
├─────────────────────────────────────────────┤
│ Stage 4 风控 + 组合                           │
│  red-line 过滤 + Black-Litterman → final_picks │
└─────────────────────────────────────────────┘
```

## 安装

```bash
uv venv
uv pip install -e ".[dev]"
cp .env.example .env
# fill in ANTHROPIC_API_KEY (optional TUSHARE_TOKEN)
```

## 使用

程序入口是 `growthstock`,共 5 个子命令。任意命令加 `--help` 查看全部参数。

### 快速上手

首次使用推荐顺序:

```bash
growthstock ingest-boards          # 1. 先建供应链知识图谱(持久化快照)
growthstock run --no-council       # 2. 快速跑一遍(跳过 LLM,秒级)
growthstock run --as-of 2026-06-10 # 3. 完整跑(含 LLM Council,会产生 API 费用)
```

### `run` — 运行完整管道(最常用)

流程:`Stage 0 + Stage 1 → Fusion → Stage 2 → Stage 3 → Stage 4`

```bash
# 完整管道
growthstock run --as-of 2026-06-10

# 只跑量化因子,跳过 LLM Council(最快)
growthstock run --no-council

# 分阶段开关(可组合)
growthstock run --no-stage0    # 跳过早期信号雷达
growthstock run --no-stage2    # 跳过供应链映射
growthstock run --no-stage3    # 跳过多因子打分
growthstock run --no-stage4    # 跳过风控 + 组合

# 行业过滤
growthstock run --exclude 白酒 --exclude 银行
growthstock run --include-industry 光模块 --include-industry 电池

# 数量控制
growthstock run --top-industry 5 --top-final 10
```

### `ingest-boards` — 拉取概念板块成分股(推荐)

从东财/同花顺概念板块映射到 KG,比 web 抓取更快更准。

```bash
growthstock ingest-boards                                # 全部映射板块
growthstock ingest-boards -b 人形机器人 -b CPO --concurrency 3
```

### `ingest` — Web 搜索 → LLM 抽取 → 写入 KG

```bash
growthstock ingest -i 光模块 -i 固态电池 --per-query 8 --max-articles 6
```

### `backtest` — 滚动调仓回测

输出总收益 / 年化 / Sharpe / 最大回撤 / 信息比率等。默认 `--mock-llm`(确定性)。

```bash
growthstock backtest --start 2021-01-01 --end 2026-01-01 --freq monthly
growthstock backtest --start 2021-01-01 --end 2026-01-01 --freq quarterly --real-llm
```

### `monitor` — 复检已生成组合并告警

```bash
growthstock monitor --run-id run-2026-06-10-abc123 --as-of 2026-07-15
growthstock monitor --run-id <id> --webhook https://...   # 推送告警
```

## 测试

```bash
uv run pytest                          # all
uv run pytest tests/unit/test_factors.py -v
uv run pytest --cov                    # coverage
```

## 离线模式

无 `TUSHARE_TOKEN` 时,自动用确定性合成数据(seed 固定)跑通端到端流程,便于无网/无授权开发。

## 目录

```
src/growthstock/
├── state.py                    # Shared State (LangGraph)
├── graph.py                    # Main orchestrator
├── fusion.py                   # Stage0+Stage1 industry fusion
├── cli.py                      # Typer CLI
├── config.py                   # YAML + .env loader
├── schemas/                    # Pydantic models
├── tools/                      # market_data / llm_provider / cache / rag
├── utils/                      # logger / time_utils
└── stages/
    ├── stage0_radar/
    │   ├── radars/             # 5 radars
    │   ├── anomaly_detector.py
    │   ├── signal_interpreter.py    # LLM
    │   ├── resonance_scorer.py
    │   └── radar_graph.py
    └── stage1_hotspot/
        ├── factors/            # 7 factor modules
        ├── factor_synthesis.py
        ├── industry_aggregator.py
        ├── council/            # 5-agent LLM debate subgraph
        └── stage1_graph.py
```

## 路线图

- [x] Stage 0  Early Signal Radar (5 radars)
- [x] Stage 1  Hotspot Engine (7 factors + LLM Council)
- [x] Fusion + CLI demo
- [x] Stage 2  Supply chain mapping (KG + 概念板块 + LLM extraction)
- [x] Stage 3  Upstream company scoring (4 因子)
- [x] Stage 4  Risk health + portfolio optimization (Black-Litterman)
- [x] Backtest engine + attribution
- [x] Stage 5  Portfolio monitor + alerts
- [ ] FastAPI service + web UI
