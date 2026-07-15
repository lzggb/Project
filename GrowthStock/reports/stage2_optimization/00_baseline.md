# Stage 2 优化基线快照

> **冻结日期**：2026-06-25
> **目的**：在 Stage 2 优化之前，记录当前状态作为 baseline。后续每个改动的"+/-"都与此对比。
> **作用范围**：仅 Stage 2（供应链映射），不含 Stage 0/1/3/4 改动。

---

## 1. Stage 2 链路定位（明确版本）

```
INPUT  ← fused_industries[]: 来自 Fusion (Stage 0 + Stage 1)
        │ Stage 2 ONLY 关心: 这些行业的上游公司是谁?

  PROCESS:
    ├─ preflight (KG reset + auto-discovery)
    ├─ dispatcher (per-industry fanout via Send)
    ├─ extract_per_industry  ────────────────────┐
    │   ├─ Path A: 财务 (Tushare)                  │
    │   ├─ Path B: 研报 LLM                        │ 三路并行
    │   └─ Path C: KG 推理                         │
    │   ↓                                          │
    │   cross_validate (融合三路)                   │
    │   ↓                                          │
    │   business_quality enrich (来自 Tushare 财务)  │
    │   ↓                                          │
    │   kg_writer (落到 KG)                        │
    ├─ aggregate (跨行业聚合 + multi_theme_bonus)
    └─ kg_snapshot (持久化)

OUTPUT → upstream_candidates[]: 给 Stage 3 用
```

## 2. 当前 KPI 估计（基线）

| 拓扑 KPI | 估计值 | 估计依据 |
|---------|-------|---------|
| **Precision** (真上游 / 候选总数) | ~70% | Path B LLM 已被发现幻觉 (~10-15%) + SW backfill 误匹配 (~15-20%) |
| **Recall** (找到 / 应找到) | ~50% | 仅一阶上游 + 横向 segment 覆盖 5-6 个/行业 (应该 12-15) |
| **Freshness** (变化到检测) | ~6 月+ | KG seed 静态; LLM 提取仅季度刷新 |
| **可解释性** (有 evidence trail) | ~40% | Path C/seed 边无 evidence; LLM 提取有 quote 但未交叉验证 |
| **覆盖深度** (segments/行业) | ~1.2 | 平均一阶,极少触达二阶 |

## 3. 关键代码引用（冻结快照）

### 3.1 Schema (`schemas/supply_chain.py`)

`UpstreamCandidate` 当前字段：

```python
# 核心
ts_code, name
upstream_segments: list[UpstreamSegment]
downstream_industry: str
relation_strength: float (0-1)
confidence: float (0-1)
evidence: list[Evidence]

# 元信息
discovered_from: list[str]           # ["financial_report","research_report","kg","seed"]
is_double_confirmed: bool            # n_sources >= 2
is_financial_verified: bool          # "financial_report" in sources
main_business_match: float | None    # 0-1, 主营匹配度

# 商业指标（已存在但被 Stage 3 拿去打分用）
business_exposure_pct, customer_concentration, market_share_pct,
orders_growth_yoy, capex_growth_yoy, rd_intensity,
domestic_replacement, growth_score, multi_theme_bonus

# M4 嵌套客户图
customer_ts_codes: list[str]
served_industries: list[str]

# 可读性
rationale: str
rationale_evidence_keys: list[str]
```

### 3.2 cross_validator (当前融合逻辑)

文件：`stages/stage2_supply/cross_validator.py:29-130`

```python
# 关系强度公式（当前）
base_strength = max(c.relation_strength for c in items)            # 取最大
bonus = sum(source_bonus.get(s, 0.0) for s in sources)             # 来源加分
bonus += step_bonus * max(0, len(sources) - 1)                     # 多源额外
strength = min(1.0, base_strength + bonus)
if main_business is not None:                                       # SW 匹配阻尼
  strength *= main_business

# 置信度公式（当前）
base_conf = max(c.confidence for c in items)
conf_bonus = 0.10 * (n_sources - 1) + (0.10 if financial else 0)
confidence = min(0.99, base_conf + conf_bonus)
```

**已知问题**（基线缺陷）：
1. ❌ `confidence` 仅基于源数量，不验证关系真实性 (B4 要解决)
2. ❌ `relation_strength` 是定性主观加成，无量化指标 (B1 要解决)
3. ❌ 三路融合假设独立，但实际上 Path A 数据可能进 Path B 上下文
4. ❌ multi_theme_bonus 直接修改 growth_score（应该是 Stage 3 的事）

### 3.3 stage2.yaml (基线配置)

关键参数：
```yaml
extraction.paths_enabled: [financial, research_llm, kg_inference]
extraction.retry.max_attempts: 3
financial_path.top_n_downstream_per_industry: 8
research_llm_path.reports_per_industry: 6
research_llm_path.max_companies_per_call: 12
cross_validation.source_bonus: {financial:0.20, research:0.10, seed:0.05, kg:0.05}
cross_validation.multi_source_step_bonus: 0.15
auto_discovery.max_industries_per_run: 3
auto_discovery.max_articles_per_industry: 2
kg_persistence.snapshot_after_run: false           # 当前回测中
kg_persistence.reset_before_run: false             # 当前回测中
output.top_n_per_industry: 30
output.min_confidence: 0.50
output.min_strength: 0.30
output.min_main_business_match: 0.3
output.min_growth_score: 0.0
```

### 3.4 文件规模
```
stage2_graph.py            412 lines
path_b_research.py         293 lines
path_a_financial.py        157 lines
cross_validator.py         130 lines
path_c_kg_inference.py      55 lines
kg_writer.py                49 lines
                          ───────
total                     ~1100 lines
```

## 4. 回测参考线（baseline 上的 OPT 表现）

来自上次"饱和版"双窗口验证（注意：此结果是 **Stage 0+1 优化** 的，Stage 2 完全未动）：

### 2024 H2（震荡→反弹）
```
BASELINE: Sharpe 2.52 / Total +14.10% / MDD 9.24%
OPT:      Sharpe 2.72 / Total +14.91% / MDD 8.85%   Δ +0.20
```

### 2026 H1（强势牛市）
```
BASELINE: Sharpe 2.66 / Total +12.27% / MDD 7.51%
OPT:      Sharpe 2.87 / Total +12.63% / MDD 6.46%   Δ +0.21
```

→ **这是 Stage 2 优化的"出发点"。任何 Stage 2 改动只验证 OPT 端 KPI 提升**。

## 5. Stage 2 优化路线图

```
Week 1: B4 + B1                  ← 拓扑准确性奠基
  ├─ B4: LLM 幻觉验证 (2d)
  └─ B1: 关系强度量化 (3d)
  KPI: Precision 70% → 88%

Week 2: A1 + A2                  ← 拓扑完整性扩展
  ├─ A1: 多阶图遍历 (2d)
  └─ A2: 横向 segment 扩展 (3d)
  KPI: Recall 50% → 80%

Week 3: C1 + D1 + E1             ← 时间正确性 + Schema
  ├─ C1: KG TTL + Point-in-time (2d)
  ├─ D1: Schema 扩充 (1d)
  └─ E1: 贝叶斯融合 (2d)
  KPI: 可解释性 40% → 100%

Week 4: B3 + D3 + B2 + D2 + C2   ← 表达力增强
```

## 6. 验证标准（每周 Week N 完成后）

每个 Week 完成必须满足：
1. ✅ `pytest tests/` 全部通过
2. ✅ 跑 2024 H2 + 2026 H1 双窗口对比，新 OPT vs **Stage 0+1 baseline OPT**（这里 baseline 不是真 BASELINE，而是上面 §4 的 OPT 表现）
3. ✅ KPI 测量：
   - Precision = 抽样 50 个候选,人工/自动校验真上游比例
   - Recall = 与第三方数据库（Wind 供应链）对比
   - Freshness = 提取时间 vs 数据源 publish_date 中位数
4. ✅ 输出延迟 ≤ baseline + 20%（性能不能大幅退化）

## 7. 实施约束

- ❌ 不动 Stage 0 / Stage 1 / Stage 3 / Stage 4 代码
- ❌ 不动 `business_quality.py`（这是 Stage 3 的工具）
- ❌ 不在 Stage 2 内做"评分"逻辑（growth_score / multi_theme_bonus 仅留作拓扑特征字段,Stage 3 决定如何用）
- ✅ 可以扩充 `UpstreamCandidate` schema（增字段不破坏 backward compat）
- ✅ 可以增加 `configs/stage2.yaml` 参数
- ✅ 可以新增 Stage 2 内部辅助模块
- ✅ 可以引入新数据源（如有必要）

## 8. 锁定的当前文件

下面文件在 Week 1 改动之前是基线版本：

```
src/growthstock/stages/stage2_supply/
  ├─ stage2_graph.py        (412 lines)
  ├─ cross_validator.py     (130 lines)
  ├─ kg_writer.py           (49 lines)
  └─ paths/
      ├─ path_a_financial.py    (157 lines)
      ├─ path_b_research.py     (293 lines)
      └─ path_c_kg_inference.py (55 lines)

src/growthstock/schemas/supply_chain.py  (85 lines)
configs/stage2.yaml                       (84 lines)
```

所有 Week 1 改动产生的代码差异，与上述 SHA 对比。
