# Stage 3 优化基线快照

> **冻结日期**：2026-06-26
> **目的**：在 Stage 3 优化前记录当前状态。后续改动都与此对比。
> **作用范围**：仅 Stage 3（多因子评分），不动 Stage 0/1/2/4。

## 1. Stage 3 链路定位

```
INPUT  ← upstream_candidates[]: 来自 Stage 2 (已验证真上游 + 量化关系强度)

  PROCESS:
    ├─ data_prep (拉财务 + 行业景气 + regime)
    ├─ factor_and_score
    │   ├─ compute_exposure       (relation_strength × business_exposure × growth)
    │   ├─ compute_elasticity     (Huber β regression)
    │   ├─ compute_moat           (HHI + GM + RD + qualitative)
    │   ├─ compute_growth         (CAGR + capex + capacity)
    │   ├─ compute_valuation_room (PE percentile + relative PE)
    │   ↓
    │   cross_sectional_normalize (industry-level rank blend)
    │   ↓
    │   composite_score (per-profile weighted sum)
    └─ ranker (全局 + 行业内 rank)

OUTPUT → scored_upstreams[]: 给 Stage 4 用
```

## 2. 当前 KPI 估计

| KPI | 估计值 | 评价 |
|-----|-------|------|
| **Top 10 vs Top 50 收益差** | 5-8% | 区分度偏弱（应 ≥15%）|
| **Hit Rate** | 50-60% | 选对方向能力一般 |
| **因子 IC 历史** | 无 | 没有 IC 跟踪基础 |
| **因子相关性矩阵** | 未检测 | exposure ↔ Stage 2 信号严重重复 |

## 3. 基线代码引用

### 3.1 Exposure 公式（核心问题）
`factors/exposure.py:69`
```python
raw = candidate.relation_strength * biz_pct * (1.0 + growth)
score = 1.0 / (1.0 + math.exp(-4.0 * (raw - 0.4)))
```
- 直接消费 Stage 2 的 `relation_strength`，无增量信息
- 缺少"公司增长 vs 行业增长"对比

### 3.2 Elasticity R² 阈值
`configs/stage3.yaml:156-159`
```yaml
sw_only_gate:
  enabled: true
  min_r2: 0.05      # 5% R² ≈ 随机相关
  min_beta: 0.30
```
- N=6-12 季度 + 5% R² 统计学上无意义

### 3.3 因子注册
`factors/__init__.py`
```python
FACTOR_REGISTRY = {
  "exposure": compute_exposure,
  "elasticity": compute_elasticity,
  "moat": compute_moat,
  "growth": compute_growth,
}
# Note: valuation_room 在 stage3_graph 单独调用，未注册
# 缺：momentum_confirmation 因子
```

### 3.4 Weight Profiles
`configs/stage3.yaml:4-82`
- 5 个 profile: tech / cyclic / consumer / pharma / default
- 缺：military / medical_device / new_energy

### 3.5 ScoredUpstream Schema
`schemas/scoring.py:18-58`
- 5 个 FactorScoreDetail 字段
- 缺：`momentum_score`, `valuation_ceiling_signal`

## 4. 回测参考线（Stage 2 W1 完成后的最佳）

### 2024 H2
```
BASELINE: Sharpe 2.96 / Total +14.74% / MDD 8.14%
OPT:      Sharpe 6.49 / Total +49.94% / MDD 9.58%   Δ +3.53
```

### 2026 H1
```
BASELINE: Sharpe 1.80 / Total +8.18% / MDD 8.78%
OPT:      Sharpe 2.37 / Total +11.00% / MDD 7.03%   Δ +0.56
```

→ **这是 Stage 3 W1 优化的"出发点"。任何 Stage 3 改动只验证 OPT 端 KPI**。

## 5. Stage 3 优化路线图

```
Week 1: #1 + #2 + #9             ← 拓扑准确性奠基
  ├─ #1: Exposure 重定义 (2d)
  ├─ #2: Elasticity R² 阈值 (0.5d)
  └─ #9: 动量加速度因子 (1.5d)
  预期: +0.7~1.3 Sharpe

Week 2: #3 + #4                  ← 个性化优化
  ├─ #3: Moat 比例差异化
  └─ #4: 新 profile (军工/医疗/新能源)
  预期: +0.4~0.7 Sharpe

Week 3: #5 + #7                  ← 与 Stage 4 联动
  ├─ #5: Valuation 传 Stage 4
  └─ #7: Growth 加现金流质量
  预期: +0.5~0.8 Sharpe
```

## 6. 实施约束

- ❌ 不动 Stage 0/1/2/4
- ❌ 不动 LLM provider / regime detector
- ✅ 可扩 ScoredUpstream schema
- ✅ 可扩 stage3.yaml 配置
- ✅ 可新增 factors/momentum.py 等

## 7. 锁定的当前文件

```
src/growthstock/stages/stage3_scoring/
  ├─ stage3_graph.py    (506 lines)
  ├─ data_prep.py       (307 lines)
  ├─ composer.py        (92 lines)
  ├─ ranker.py          (67 lines)
  ├─ profile_selector.py (63 lines)
  ├─ qualitative_moat.py (152 lines)
  └─ factors/
      ├─ exposure.py        (91 lines)
      ├─ elasticity.py      (126 lines)
      ├─ moat.py            (102 lines)
      ├─ growth.py          (103 lines)
      └─ valuation_room.py  (239 lines)

src/growthstock/schemas/scoring.py  (92 lines)
configs/stage3.yaml                 (~190 lines)
```
