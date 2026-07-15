# Stage 3 W1 失败实验归档

> **实验日期**：2026-06-26
> **状态**：❌ FAILED — 已全部回滚至 baseline
> **学到的教训**：评分函数细化在 LLM 噪声 + 数据稀疏环境下边际收益接近 0

## 1. 实验设计

基于资深基金经理审计，3 个高优先级改动一起做：

### 改动 #1: Exposure 重定义为"增量增长比"
原公式 `relation_strength × business_exposure × (1+growth)` 与 Stage 2 输出重复。
重新设计为 `sigmoid(5 × (company_growth_4q - industry_growth_4q)) × validity`。

### 改动 #2: Elasticity R² 阈值收紧
`min_r2` 0.05 → 0.15（5% R² 等同随机相关，提升到 15% 真实经济联系下界）。
`min_beta` 0.30 → 0.50。

### 改动 #9: 新增动量加速度因子
新 `factors/momentum.py`：捕捉 "5d 加速度 + 量能放大"，权重 0.06-0.08 (per profile)。

预期合计 +0.7~1.3 Sharpe。

## 2. 双窗口回测结果

### 2024 H2（震荡→反弹，4 期）
```
Metric                BASELINE    OPT (S3 W1)    Delta
Sharpe                 3.14        2.83          -0.31    ❌
Total return         +16.61%     +15.05%         -1.56%
Hit Rate                50%         25%          -25pp    ❌
Turnover                40%         29%          -11pp    ✅
MDD                    8.60%       9.10%         +0.50%
```

### 2026 H1（强势牛市，5 期）
```
Metric                BASELINE    OPT (S3 W1)    Delta
Sharpe                 1.92        2.21          +0.29    ✅
Total return          +8.84%     +10.05%         +1.20%   ✅
Hit Rate                60%         60%           0pp
Turnover                42%         34%           -8pp    ✅
MDD                    6.67%       6.20%         -0.48%   ✅
```

### 综合
| 维度 | 2024 H2 | 2026 H1 | 平均 |
|------|---------|---------|------|
| Sharpe Δ | **-0.31** | **+0.29** | **-0.01** ≈ 0 |
| Total Return Δ | -1.56% | +1.20% | -0.18% |
| MDD Δ | +0.50% | -0.48% | +0.01% |

**结论**：综合平均 **0 Sharpe 改善**。2024 H2 hit rate 大降是严重信号。

## 3. 失败原因分析

### A. Exposure 重定义压缩了 score 范围
新公式平均 score 在 0.24-0.47 之间（旧公式 0.4-0.7）。
- composite_score 整体下移
- Stage 4 BL 在低分密集时分散度增加 → 集中度损失
- Top picks 不再脱颖而出

### B. R² 阈值 0.15 过严
原 0.05 时约 90% SW 候选通过。新 0.15 仅 50-60% 通过。
- 候选池缩小 → 行业内 percentile rank 样本不足
- 排名噪声放大 → 同质候选随机化

### C. Momentum 因子在反弹后期变成"追高陷阱"
2024 H2 的关键反弹在 10 月。到 10-31 调仓时市场已涨过：
- 5d 加速度处于极值 → momentum_confirmation 高分
- 但实际后续 11 月走平甚至回落
- 高位接盘 → hit rate 从 50% → 25%

## 4. 与 Stage 2 W1 的对比

| 配置 | 2024 H2 Sh Δ | 2026 H1 Sh Δ | 平均 |
|------|-------------|-------------|------|
| **Stage 2 W1** (blend=0.35) | **+3.53** | **+0.56** | **+2.045** ✅ |
| Stage 3 W1 (本次) | -0.31 | +0.29 | -0.01 ❌ |

**Stage 2 W1 收益是 Stage 3 W1 的 ∞ 倍（Stage 3 W1 = 0）**。

## 5. 学到的核心教训

### 教训 1：在 LLM 噪声环境下，评分细化无意义
当 LLM 提供的候选信号本身有 ~20% 噪声时，评分函数的细化（比如把 sigmoid slope 从 4 调到 5）只是在噪声上加噪声。

### 教训 2：候选池修复 >> 评分函数修复
Stage 2 W1 的成功证明：**移除假阳性候选**比**优化排序细节**更有杠杆。原因：
- 假阳性候选的 ScoredUpstream 占了 top picks 的位置
- 评分再准也救不回错的候选
- 修候选池是"清洁手术"，修评分是"在脏数据上微调"

### 教训 3：动量因子有"时间错位"风险
Stage 3 是回测调仓时刻 = 价格已经反映 Stage 1 hot 信号 + Stage 2 candidate quality 信号。
此时再加动量 = **价格上涨被多次"确认"**。在反弹后期变成追高。

### 教训 4：评分细化在数据稀疏时反作用
N=4 个候选的行业，rank percentile 只有 4 个值（0, 0.33, 0.67, 1.0）。任何"细化"都会被这种粗粒度淹没。

## 6. 回滚清单

✅ `configs/stage3.yaml` — 恢复 baseline (R² 0.05, 权重原值, 无 exposure.mode, 无 factors.momentum)
✅ `factors/exposure.py` — 恢复 baseline 公式
✅ `factors/__init__.py` — 删除 momentum 导入
✅ `factors/momentum.py` — 删除
✅ `stage3_graph.py` — 移除 compute_momentum 调用 + raw_records[momentum] + cross_sectional 中的 momentum
✅ `data_prep.py` — 移除 recent_return_5d, recent_return_20d, vol_ratio_5d_60d 字段
✅ `schemas/scoring.py` — 移除 momentum 字段 + from_candidate 参数
✅ `tests/unit/test_stage3_compose.py` — 恢复 baseline 权重期望

## 7. 后续 Stage 3 优化建议

基于教训，**Stage 3 的进一步优化应该满足**：
1. 不在 LLM 噪声层做细化（Stage 3 内部因子调权基本无意义）
2. 关注"传递信号给 Stage 4"，而非内部排序优化（原诊断 #5）
3. 关注"数据补全"而非"公式细化"（原诊断 #7 现金流质量）

**真正可能 ROI 的方向（基于诊断重新评估）**：

| 方向 | 估计 Sharpe Δ | 理由 |
|------|-------------|------|
| **#5 Valuation → Stage 4 联动** | ~+0.3 | 单向信号传递,无 LLM 噪声放大 |
| **#7 Growth 加 OCF/NP** | ~+0.1 | 新增维度数据,不改公式细节 |
| **#3 Moat 按 profile 差异化** | ~+0.1 | 仅在 consumer/pharma profile 局部生效 |
| ❌ 因子相关性去重 | ~0 | 与 Stage 1 相关性去重同样的 LLM 噪声问题 |
| ❌ regime-aware 因子权重 | ~0 | Stage 1 已经做了,Stage 3 重复 |

## 8. 关键启示（写入 optimization_journey.md）

> **当 LLM 噪声大于评分函数的细化精度时，进一步细化排序无效**。
> **真正的杠杆点是：(1) 修候选池（Stage 2）；(2) 跨 Stage 信号传递（Stage 3 → 4）；(3) 增加新数据维度（不是公式调整）**。
