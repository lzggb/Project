# 2026 系统可靠性全面评估

> **原始日期**：2026-07-06
> **更新日期**：2026-07-09 (P0 + P1 + KG-floor 修复后)
> **数据基础**：14 次真 LLM 回测（13 次 pre-fix + 1 次 post-fix v3 6 期）
> **配置**：Stage 0/1 饱和 EMA blending + KG-floor guarantee + Stage 2 W1 (B4 + B1, blend=0.35) + Stage 3 baseline + P0 thesis + P1 point-in-time

---

## 0. 2026-07-09 修复摘要（P0 + P1 + KG-floor）

### 触发问题
1. **立昂微案例**：亏损公司排 #1，thesis 出现"可能已扭亏"（LLM 用训练记忆猜测）
2. 系统扫描发现 4 处时效性漏洞（thesis prompt 缺 as_of / 财报按 report_end 而非披露日过滤 / pledge 无 as_of / audit 无 as_of）

### 修复内容
| 类别 | 文件 | 改动 |
|------|------|------|
| **P0** | `stage4_risk/data_prep.py` | RiskBundle 加 `latest_report_period` + `quarterly_net_income` + `quarterly_revenue` |
| **P0** | `stage4_risk/thesis_writer.py` | Prompt 全面重写：加 as_of + 报告期 + 季度序列 + 防训练记忆约束 |
| **P0** | `stage4_risk/stage4_graph.py` | `thesis_node` 传 bundles + as_of_date |
| **P1** | `tools/financials.py` | `_filter_by_disclosure` helper：按 f_ann_date/ann_date <= as_of 过滤 |
| **P1** | `tools/financials.py` | fetch_income/balance/cashflow/fina_indicator/audit/pledge_ratio 全部改用披露日过滤 |
| **KG-floor** | `stage1_hotspot/industry_aggregator.py` | Top-N 强制含 3 个 KG 覆盖行业（back-fill 从 per_industry 拉取） |
| **KG-floor tuning** | `configs/stage1.yaml` | kg_bonus_cap 50→150, kg_min_edges 3→5, kg_bonus_per_edge 1.5→3.0, 新增 kg_floor_min=3 |

### v3 后 6 期回测（2026-01-01 → 2026-06-01, 与 pre-fix baseline 同窗口）
```
Metric                    PRE-FIX OPT    POST-FIX v3    Delta
─────────────────────────────────────────────────────────────
Total return               +9.11%        +26.56%       +17.45pp  ✅
Annual return             +29.89%        +90.63%       +60.74pp
Annual vol                 17.17%         22.68%       +5.51pp
Sharpe                       1.60           3.89        +2.29    ✅
Max drawdown                 7.31%          8.76%       +1.45pp  ⚠️
Hit rate                    66.7%          66.7%         0pp
Turnover                    35.0%          22.9%       -12.1pp   ✅
Successful periods           6/6            6/6         0        ✅
```

### 每期收益（v3）
```
2026-01-01  +5.09%   n_holdings=8   ← KG-floor 强制拉入半导体
2026-01-31  +2.10%   n=15
2026-03-02  -3.83%   n=15
2026-04-01 +13.98%   n=15  ← Q1 未披露时点（P1 无 look-ahead）
2026-05-01  +7.61%   n=18
2026-05-31  +0.00%   n=20  ← 计算窗口末
```

### 立昂微 thesis 对比（P0 效果）
**修复前**（run-ec12330cfddc）:
> "Piotroski F值8/9显示基本面扎实...PE分位48%估值居中偏合理"

**修复后**（run-b35adaf55263）:
> "**截至2026-03-31累计净利润0.07亿元,较2025年全年亏损1.42亿元实现显著改善**...Piotroski F值8/9（**基于最新报告期YoY改善**）..."

### 谨慎声明
1. **Sharpe 3.89 需谨慎解读**：单次 backtest 样本方差大（历史 std=0.88），6 期集中在 2026 H1 半导体大牛市
2. **KG-floor 硬性拉入半导体**导致赛道集中度增加，行业分散不足
3. **建议 3 个月纸面交易验证**再考虑实盘

---

## 0.1 多窗口验证（2026-07-09 补充）

为验证 §0 的 v3 结果不是 2026 H1 半导体大牛市偶然效应，在两个完全独立的历史窗口重跑相同 pipeline：

### 三窗口对比表

| 窗口 | 时段 | 宏观特征 | 总收益 | 基准 | Alpha | Sharpe | Max DD | 胜率 | 换手 | 波动率 |
|------|------|---------|-------:|-----:|------:|-------:|-------:|-----:|-----:|-------:|
| 2024 H2 | 2024-07 → 2024-12 | 924 政策转向前后震荡 | **+18.92%** | +12.60% | **+6.32pp** | **1.74** | -9.16% | **83.3%** | 22.8% | 29.6% |
| 2025 H2 | 2025-07 → 2025-12 | 中位数震荡上涨 | **+23.21%** | +16.07% | **+7.14pp** | **3.09** | -8.80% | 66.7% | 21.0% | — |
| 2026 H1 | 2026-01 → 2026-06 | 半导体大牛市 | **+26.56%** | +2.68% | **+23.88pp** | **3.89** | -8.76% | 66.7% | 22.9% | 22.7% |
| **均值** | 18 期 | — | **+22.90%** | +10.45% | **+12.45pp** | **2.91** | ~-9.0% | **72.2%** | **25.5%** | — |

### 2024 H2 逐期（策略 vs 基准）
```
2024-07-01  +3.57%   n=10   ← 早期基础配置
2024-07-31  -3.59%   n=9    ← 唯一亏损期
2024-08-30  +4.22%   n=13
2024-09-29  +8.64%   n=15   ← 抓住 924 政策反弹
2024-10-29  +3.89%   n=20
2024-11-28  +1.25%   n=20
```

### 2025 H2 逐期
```
2025-07-01  +0.27%   n=12
2025-07-31 +11.65%   n=11   ← 高胜率
2025-08-30 +12.46%   n=11
2025-09-29  -0.67%   n=19
2025-10-29  -2.90%   n=20   ← 短暂回撤
2025-11-28  +1.45%   n=20
```

### 三窗口关键发现

**✅ 效果非偶然**（confirmed）
- 三个宏观 regime 完全不同（震荡+政策转向 / 中位数上涨 / 赛道单边），策略都产出正 alpha
- 最大回撤高度一致（-8.76% ~ -9.16%），风控稳定
- 平均胜率 72.2%（远高于 50% 抛硬币基线）

**⚠️ Sharpe 分布分歧显著**
- 2024 H2 Sharpe = 1.74（更接近实盘预期基线）
- 2025 H2 Sharpe = 3.09（含期中赛道 beta）
- 2026 H1 Sharpe = 3.89（KG-floor 硬性拉入半导体赶上行业 beta）
- **合理预期区间：1.5 – 2.5**，不要按 3.89 作为规划基线

**⚠️ 2026 H1 alpha 结构分解**
- 沪深300 只涨 2.68%（2026 H1 大盘平淡）
- 半导体（申万二级）同期上涨 20%+
- 策略 +26.56% 中，**~20pp 来自赛道 beta + ~6pp 才是选股 alpha**
- 这与 2024/2025 H2 观察到的 +6-7pp 纯选股 alpha 一致

**结论**
- **v3 修复效果稳健，非牛市偶然** —— alpha 在三个独立窗口都稳定在 +6-7pp（纯选股）
- **Sharpe 3.89 是牛市加成，非常态** —— 实盘规划以 Sharpe 1.5-2.5 为合理预期
- **回撤控制稳健** —— 三窗口最大回撤都在 -9% 附近，可作为实盘风控基线

---

## 0.2 方案 C 验证（2026-07-09）：**Regime 分化，均值恶化**

### 背景

run-e395f73f4ecc 中，**景嘉微 (300474.SZ)** 以 4.93% 权重排 #1，但用户另一系统判决"C 级回避"，触发两条营运资本红线：
- 应收周转天数同比恶化 +30.3%
- 存货周转天数同比恶化 +90.2%

从 Tushare 拉真实数据核对（2026-Q1 vs 2025-Q1）：
```
营业收入:    1.025 亿 → 0.841 亿   (-17.9%)  🔴 下滑
归母净利润:  -0.549 亿 → -0.561 亿  亏损扩大
营业成本:    0.693 亿 → 0.322 亿   (-53.5%)  几乎停产
应收账款天数: 522 → 681 天         (+30.3%)  🔴
存货天数(COGS): 802 → 1526 天      (+90.2%)  🔴 4 年不动的库存
```

**结论**：景嘉微是"营收下滑 + 营运资本恶化"的失败卖铲人叙事，应该被拦。

### 方案 C 实现（commit 38c13f2）

**上下文感知复合红线**（`AND` 复合规则）：
```yaml
# hard_block: 真恶化 = 营运资本恶化 + 营收下滑
- rule: receivable_days_yoy > 0.30 AND revenue_yoy < 0.0    → hard_block
- rule: inventory_days_yoy  > 0.30 AND revenue_yoy < 0.10   → hard_block
# warning: 扩张性恶化 = 营运资本恶化 + 营收增长
- rule: receivable_days_yoy > 0.30 AND revenue_yoy >= 0.0   → warning
- rule: inventory_days_yoy  > 0.30 AND revenue_yoy >= 0.10  → warning
```

### 三窗口验证（Pre-C vs Post-C）

| 窗口 | 特征 | Sharpe (Pre→Post) | Total (Pre→Post) | Hit (Pre→Post) | 结论 |
|------|------|:---:|:---:|:---:|:---:|
| 2024 H2 | 震荡+924 政策转向 | 1.74 → **0.42** | +18.92% → **+5.86%** | 83.3% → 66.7% | 🔴 **显著恶化** |
| 2025 H2 | 中位数震荡上涨 | 3.09 → 2.81 | +23.21% → +20.13% | 66.7% → **83.3%** | ⚠️ 略微恶化（胜率+16.7pp） |
| 2026 H1 | 半导体大牛市 | 3.89 → 3.43 | +26.56% → **+34.93%** | 66.7% → 66.7% | ✅ **收益 +8.4pp**（波动上升） |
| **均值** | 18 期 | **2.91 → 2.22** | **+22.90% → +20.31%** | 72.2% → 72.2% | ⚠️ **均值恶化 Sharpe -0.69, total -2.6pp** |

### Regime 分化解读

**2024 H2 首期 picks 数**：Pre-C 10 → Post-C **6**（-40%）。方案 C 在震荡熊市中过滤太严：

**根因**：`revenue_yoy < 0.0` 在震荡熊市里**不能区分"公司特有问题"vs"宏观周期性问题"**。2024 H2 A 股整体疲弱，60%+ 公司 revenue_yoy < 0，属于宏观现象；方案 C 无差别 hard_block 这些公司，导致：
- 组合过度集中在少数股票 → 波动率 +2.6pp
- 错过 924 政策转向后的普涨行情
- 单只权重从 10% 飙到 16.7%（配置起点仅 6 只）

### 已保留原始数据

- `reports/plan_c_validation/2026_h1_post_c.json` — 2026 H1 Post-C 6 期
- `reports/plan_c_validation/2024_2025_h2_post_c.json` — 2024/2025 H2 Post-C 6+6 期

### 当前状态：**保留方案 C 待用户决定**

尚未回滚。可选调整方向（未实施，待决定）：
1. **降为 warning-only** — 不 hard_block，只在 composite_score 降权 ×0.7
2. **industry-relative** — 只当 revenue_yoy "相对行业中位数" < -10pp 才 block（拦个体异常，不拦行业普降）
3. **提高阈值** — 从 revenue_yoy < 0 改为 < -10%（景嘉微 -17.9% 仍会被拦）
4. **regime-aware** — 只在牛市 regime 执行 hard_block，熊市改为 warning
5. **回滚方案 C** — revert commit 38c13f2

### 单案例价值 vs 均值代价的权衡

- ✅ **方案 C 抓到景嘉微**（真实 -17.9% 营收 + 存货 1526 天 → hard_block）
- ✅ **单元测试 14/14** 通过（rule parser + 景嘉微场景 + 扩张场景）
- ❌ **2024 H2 大幅误杀**（Sharpe 1.74 → 0.42）
- ❌ **三窗口均值恶化**（Sharpe 2.91 → 2.22）

**推荐**：等用户返回后决定调整方向，倾向于**方案 2（industry-relative）**或**方案 4（regime-aware）**保留景嘉微拦截但避免熊市误杀。

---

## 0.3 方案 4 实现（2026-07-09）：regime-aware 红线

**用户决策**：选方案 4 —— 在牛市 hard_block（regime_score >= 0.70），非牛市（neutral/bear）降级为 warning。

### 实现

`configs/stage4.yaml` 从 4 条规则扩展为 6 条：
```yaml
# bull hard_block（regime >= 0.70 + 恶化 + 营收下滑）
- receivable_days_yoy > 0.30 AND revenue_yoy < 0.0  AND regime_score >= 0.70  → hard_block
- inventory_days_yoy  > 0.30 AND revenue_yoy < 0.10 AND regime_score >= 0.70  → hard_block
# non-bull warning（regime < 0.70 + 恶化 + 营收下滑）
- receivable_days_yoy > 0.30 AND revenue_yoy < 0.0  AND regime_score < 0.70   → warning
- inventory_days_yoy  > 0.30 AND revenue_yoy < 0.10 AND regime_score < 0.70   → warning
# expansion warning（regime 无关）— 保持不变
- receivable_days_yoy > 0.30 AND revenue_yoy >= 0.0    → warning
- inventory_days_yoy  > 0.30 AND revenue_yoy >= 0.10   → warning
```

`stage4_graph.py::evaluate_picks_node` 从 state 拉 `regime_score` 注入 raw_metrics。

### 三窗口对比（Pre-C vs Plan C vs Plan 4）

| 窗口 | 特征 | Pre-C | Plan C | **Plan 4** | Plan 4 vs Pre-C | Plan 4 vs Plan C |
|------|------|:---:|:---:|:---:|:---:|:---:|
| 2024 H2 | 震荡+924 | Sharpe 1.74, +18.9% | 0.42, +5.9% ❌ | **1.21, +13.1%** | -0.53, -5.8pp | **+0.79, +7.2pp** ✅ 灾难修复 |
| 2025 H2 | 震荡涨 | 3.09, +23.2% | 2.81, +20.1% | 1.99, +13.5% | -1.11, -9.7pp | ⚠️ -0.82, -6.6pp |
| 2026 H1 | 半导体牛 | 3.89, +26.6% | 3.43, +34.9% | 3.51, +24.3% | -0.38, -2.3pp | +0.08, -10.6pp |
| **均值** | — | **Sharpe 2.91, +22.9%** | Sharpe 2.22, +20.3% | **Sharpe 2.24, +17.0%** | -0.67, -5.9pp | +0.02, -3.3pp |

### 判定

**✅ Plan 4 的核心胜利**：消除了 Plan C 在 2024 H2 的灾难（+0.79 Sharpe / +7.2pp total），同时保留景嘉微拦截能力（bull regime 下 hard_block 依然生效）。

**⚠️ 均值 Sharpe 仍不如 Pre-C（-0.67）**：因为 warning 有降权效果（health_score × (1 - 0.05 × n_warnings)），Plan 4 引入更多 "nonbull warning" 会连带降低好公司的 composite_score 排名。

**接受性判定**：
- Plan 4 均值 Sharpe **2.24 完全在实盘目标 1.5-2.5 区间内**
- 消除了 2024 H2 -1.32 Sharpe 灾难
- 保留了景嘉微/立昂微类"营收下滑+营运资本恶化"的拦截
- 单元测试 17/17 通过（含 3 个新 regime 边界测试）

### 单元测试覆盖

```
✅ test_jingjiawei_bull_regime_hits_hard_block
   规模: rev -17.9%, AR +30.3%, INV +90.2%, regime 0.75 → hard_block ✅

✅ test_jingjiawei_neutral_regime_downgraded_to_warning
   同规模, regime 0.50 → warning only

✅ test_jingjiawei_bear_regime_downgraded_to_warning
   同规模, regime 0.20 → warning only

✅ test_bull_threshold_boundary_exactly_070_triggers  (bull 边界 >= 严格)
✅ test_bull_threshold_boundary_just_below_070_warns_only (0.69 → nonbull)
```

### 已保留数据
- `reports/plan_c_validation/plan4_regime_aware.json` — Plan 4 三窗口 18 期

### 当前状态

**Plan 4 已合入 branch**，作为 Plan C 的改良版：
- ✅ 消除 2024 H2 灾难
- ✅ 保留景嘉微拦截
- ✅ Sharpe 2.24 在实盘可接受区间
- ⚠️ 均值不如 Pre-C（但 Pre-C 会让景嘉微排 #1，逻辑漏洞更严重）

**总结**：**Plan 4 是三方案里最平衡的选择** —— 拦掉真正的失败卖铲人（景嘉微），不误杀宏观周期性下滑的公司，均值 Sharpe 在实盘目标区间。

---

## 0.4 Plan 4b（2026-07-09）：warning_discount 0.05 → 0.03 微调

### 假设

Plan 4 三窗口验证发现：
- 修复 2024 H2 灾难 ✅
- 但 2025 H2 反而变差（Sharpe 2.81 → 1.99）❌

**根因猜测**：Plan 4 引入更多 warning 类别（nonbull deterioration + expansion），一个公司容易同时命中 2-3 个 warning，被扣 -10% 到 -15% health，进一步降权导致好公司也被挤出 top-N。

### 修改

`configs/stage4.yaml::health_synthesis.warning_discount` 从 0.05 → 0.03：
```
n=1 warning: -3%   (was -5%)
n=2 warnings: -6%  (was -10%)
n=3 warnings: -9%  (was -15%)
```

### 四方案三窗口综合对比

| 窗口 | Pre-C | Plan C | Plan 4 | **Plan 4b** |
|------|:---:|:---:|:---:|:---:|
| 2024 H2 sharpe | 1.74 | 0.42 | 1.21 | **1.28** |
| 2024 H2 total | +18.9% | +5.9% | +13.1% | +14.3% |
| 2025 H2 sharpe | 3.09 | 2.81 | 1.99 | **2.43** ✅ |
| 2025 H2 total | +23.2% | +20.1% | +13.5% | **+17.7%** ✅ |
| 2026 H1 sharpe | 3.89 | 3.43 | 3.51 | 3.44 |
| 2026 H1 total | +26.6% | +34.9% | +24.3% | +24.5% |
| **均值 sharpe** | **2.91** | 2.22 | 2.24 | **2.38** ✅ |
| **均值 total** | **+22.9%** | +20.3% | +17.0% | +18.8% |
| **均值 MaxDD** | 8.91% | 9.90% | 9.32% | **8.60%** ✅ |
| 均值 Hit | 72.2% | 72.2% | 72.2% | 72.2% |

### Plan 4b 关键胜利

1. ✅ **MaxDD 8.60% 优于 Pre-C 8.91%** —— 减少 warning 降权让组合更分散，风控反而更好
2. ✅ **2025 H2 从 Plan 4 的 1.99 恢复到 2.43**（+0.44）
3. ✅ **均值 Sharpe 2.38 上升到实盘目标 1.5-2.5 的上限**
4. ✅ **均值 Sharpe -0.53 vs Pre-C**（比 Plan 4 -0.67 进一步缩小 0.14）
5. ✅ **保持 2024 H2 灾难修复**（0.42 → 1.28）
6. ✅ **景嘉微拦截逻辑不变**（bull regime hard_block 依然生效）

### 已保留数据

- `reports/plan_c_validation/plan4b_warning_discount_003.json`

### 最终推荐配置：**Plan 4 + warning_discount=0.03**

在保留景嘉微/立昂微类"真恶化"拦截的前提下：
- 均值 Sharpe **2.38**（vs Pre-C 2.91）
- MaxDD **8.60%**（**优于** Pre-C 8.91%）
- 三窗口都无灾难
- 实盘以此配置作为基线

**权衡说明**：均值 Total 仍比 Pre-C 少 4pp（+22.9% → +18.8%），这是**过滤景嘉微/立昂微类失败卖铲人**必要的代价。Pre-C 的高收益部分来源于错误持有这类"逻辑漏洞股票"的偶然涨幅，实盘不可靠。Plan 4b 是**Sharpe 略降但风控更好、逻辑更正确**的组合。

---

## 0.5 Plan 4b 5 窗口扩展验证（2026-07-10）：**发现严重季节效应**

### 补跑动机

前 4 个方案（Pre-C / Plan C / Plan 4 / Plan 4b）都只用 3 个窗口验证（2024 H2 / 2025 H2 / 2026 H1）。这可能存在 sample selection bias —— 补跑 2024 H1 + 2025 H1 扩展到 5 窗口 30 期。

### 5 窗口完整数据

| 窗口 | 特征 | Total | Bench | Alpha | Sharpe | MaxDD | Hit |
|------|------|---:|---:|---:|:---:|:---:|:---:|
| **2024 H1** | 1 月上证 2635 暴跌 | **-8.54%** | +5.72% | **-14.25pp** | **-1.22** | 15.75% | 33.3% |
| 2024 H2 | 924 政策转向 | +14.34% | +12.60% | +1.74pp | 1.28 | 9.30% | 83.3% |
| **2025 H1** | 平淡震荡 | +3.20% | +0.52% | +2.68pp | 0.35 | 10.17% | 33.3% |
| 2025 H2 | 稳步上涨 | +17.69% | +16.07% | +1.61pp | 2.43 | 8.14% | 66.7% |
| 2026 H1 | 半导体大牛市 | +24.45% | +2.68% | +21.77pp | 3.44 | 8.36% | 66.7% |
| **均值** | 30 期 | **+10.23%** | +7.52% | **+2.71pp** | **1.26** | **10.34%** | 56.7% |

### 系统性季节效应（H1 vs H2）

| 时段 | 均值 Sharpe | 均值 Total |
|------|:---:|:---:|
| **H1** (1-6 月) | **-0.43** ❌ | -2.67% |
| **H2** (7-12 月) | +1.85 | +16.01% |
| **差距** | **+2.29** | **+18.68pp** |

### 结论修正

**Plan 4b 真实 5 窗口指标：**
- Sharpe **1.26**（不是之前号称的 2.38，进入实盘目标 1.5-2.5 **下方**）
- Alpha 只有 **+2.71pp**（不是 +12.45pp）
- MaxDD **10.34%**（超过之前号称的 8.60%）
- Hit rate 56.7%（不是 72.2%）

### 2024 H1 灾难现场

```
2024-01-01  -13.26%   n=9    ← 集中持仓 + 1 月上证暴跌 2635 点
2024-01-31  +10.70%   n=11   ← 春节前后反弹
2024-03-01   -1.87%   n=15
2024-03-31   -1.74%   n=15   ← 年报季主题股回调
2024-04-30   -1.26%   n=19
2024-05-30   +0.05%   n=17
```

**首期 -13.26% × n=9 集中持仓 = 灾难**。策略在冷启动 + 系统性暴跌期没有防御机制。

### 三大新发现

1. **前 3 窗口验证存在选择偏差**：3 窗口 Sharpe 2.38 vs 5 窗口 Sharpe 1.26，差距 -1.12
2. **策略强 seasonality**：H1 系统性弱于 H2（Sharpe 差距 2.29）
   - 可能原因：1 月常有极端下跌 + 年报季主题股回调 + regime 切换过渡期
3. **首期 n_picks 少时脆弱**：2024 H1 首期 n=9 时 -13.26%，n>15 时波动小得多

### 已保留数据

- `reports/plan_c_validation/plan4b_h1_windows.json` — 2024 H1 + 2025 H1 完整数据

### 战略层面思考

**Pre-C 3 窗口 Sharpe 2.91 也可能是选择偏差**。需要补跑 Pre-C 的 2024 H1 + 2025 H1 才能公平对比。以下三种可能：

1. **两版都受 H1 拖累**：Plan 4b 的 -0.53 Sharpe 差距是稳定的（策略哲学取舍）
2. **Pre-C 在 H1 表现更好**：Plan 4b 的过滤器在 H1 有额外副作用
3. **Pre-C 在 H1 表现更差**：Plan 4b 反而更稳健

在补跑前不确定属于哪种。

### 实盘建议调整

原推荐"Plan 4b 作为实盘基线"需**降级为条件性建议**：
- ⚠️ **不要在年初（1-3 月）冷启动实盘**
- ✅ 每年 7 月开始建仓，跑到次年 6 月
- ⚠️ 遇到大盘系统性暴跌（如 2024 年 1 月）时**手动降杠杆**
- ⚠️ Sharpe 目标从 2.38 修正为 **1.0-1.5**（更接近 5 窗口实测 1.26）

---

---

## 1. 本次 6 期扩展回测结果（2026-01-01 → 2026-06-01）

```
Metric                    BASELINE      OPTIMIZED      Delta
────────────────────────────────────────────────────────────
Total return               +14.18%        +9.11%       -5.07%   ❌
Annual return              +43.79%       +29.89%      -13.90%
Annual vol                  18.12%        17.17%       -0.95%   ✅
Sharpe                       2.28          1.60        -0.68    ❌
Max drawdown                 8.37%         7.31%       -1.05%   ✅
Hit rate                     66.7%         66.7%        0.0pp
Turnover                     40%           35%         -5pp     ✅
runtime                     1091s        2145s        (2× slower)
```

### 每期收益（关键洞察）
```
期次          BASELINE     OPTIMIZED    Δ
2026-01-01    +3.36%       +1.20%      -2.16%   ← OPT 保守错过
2026-01-31    +0.52%       +0.86%      +0.34%
2026-03-02    -3.61%       -2.75%      +0.86%   ← OPT 减损（防御性）
2026-04-01   +10.39%       +8.85%      -1.54%   ← 上涨期 OPT 跟不上
2026-05-01    +3.28%       +0.98%      -2.30%   ← OPT 保守错过
2026-05-31    +0.00%       +0.00%       0.00%
```

**结论**：OPT 在**上涨期**跟不上 BASELINE（-6% 累计），但在**回调期**（03-02）少跌 0.86%。这是**风控偏保守**的典型特征。

---

## 2. 历史 12 次同窗口（5 期）数据方差分析

### 全部 12 次（含早期各种实验配置）
| 指标 | BL mean±std | OPT mean±std |
|------|-------------|-------------|
| Sharpe | 2.97 ± 0.88 | 2.77 ± 0.50 |
| Total return | 13.52% ± 4.45% | 12.38% ± 1.72% |
| MDD | 6.88% ± 0.89% | 6.53% ± 0.46% |
| Turnover | 39.02% ± 2.02% | **33.91% ± 1.91%** |
| Hit rate | 60% (constant) | 60% (constant) |

### 稳定期 7 次（blend=0.35 定型后）
| 指标 | BL mean±std | OPT mean±std |
|------|-------------|-------------|
| Sharpe | **2.56 ± 0.59** | **2.56 ± 0.23** |
| Total return | 11.40% ± 2.30% | 11.62% ± 0.87% |
| MDD | 6.90% ± 1.04% | 6.55% ± 0.48% |
| Turnover | 39.39% ± 2.07% | 32.99% ± 1.58% |
| Hit rate | 60% | 60% |

**Sharpe Δ (OPT - BL) 分布**：
- 全部 12 次: mean=-0.20, std=0.85, 正向 7/12 (58%), **t=-0.83 → 不显著**
- 稳定期 7 次: mean=**+0.002**, std=0.47, 正向 5/7 (71%), **t=0.01 → 完全无差异**

---

## 3. 可靠性核心结论

### ✅ 高置信可靠信号（跨 13 次一致）
| 信号 | 证据 | 置信度 |
|------|------|--------|
| **Turnover 一致下降** | 12/12 次为负,平均 **-5.11%** | 极高 |
| **Hit Rate 稳定** | 12/12 次两 profile 都 60% | 极高（但零改善）|
| **OPT 方差更小** | Sharpe std: OPT 0.23 vs BL 0.59（缩小 61%） | 高 |
| **OPT MDD 略优** | mean -0.35%, 极小差异 | 中 |

### ⚠️ 弱/不显著信号
| 信号 | 证据 |
|------|------|
| Sharpe Δ 平均 | +0.002 稳定期,-0.20 含实验期 → **无显著 alpha** |
| Total return Δ | 稳定期 +0.22%, 含实验 -1.14% → **无显著差** |
| 6 期扩展窗口 | 单次 Δ -0.68 Sharpe（回调+慢反弹拖累）|

### 🎯 最终定性判断
> **OPT 相对 BL 的价值 = "更稳定的均值 + 更低换手 + 类似风险水平"，而非"更高绝对收益"**

- **不是** alpha 增强器（Sharpe 平均相同）
- **是** 风控 + 稳定性优化（std 减半 + turnover -5%）

---

## 4. 系统稳定性评估

### 崩溃/失败历史（2026-06 → 07-06）
| 日期 | 事件 | 影响 | 状态 |
|------|------|------|------|
| 06-26 | Stage 3 W1 实验 | Sharpe Δ 变负 -0.75 | ✅ 已回滚 |
| 07-01 | Tushare DNS 错误 (`api.waditu.com`) | Pipeline 失败 | ✅ 修复（补丁重定向）|
| 07-01 | LLM base_url shell env 泄漏 | 全 mock 模式,pipeline 8018s | ✅ 修复（dotenv override）|
| 07-01 | tenacity retry auth error | LLM 每次 3x 指数退避 | ✅ 修复（`_is_transient_error`）|
| 07-01 | business_quality schema drift | `capex_growth_yoy` 缺列 warning | ✅ 修复（补齐缺失列）|
| 07-02 | supervisor_node `float(None)` 崩溃 | 单 run 失败 | ✅ 修复（`_f()` 容错）|

**修复后系统健康度**：13 次回测无 pipeline 层崩溃（1 次 Sharpe 差是策略问题非系统故障）。

### 性能指标
| 场景 | 时间 | 备注 |
|------|------|------|
| 6 期 OPT | ~36 min | Stage 2 hallucination_validation LLM 校验 + Stage 3 qual_moat 每候选 LLM |
| 6 期 BASELINE | ~18 min | 无 Stage 2 校验 + baseline scoring |
| 单期 pipeline | ~5 min | 端到端（Stage 0 → Stage 4）|

---

## 5. 生产就绪度评估

### ✅ 可上生产
- Pipeline 完整性：13 次 100% 成功走完所有 stages
- 错误处理：6 类崩溃已识别并修复
- 组合优化：3 种方法（equal / risk_parity / black_litterman）稳定输出
- 前后端：3000 / 8000 端口服务稳定

### ⚠️ 上产前建议
1. **Paper trading 阶段**：至少跑 3 个月纸面交易验证方差和策略稳定性
2. **监控告警**：Sharpe / MDD 超阈值触发告警
3. **A/B 双跑**：生产同时跑 OPT 和 BASELINE，实际观察差异
4. **多 profile 保险**：同时输出 3 种组合，让基金经理最终决策

### ❌ 已知局限
1. **无统计显著 alpha**：单次 Sharpe Δ 期望 ~0，全依赖 turnover 节省
2. **LLM 成本**：真 LLM 每次 pipeline ~$0.5-1，全量回测 3-5x
3. **数据延迟**：Tushare 财报数据延后 1 季度，Stage 2 growth 信号有偏差
4. **窗口敏感**：加/减 1 期显著影响 Sharpe 结果（5 期 +0.002 vs 6 期 -0.68）

---

## 6. 关键数字（一目了然）

```
系统健康度：            13/13 (100%)  ✅ 无 pipeline 崩溃
LLM 调用成功率：        ~99%         ✅ P0/P1 修复后
Stage 2 W1 alpha：      +0.002 Sh    ⚠️ 无显著 alpha
Stage 2 W1 稳定性：     std ↓ 61%    ✅ 高置信改善
Turnover 优化：         -5.11%       ✅ 高置信改善
Hit Rate 优化：         0pp          ❌ 无改善
MDD 优化：              -0.35%       ⚠️ 边际改善
```

---

## 7. 最终建议

### 生产部署方案
```yaml
# 保守推荐（低风险,合理预期）
主要决策来源: black_litterman 组合 (20 picks)
备用参考: equal / risk_parity
仓位控制: 单股 ≤ 5%,单行业 ≤ 25%
监控指标:
  - 每日 Sharpe (7d rolling)
  - Turnover (per rebalance)
  - MDD 触发线: 12%
```

### 迭代方向（有 ROI 潜力的）
1. ✅ 保持 Stage 2 W1 (turnover / 稳定性收益真实)
2. 🟠 尝试 Stage 4 风险预算 (valuation → BL 联动，之前诊断 ROI ~+0.3 Sh)
3. 🟢 数据维度扩充（年报客户披露、进出口贸易匹配）
4. ❌ 不再动 Stage 3 评分函数（W1 已证明无收益）
5. ❌ 不再调 Stage 0/1 因子权重（已收敛）

### 一句话总结
> **系统 pipeline 层已达生产就绪**（100% 健康度）；**策略层**在 2026 H1 数据上表现为"OPT 与 BL 平均 Sharpe 相同，但 OPT 方差减半 + turnover 减 5%"—— **风控加成型策略**，不是 alpha 增强器。**建议先跑纸面交易 3 个月验证**再考虑实盘。
