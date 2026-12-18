# 搜索壳重构 · 阶段 4 技术方案与实施记录

> 状态：阶段 4 基础模块已完成（S4-M1/S4-M2 推送，656 测试 OK）；完整验收（双运行差异 1.68→<1.3x）需真实实验
> 创建：2026-12-18；基线：`main @ f0050b0`，测试 656 OK（阶段 1+2+3+4 基础）
> 关联：`10-search-shell-refactor-formal.md` 阶段 4（分级奖励、UCB/expand、预算分配）

## 1. 内容

- **分级奖励** `selector.grade_reward(outcome, speedup)`：committed = `clip(ln(speedup), -2, 3)`；no_commit（correct 未过门）= 0.05（near-miss 正分）；invalid/compile_error/error = −1.0；未知 = 0。
- **节点奖励统计**：`NodeStats.reward_sum / reward_count`（可选字段，旧记录默认 0，向后兼容）；agent `_record_node_reward` 在 commit / no_commit 分支累加。
- **UCB 选择** `selector.select_node_ucb`：`mean(reward) + c*sqrt(log(total+1)/(count+1))`；每 `SEARCH_UCB_EXPLORE_EVERY` 步走探索（未访问节点以 count=0 参与虚拟探索竞争，等价显式 expand），其余步利用 best/current；`c=SEARCH_UCB_C`。
- **接线**：`SEARCH_UCB_ENABLED` 默认 false；开启时 `_monitor_begin_step` 在非 fallback-hold 选择阶段用 `select_node_ucb` 替代 `select_node`；fallback hold 优先保持。关闭时与阶段 3 完全一致。

## 2. 配置

| 配置 | 默认 | 说明 |
|---|---|---|
| `SEARCH_UCB_ENABLED` | false | 是否启用 UCB 选择器 |
| `SEARCH_UCB_C` | 1.4 | 探索常数（>=0） |
| `SEARCH_UCB_EXPLORE_EVERY` | 5 | 每 N 步一次探索；<=0 纯利用 |
| `SEARCH_SAMPLE_COUNT` | 1 | 阶段 3 K 采样（默认关闭） |
| `SEARCH_LARGE_STEP_ENABLED` | false | 阶段 3 large-step |
| `SEARCH_MONITOR_ENABLED` | false | 阶段 2 monitor |
| `SEARCH_ARCHIVE_ENABLED` | false | 阶段 1 archive 捕获 |

## 3. 实施进度记录

| 日期 | 模块 | commit | 状态 | 改动文件 | 测试 | 备注 |
|---|---|---|---|---|---|---|
| 2026-12-18 | S4-M1 奖励+UCB 核心 | `8690668` | 已推送 | `population.py`、`selector.py`、`tests/test_ucb_core.py` | 648 OK | NodeStats reward 字段；grade_reward/ucb_score/select_node_ucb |
| 2026-12-18 | S4-M2 UCB 接线 | `f0050b0` | 已推送 | `agent.py`、`config.py`、`tests/test_ucb_wiring.py` | 656 OK | 配置 SEARCH_UCB_*；commit/no_commit 记 reward；monitor 步首可用 UCB 选节点 |

## 4. 变更记录

- 2026-12-18：创建本文；S4-M1/S4-M2 完成并推送，当前全量 656 OK。
