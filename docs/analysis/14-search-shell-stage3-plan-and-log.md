# 搜索壳重构 · 阶段 3 技术方案与实施记录

> 状态：阶段 3 已完成（S3-M1 ~ S3-M3 全部推送，638 测试 OK）；阶段 4 待开始
> 创建：2026-12-18；基线：`main @ 40f970f`，测试 **638** 个全过（阶段 1+2+3 完成）
> 关联：`10-search-shell-refactor-formal.md` §三 阶段 3、`12`/`13` 阶段 1/2 记录
> 维护约定：每完成一个模块在「§4 实施进度记录」追加一行。

## 1. 范围与不变量

阶段 3 = **large-step 通道 + 同决策 K 次采样 + 指纹去重**：

- **large step**：生成 prompt **不携带基座代码**，只给算子契约（driver / harness contract）+ 目标机制（strategy 文档）+ GPU 信息，从零合成新 kernel（可换算法/架构，如 TC 家族）；保留 `launch_gpu_implementation` 签名、dtype/精度契约、反作弊/库禁用等所有硬约束；
- **触发**：`SEARCH_LARGE_STEP_ENABLED`（默认 false）；先以保守规则（route=KERNEL 且基座 SASS features 缺少目标家族特征如 `mma`，并可配置单节点次数上限）触发，后续用阶段 0 数据校准；
- **K 次采样**：同一（基座, 策略）生成 K 个候选，逐个验证（正确性/修复），取最快者进入 decision/observe；其余保存用于 archive/诊断；K 默认 1（`SEARCH_SAMPLE_COUNT`）；先顺序 K 次调用现有 `chat.complete`（高层 n 支持留作后续优化，网关不保证 n>1）；
- **指纹去重**：按候选代码 sha256（或规范化 hash）去重，重复样本不重复验证；日志记录每个 sample 的结果；
- 全部由配置开关控制，默认关闭时行为与阶段 2 一致；不改单步引擎契约/提交门/审计。

## 2. 模块拆分

| 模块 | 内容 | 验收 |
|---|---|---|
| S3-M1 | prompt large-step 通道 + `selection.generate(large_step=...)` + 配置 `SEARCH_LARGE_STEP_ENABLED`/`SEARCH_SAMPLE_COUNT`（先只 prompt/接口，不接线 agent） | large-step prompt 不含基座代码；harness 契约/签名/constraints 仍在；旧 prompt 不变；现有测试全过 |
| S3-M2 | 触发与接线：agent 根据保守规则决定 large_step；调用 generate；日志字段；node 作用域限制 large-step 次数 | 开关关闭不变；开启可按规则走 large-step |
| S3-M3 | K 采样：候选 phase 内对同决策生成/修复 K 个候选，去重、取最快；保存 samples；异常/预算处理 | K=1 与旧行为一致；K>1 时取最快正确候选；去重生效 |
| S3-M4 | 收尾：回归测试、文档更新、可选与 archive 组合 | 全量测试通过 |

## 3. 实施进度记录

| 日期 | 模块 | commit | 状态 | 改动文件 | 测试 | 备注 |
|---|---|---|---|---|---|---|
| 2026-12-18 | 阶段 3 方案 | 本文件 | 进行中 | 本文 | 616 OK（基线） | S3-M1 起逐模块推进 |
| 2026-12-18 | S3-M1 large-step prompt | `2964499` | 已推送 | `prompts.py`、`selection.py`、`config.py`、`tests/test_large_step_prompt.py` | 622 OK | `build_generation_prompt(large_step=True)` 不含基座代码/历史，保留 harness/约束；`selection.generate(large_step)`；配置占位 |
| 2026-12-18 | S3-M2 large-step 触发接线 | `ca725e8` | 已推送 | `agent.py`、`selector.py`、`tests/test_large_step_wiring.py`、`tests/test_node_scope.py` | 630 OK | 保守触发规则（route=kernel、features_ok、无 mma、每节点次数上限）；node scope `large_step_count`；generate 成功后计数并日志 |
| 2026-12-18 | S3-M3 K 次采样 | `40f970f` | 已推送 | `agent.py`、`selection.py`、`tests/test_sample_k.py` | 638 OK | `SEARCH_SAMPLE_COUNT`（默认 1）；K>1 顺序生成、sha256 去重、逐样本 repair、取最快正确者；非选中样本保存；服务故障不吞、large_step_count 只 +1 |

## 4. 变更记录

- 2026-12-18：创建本文；阶段 1+2 已完成（见 doc 12/13），测试 616 OK。
- 2026-12-18：**S3-M1 完成并推送**（`2964499`）：large-step prompt 通道 + config 占位，全量 622 OK。
- 2026-12-18：**S3-M2 完成并推送**（`ca725e8`）：large-step 规则触发与 agent 接线（默认关），全量 630 OK。
- 2026-12-18：**S3-M3 完成并推送**（`40f970f`）：同决策 K 次采样 + 指纹去重（默认 K=1），全量 638 OK。
- 2026-12-18：**阶段 3（S3-M1 ~ S3-M3）完成**：large-step prompt/触发/K 采样均已开关化（默认关闭或 K=1）；下一步阶段 4（UCB/分级奖励）或阶段 0 离线方差测量。
