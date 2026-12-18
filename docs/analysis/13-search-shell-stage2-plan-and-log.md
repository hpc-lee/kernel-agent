# 搜索壳重构 · 阶段 2 技术方案与实施记录

> 状态：阶段 2 已完成（S2-M1 ~ S2-M5 全部推送，616 测试 OK）；阶段 3 待开始
> 创建：2026-12-18；基线：`main @ 17360d3`，测试 **616** 个全过（阶段 1 已完成）
> 关联：`10-search-shell-refactor-formal.md`（正式方案 §三 阶段 2）、`11-search-shell-review.md`、`12-search-shell-stage1-plan-and-log.md`
> 维护约定：每完成一个模块在「§4 实施进度记录」追加一行（日期、模块、commit、测试数、改动文件、备注）。

## 1. 范围与不变量

阶段 2 = **规则版选择器（MEAKO monitor 式）+ 独立 plateau 检测 + 节点作用域 tried/stale**，是第一个改变优化行为（基座选择）的阶段。

**范围**：
- `INITIAL / CONTINUE / FALLBACK` 三态 monitor；
- ForgeKernel 式 plateau：窗口 + 1.5% 噪声底 + 连续 N 步无提交（默认 10），独立 `PlateauState`（不复用 `stale_rounds` / 不影响 `STOP_AT_REFERENCE_PARITY`）；
- 节点选择：CONTINUE 默认 best 节点，可切到“更慢但 headroom 更大（SASS/source 特征缺失更多）”的节点；FALLBACK 回到各方向历史最好或 seed 重启；
- tried / version_attempts / stale_bottlenecks 等作用域从“当前版本”迁移到“节点”。

**硬不变量**：
- 不改单步引擎：诊断/生成/修复/审计/提交门 1.05×/continuation/反作弊/LLM 故障 retry 语义；
- 不改 `STOP_AT_REFERENCE_PARITY` 与 `stop_reason` 的 SOL/parity 判定（plateau 是独立计数器）；
- 新行为由配置开关控制（`SEARCH_MONITOR_ENABLED` 默认 false），关闭时与阶段 1 默认行为一致；
- 所有新 state 字段可选、向后兼容；旧 checkpoint / 旧日志可读；
- 每个模块独立 commit、全量测试通过；archive 相关仍由 `SEARCH_ARCHIVE_ENABLED` 控制（默认 false）。

## 2. 技术设计

### 2.1 Monitor / selector 纯逻辑（`src/agents/selector.py`）

- `PlateauState`：`window=3`、`noise_floor=0.015`、`min_steps_without_commit=10`、`last_commit_step`、`last_fallback_step`、`history=[{step,best_e2e}]`、`mode`。`is_plateau` 采 ForgeKernel `detect_plateau`：`step - last_commit_step >= min_steps_without_commit` 且最近 `window` 条的最小 e2e 相对此前最好值没有改善超过 `noise_floor`（`recent_best >= prior_best*(1-noise_floor)`）；FALLBACK 后有冷却。
- `headroom_score(features)`：相对 `mechanism.FEATURES` 缺失的特征数（缺得多 = headroom 大）。
- `fallback_candidates(nodes)`：seed `V0` + 每个方向（action 的 bottleneck/strategy）e2e 最好的节点，去重按 e2e 升序。
- `select_node(mode, ...)`：INITIAL/CONTINUE 默认 `best_node_id`（可被 headroom 更高的可用节点替代，限制 `max_slowdown=1.5`、`headroom_min_gap=2`）；FALLBACK 取候选里第一个 != current 的，否则 seed/current。全部确定性排序（tie-break node_id）。

### 2.2 接线（`agent.py`）与配置

- 配置：`SEARCH_MONITOR_ENABLED`（默认 false）、`SEARCH_PLATEAU_WINDOW`（3）、`SEARCH_PLATEAU_NOISE_FLOOR`（0.015）、`SEARCH_PLATEAU_MIN_STEPS`（10）、`SEARCH_HEADROOM_MIN_GAP`（2）、`SEARCH_HEADROOM_MAX_SLOWDOWN`（1.5）。
- `RunState` 增加可选 `monitor` dict（PlateauState 序列化）与 `node_scopes` dict（按节点保存 tried/version_attempts/stale 等）；旧 checkpoint 缺失时默认空/单链回退。
- 每步开始时（`_direction_phase` 之前）：observe 当前 best e2e / 是否累计 commit；更新 mode；按 mode 选 base 节点；若切换节点则把 `ctx.current_code/ctx.current_e2e` 从该节点 code_path/e2e 恢复，`current_node_id` 更新，并按节点恢复 tried/stale 作用域；写日志（node 变更原因）。
- 节点记录补充 features（source_features 廉价值，供 headroom 计算；archive 行已有 SASS features 可复用）。
- 提交时：新版本节点的 parent 是该步选中的 base 节点 id（不再是隐含 V{n-1}）；best 仍只在 committed 节点中取全局最小 e2e；候选即使相对慢基座过门但比全局 best 慢，不覆盖 best。

### 2.3 节点作用域状态

- 维护 `node_scopes[node_id] = {tried_on_version:[...], version_attempts:{...}, stale_bottlenecks:[...], lessons:[...]}`（按需最小集）；切换 base 时保存旧节点、加载新节点；同一节点重复访问延续其历史。
- 单链（不切换）下与现有行为等价；resume 时恢复 `node_scopes`（缺失时按单链语义回退）。

## 3. 模块拆分

| 模块 | 内容 | 验收 |
|---|---|---|
| S2-M1 | 新增 `selector.py`：PlateauState、headroom_score、fallback_candidates、select_node + 单测（纯逻辑，不接线） | 新单测通过；现有 577 全过 |
| S2-M2 | 配置开关 + `RunState` monitor/node_scopes 可选字段 + resume 兼容 | roundtrip / 旧 checkpoint 兼容；现有测试 + 新增全过 |
| S2-M3 | agent 接线：步首 observe/选节点/切换 ctx 与 current、节点 features；提交 parent=选中 base | 关闭开关与阶段 1 行为一致；开启时 INTIAL/CONTINUE/FALLBACK 生效；单测覆盖 |
| S2-M4 | 节点作用域 tried/stale/lessons 迁移与恢复；日志字段 node_id/parent 核对 | 切换节点后 tried/stale 按节点隔离；单链与旧测试等价 |
| S2-M5 | 收尾：行为回归测试（mock/replay 多步）、文档更新；可选开启 archive 组合测试 | 全量测试通过；文档同步 |

## 4. 实施进度记录

| 日期 | 模块 | commit | 状态 | 改动文件 | 测试 | 备注 |
|---|---|---|---|---|---|---|
| 2026-12-18 | 阶段 2 方案 | 本文件 | 进行中 | 本文 | 577 OK（基线） | 待 S2-M1 起逐模块推进 |
| 2026-12-18 | S2-M1 selector 核心 | `82cfead` | 已推送 | `src/agents/selector.py`、`tests/test_selector.py` | 593 OK | PlateauState、headroom_score、fallback_candidates、select_node（纯逻辑，未接线） |
| 2026-12-18 | S2-M2 monitor 配置/状态 | `b981476` | 已推送 | `src/config/config.py`、`resume.py`、`agent.py`、`tests/test_monitor_state.py` | 598 OK | 6 个配置开关；RunState 可选 monitor/node_scopes；初始化/快照/恢复；未接线选择 |
| 2026-12-18 | S2-M3 monitor 接线 | `3a73f62` | 已推送 | `src/agents/agent.py`、`tests/test_monitor_wire.py` | 607 OK | 步首按 INITIAL/CONTINUE/FALLBACK 选节点并切 ctx；步后 observe；节点 features/archive 合并；base parent/恢复支持非最新节点 |
| 2026-12-18 | S2-M4 节点作用域 | `9ae2567` | 已推送 | `src/agents/agent.py`、`tests/test_node_scope.py` | 613 OK | tried/version_attempts/stale/lessons/stale_rounds 按节点保存/恢复；提交/切换/resume 接线 |
| 2026-12-18 | S2-M5 fallback hold | `17360d3` | 已推送 | `selector.py`、`config.py`、`agent.py`、测试 | 616 OK | FALLBACK 选中节点在 hold 窗口（默认 10 步）内保持，commit 后释放回 CONTINUE best；补齐 S2-M3/M4 集成测试 |

## 5. 变更记录

- 2026-12-18：创建本文；阶段 1（M1–M6）已完成并推送（见 doc 12），测试 577 OK。
- 2026-12-18：**S2-M1 完成并推送**（`82cfead`）：`selector.py` 纯逻辑（PlateauState/headroom/fallback_candidates/select_node）+ 16 单测，全量 593 OK；未接线 agent。
- 2026-12-18：**S2-M2 完成并推送**（`b981476`）：配置开关 + `RunState.monitor/node_scopes` 可选字段 + snapshot/restore 兼容，全量 598 OK。
- 2026-12-18：**S2-M3 完成并推送**（`3a73f62`）：monitor 选择/切换节点接入 agent（由 SEARCH_MONITOR_ENABLED 控制，默认关），全量 607 OK。
- 2026-12-18：**S2-M4 完成并推送**（`9ae2567`）：节点作用域 tried/stale/lessons/stale_rounds + node_scopes 持久化，全量 613 OK。
- 2026-12-18：**S2-M5 完成并推送**（`17360d3`）：FALLBACK 后 hold `fallback_node_id`（`SEARCH_FALLBACK_HOLD_STEPS=10`，commit 释放），全量 616 OK。
- 2026-12-18：**阶段 2（S2-M1 ~ S2-M5）完成**：默认 `SEARCH_MONITOR_ENABLED=false`，行为开关化；代码已推送 main；阶段 3 待开始。
