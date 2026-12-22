# 搜索壳融合 · 远端对齐实施记录（16）

> 来源：用户提供的《本地修改与远端的差异清单（feat/search-fused → 待远端对齐）》
> 远端基线：`main @ f0050b0`（阶段 1–4 已完成，656 tests OK）；本地基线 `5ffb8e3` + 11 commits（669 passed, 1 skipped）
> 原则：按清单的**行为规格**在远端代码结构中实现等价行为；接口名（环境变量/JSON 字段）保持第 6 节契约；全部新行为默认关闭（2.2/2.3 除外，默认开）。
> 状态：**已全部对齐并推送**（代码 HEAD `e6d6351`，731 tests OK）。

## 1. 模块拆分

| 批次 | 模块 | 清单条目 | 默认 | 验收要点 |
|---|---|---|---|---|
| A | A1 提交门对比全局最优 | 1.1 `SEARCH_GATE_VS_BEST` | false | 探索基线慢于 best 时，候选须赢全局前沿才提交；主链不变 |
| A | A2 探索步技术轮换 | 1.2 `SEARCH_ROTATE_ON_EXPLORATION` | false | 探索步菜单并入该节点已试技术（禁选）；主链不并入 |
| A | A3 样本归档节点 | 2.4 `SEARCH_SAMPLE_ARCHIVE` + `SEARCH_ARCHIVE_ENABLED` | false | 未选中正确样本入节点池；SASS 机制呈现+sha256 去重+上限 50 |
| B | B1 GPU server profiler 全局互斥 | 2.1 | 开 | prefix 含 `ncu `/`nsys ` 的任务串行；非 profiler 不受影响 |
| B | B2 冷重启探针 | 2.2 `COLD_RESTART_PROBE` | true | 同编译产物两个独立进程各验证一次；True/False/None 三值；False 拒绝提交 |
| B | B3 NCU 退化停止 | 2.3 `NCU_DEGRADED_STOP` | true | 四条件同时满足才提前停；记录三证据 |
| C | C1 瓶颈四级分类 | 3.1 `SEARCH_PRIORITY_CLASSES` | false | 24 瓶颈标注 priority_class；缺省 P2 |
| C | C2 优先级行为规则 | 3.2 | false | P1 独占菜单；P1 stale 放行（15 步）；P3 门槛（headroom≤1.15 / P1 stale / P3 诊断）；空菜单回填 |
| C | C3 GEMM uplift | 3.2 规则 4 `SEARCH_GEMM_UPLIFT` | false | GEMM 且诊断非 compute_throughput_saturated 时注入 TC 配方 |
| C | C4 Roofline 证据 | 4 `ROOFLINE_PATH` | 空 | 可选加载器，命中附一行证据；与停止逻辑无耦合 |
| C | C5 状态与提示词 | 3.3 / 5 | — | RunState.p1_stale_steps（缺省 0）；大步/K 样本措辞对齐 |

## 2. 接口契约（必须保持）

环境变量：`SEARCH_GATE_VS_BEST`(false)、`SEARCH_ROTATE_ON_EXPLORATION`(false)、`COLD_RESTART_PROBE`(true)、`ARCHIVE_COLD_RESTART_GATE`(false)、`NCU_DEGRADED_STOP`(true)、`NCU_DEGRADED_STOP_FAILURES`(5)、`NCU_DEGRADED_STOP_STALE_ROUNDS`(1)、`SEARCH_ARCHIVE_ENABLED`(false)、`SEARCH_SAMPLE_ARCHIVE`(false)、`SEARCH_ARCHIVE_MAX`(50)、`SEARCH_ARCHIVE_SOURCE_REVIEW`(false)、`SEARCH_PRIORITY_CLASSES`(false)、`SEARCH_GEMM_UPLIFT`(false)、`SEARCH_P1_STALE_LIMIT`(15)、`SEARCH_P3_HEADROOM_GATE`(1.15)、`SEARCH_P3_TECHNIQUES`(9 个技术名逗号分隔)、`ROOFLINE_PATH`(空)。

数据契约：知识库瓶颈条目 `priority_class` ∈ {P1,P2,P3}（缺省 P2）；`RunState.p1_stale_steps: int = 0`（旧 state.json 缺省 0）；roofline JSON `{"gpu","rows":[{"operator","semantic","flops","dram_bytes","ai","engine","memory_bound_ms","compute_bound_ms","roofline_ms","bound"}]}`，`operator` = 任务目录名。

## 3. 进度记录

| 日期 | 批次/模块 | commit | 状态 | 测试 | 备注 |
|---|---|---|---|---|---|
| 2026-12-22 | 建立对齐计划 | 本文件 | 进行中 | 656 OK（基线） | 按批次 A→B→C 实施 |
| 2026-12-22 | A1 gate vs best | `e601c28` | 已推送 | 662 OK | `SEARCH_GATE_VS_BEST` 默认关 |
| 2026-12-22 | A2 探索步技术轮换 | `c72e9c4` | 已推送 | 668 OK | `SEARCH_ROTATE_ON_EXPLORATION` 默认关 |
| 2026-12-22 | A3 样本归档节点 | `ec53ad8` | 已推送 | 674 OK | `SEARCH_SAMPLE_ARCHIVE` 需配 `SEARCH_ARCHIVE_ENABLED` |
| 2026-12-22 | B1 profiler 全局互斥 | `325ec51` | 已推送 | 678 OK | GPU server `asyncio.Lock`，仅 profiler 任务串行 |
| 2026-12-22 | B2 冷重启探针 | `292e2cb` | 已推送 | 692 OK | `COLD_RESTART_PROBE` 默认开；三值 True/False/None |
| 2026-12-22 | B3 NCU 退化停止 | `4699f45` | 已推送 | 698 OK | `NCU_DEGRADED_STOP` 默认开；四条件同时满足 |
| 2026-12-22 | C1 瓶颈优先级分类 | `5863877` | 已推送 | 702 OK | 24 条目 `priority_class`，缺省 P2 |
| 2026-12-22 | C2 优先级菜单规则 | `2edc404` | 已推送 | 713 OK | P1 独占/stale/P3 门槛/空菜单回填；`p1_stale_steps` |
| 2026-12-22 | C3 GEMM uplift | `fcd9026` | 已推送 | 720 OK | `SEARCH_GEMM_UPLIFT` 默认关 |
| 2026-12-22 | C5 提示词措辞 | `54dd2d2` | 已推送 | 723 OK | 大步/K 样本措辞对齐 |
| 2026-12-22 | C4 Roofline 证据 | `e6d6351` | 已推送 | 731 OK | `ROOFLINE_PATH` 默认空；薄加载器 |

## 4. 变更记录

- 2026-12-22：接收用户差异清单，建立本文与模块拆分。
- 2026-12-22：批次 A/B/C 全部完成并推送；全量 **731 tests OK**（基线 656，+75）。所有新开关默认关闭，B2/B3 默认开。
