# 知识库审计：瓶颈、策略与组合策略

- 审计日期：2026-12-06
- 审计对象：`knowledge_base/`
- 对照材料：
  - 本仓库论文 `kernelgrow.pdf`（Table 2 / §3.2）
  - NVIDIA Nsight Compute Compute Triage Guide
  - NVIDIA Nsight Compute Profiling Guide
  - NVIDIA CUDA C++ Best Practices Guide
  - NVIDIA CUTLASS 仓库（`include/cute/arch`、`include/cutlass/gemm`）
- 审计方式：加载知识库、统计挂载关系、静态检查文档、token Jaccard 相似度、与官方 profiling 症状清单交叉对照

> **2026-12-06 更新**：跨 GPU 迁移性不足的 `reference/` 统计已从运行时移除，
> `knowledge_base/reference/` 目录已删除；synergy 和 risk 不再加载或注入 prompt。
> 唯一保留的强特征是 DRAM saturation BIND 规则，存放于
> `knowledge_base/bind_rules.json`。本文中关于 synergy/risk/reference 的段落是当时的审计记录。
>
> **2026-12-06 落地**：新增 `atomic_contention`、`lsu_wavefront_bound`、
> `instruction_cache_bound`、`memory_fence_bound`、`local_memory_spill` 五个类别；
> 合并三对近似重复策略（`kernel_fusion`→`fused_operations`、
> `mbarrier_pipeline_synchronization`→`async_pipeline_sync_reduction`、
> `register_tiling_gemm`→`register_blocking`）；组合成员去重；修复
> `gemm_softmax_fusion` 的跨 route 成员。当前为 24 个瓶颈（22 kernel + 2 launcher）、
> 99 个唯一技术、155 条单技术引用、45 条组合引用。`sm_103a` / `sm_120` 的
> 架构过滤已用静态单测验证（无对应硬件，未做真机运行）。本文第 6 节的
> 102/147/30 是审计时的历史数字。

---

## 1. 结论摘要

| 维度 | 结论 |
|---|---|
| 瓶颈 | 19 类基本正交，与论文 Table 2 完全一致；但覆盖不完备，缺少 atomic、LSU wavefront、instruction/constant cache、memory fence 等独立类别；`dependency_latency_bound` 与 `shared_memory_bandwidth_saturated` 对 `short_scoreboard` 的归属存在歧义 |
| 策略 | 覆盖面广，但 147 条引用中有 45 条是重复挂载；约 10 条明显错挂；至少 3 对策略文档近似重复；6 篇 Code Example 使用了生成 prompt 禁止的 vendor 库 |
| 组合 | 30 个组合的架构变体本身合理；但 13/30 在 A100 上架构不兼容，3 个组合包含近似重复成员，1 个组合是另一个的子集，且缺少按目标 GPU / 主瓶颈过滤 |
| 总体 | 方向和框架正确，不需要重写；需要“收紧策略挂载 + 增加 3 个瓶颈类别 + 增加架构过滤 + 补实测数据” |

---

## 2. 瓶颈分类审计

### 2.1 与论文对齐

- 19 个瓶颈名称与论文 Table 2 完全一致。
- 17 个 kernel 路由，2 个 launcher 路由（`api_overhead_dominant`、`transfer_bandwidth_limited`）。
- 诊断方式分布：`code` 3 个、`code+ncu` 3 个、`ncu` 13 个。
- 102 个唯一 technique、147 条单技术引用，也与论文数字一致。

### 2.2 对照 NVIDIA 官方症状清单

NVIDIA Compute Triage Guide 的症状分类中，以下类别在当前 19 个瓶颈里没有独立位置：

| 官方症状 | 关键信号 | 当前知识库状态 | 判断 |
|---|---|---|---|
| L2 atomic throughput（§3.7.1） | `lts__t_sectors_srcunit_tex_op_atom` 高、long_scoreboard 高、lg_throttle/drain | `atomic_optimization` 只挂在 `insufficient_parallelism` | 缺类别，策略错挂 |
| LSU queue pressure / wavefront-bound（§3.5.2） | `lg_throttle`、L1TEX wavefronts 高、DRAM 未饱和 | 无对应类别，容易被误判为 memory_bandwidth/latency | 缺类别 |
| Constant / instruction cache 压力（§3.6.6） | `imc_miss`、`no_instructions`、constant/I-cache miss | 无类别、无对应指标；只有 `constant_memory_usage` 策略 | 缺类别 |
| Memory fence / cache invalidation（§3.7.2） | `membar`、`__threadfence*`、`grid.sync` | `synchronization_bound` 只描述 CTA barrier | 覆盖不全 |
| Local memory / register spill（§3.7.3） | local load/store sectors、stack frame、`lg_throttle` | `low_occupancy_register_pressure` 定义提到 spill，但信号只看 occupancy | 一个类别混了两个症状 |

### 2.3 信号歧义

`dependency_latency_bound` 当前的 profiler signal 为：

```text
stalled_wait / short_scoreboard dominant
```

NVIDIA 的定义：

- `stalled_wait`：固定延迟执行依赖，是真正的 ILP 问题。
- `short_scoreboard`：MIO 依赖，主要是 shared memory、special math、dynamic branch。

因此 `short_scoreboard` 会让 shared-memory-bound kernel 被误判为 dependency-latency-bound。建议从 `dependency_latency_bound` 中删除 `short_scoreboard`，只保留 `stalled_wait`。

`low_occupancy_register_pressure` 同时覆盖：

- 寄存器限制 occupancy
- 寄存器 spill 到 local memory

官方 triage 将两者分开处理。建议补 local memory/spill 信号，或新增 `local_memory_spill` 类别。

### 2.4 NCU 指标与分类的耦合

`src/agents/profiling.py:39` 的 30 个 detail 指标只包含 4 个 stall reason：

```text
long_scoreboard / short_scoreboard / wait / barrier
```

没有采集：

```text
mio_throttle, lg_throttle, tex_throttle, math_pipe_throttle,
no_instructions, imc_miss, dispatch_stall, drain, membar, branch_resolving
```

因此即使新增 atomic / LSU / I-cache / fence 类别，当前 NCU 证据也无法诊断。

另外 `src/agents/profiling.py:161` 的 `UTILIZATION_METRICS` 已定义并导出，但没有任何调用方；其中包含判断 shared-memory 饱和所需的 `l1tex__data_pipe_lsu_wavefronts_mem_shared`。

**结论：当前 19 类不是完备集，而是“当前 30 个指标能诊断的子集”。补类别前必须先补指标。**

---

## 3. 策略审计

### 3.1 数量与挂载结构

```text
147 条 bottleneck × technique 引用
102 个唯一 technique
 72 个只挂 1 个瓶颈
 30 个挂 2~7 个瓶颈
 45 条是重复引用
```

45 条重复引用本身不是错误：同一个技术可以服务多个瓶颈。但其中部分因果链很弱。

### 3.2 明显错挂

| 技术 | 挂载数 | 文档自述瓶颈类型 | 问题 |
|---|---:|---|---|
| `bank_conflict_padding` | 7 | shared memory bank conflicts | 挂到 DRAM bandwidth、instruction mix、hybrid、dependency latency、L2；其中 5 个没有直接因果 |
| `memory_layout_permutation` | 5 | memory latency / bank conflicts / L2 | 挂到 instruction_mix 和 dependency_latency 依据很弱 |
| `fast_math_optimization` | 2 | compute throughput | 挂到 `memory_bandwidth_saturated` 没有因果：减少计算不会降低 DRAM 流量 |
| `integer_arithmetic_optimization` | 2 | compute / integer efficiency | 挂到 `l2_bandwidth_saturated` 没有因果：地址算术不产生 L2 请求 |
| `shared_memory_optimization` | 2 | occupancy / shared memory | 挂到 `memory_bandwidth_saturated` 没有直接因果 |
| `spill_elimination` | 2 | register spill / memory | 主因是寄存器压力，挂 L2 只是 spill 流量的次生现象 |
| `persistent_kernels` | 2 | API launch overhead | 文档说 API overhead，但挂到 `insufficient_parallelism`；JSON 描述用“填满 device”作 justification，文档与挂载不一致 |

`bank_conflict_padding` 的问题最典型：`optimization_database.json` 中有 6 条逐字相同的 description：

```text
Pad shared-memory row stride ... so lanes hit distinct banks
```

当它挂在 `memory_bandwidth_saturated`、`instruction_mix_suboptimal`、`hybrid_bound`、`dependency_latency_bound` 下时，描述没有解释为什么这些瓶颈能用 padding 解决。

### 3.3 近似重复策略

按正文 token Jaccard 相似度，最明显的三对：

| 相似度 | 策略 A | 策略 B | 判断 |
|---:|---|---|---|
| 0.36 | `fused_operations` | `kernel_fusion` | 同一件事（kernel fusion），分别挂在 hybrid_bound 和 api_overhead_dominant |
| 0.34 | `async_pipeline_sync_reduction` | `mbarrier_pipeline_synchronization` | 同一件事（mbarrier / cuda::pipeline 替代 `__syncthreads`） |
| 0.32 | `register_blocking` | `register_tiling_gemm` | 同一件事（register tiling/blocking），通用版 vs GEMM 版 |

其他同族重叠（不一定是错误，但值得人工复核）：

```text
memory_compute_overlap / multi_stage_software_pipeline / cp_async_pipelining
cache_blocking_algorithms / shared_memory_tiling
instruction_level_parallelism / multiple_accumulators
cluster_geometry_tuning / thread_block_cluster
register_pressure_reduction / spill_elimination
tma_async_copy / tma_swizzle_bank_conflicts
```

### 3.4 Code Example 与库禁令冲突

生成 prompt 禁止 torch/ATen/cuBLAS/cuDNN/CUTLASS/CUB/Thrust，但以下策略的 Code Example 中出现 vendor 库：

| 文档 | Code Example 中的库 |
|---|---|
| `tcgen05_blackwell` | CUTLASS / CuTe |
| `tma_swizzle_bank_conflicts` | CUTLASS / CuTe |
| `tensor_core_precision_tuning` | cuBLAS |
| `work_distribution_optimization` | Thrust |
| `algorithmic_changes` | CUB |
| `stream_compaction` | CUB |

另有 59 篇文档提到 CUTLASS、17 篇提到 CuTe，多数位于 Principle/References，属于引用，不构成代码冲突；上述 6 篇需要改写或显式标注“仅作参考，禁止调用”。

静态检查还发现 28 篇 Code Example 含 `...`，部分示例是片段而非完整 kernel；这与论文所述“validated kernels”存在差距，但生成 prompt 已声明示例仅作上下文，不要求逐字复制。

### 3.5 架构覆盖

按 Overview 的 Target architecture 行粗略分类：

```text
81 篇 all/mixed
10 篇 sm_80+（Ampere 及更新）
 9 篇硬性 sm_90+（Hopper 及更新）
 2 篇 sm_100a / sm_101a（Blackwell）
```

知识库没有把 target architecture 解析成结构化字段，菜单也不按目标 GPU 过滤。

按当前菜单统计，A100 上不兼容的条目：

| 瓶颈 | 总候选 | A100 不兼容 |
|---|---:|---:|
| `compute_throughput_saturated` | 32 | 16 |
| `memory_bandwidth_saturated` | 34 | 11 |
| `memory_latency_bound` | 33 | 10 |
| `l2_bandwidth_saturated` | 24 | 10 |
| `shared_memory_bandwidth_saturated` | 21 | 7 |

`compute_throughput_saturated` 的菜单中约一半在 A100 上不可用，这是当前最大的菜单噪声来源。

B300 的 compile target 为 `sm_103a`，但所有 Blackwell 策略只写 `sm_100a / sm_101a`，没有策略显式覆盖 `sm_103a`。

### 3.6 实测数据覆盖

```text
策略风险画像：85 / 102
策略 adjx：24 / 85
组合风险画像：21 / 30
组合 adjx：4 / 21
反作弊映射：19 / 132（102 策略 + 30 组合）
```

5 个 kernel 瓶颈没有任何 synergy 行：

```text
memory_bandwidth_saturated
cache_inefficient
thread_divergence_high
wave_quantization
l2_bandwidth_saturated
```

其中 `memory_bandwidth_saturated` 是最常见的瓶颈之一，但策略选择 prompt 中的 `MEASURED SYNERGY` 为空。

### 3.7 描述重复

```text
147 条 optimization 条目
123 条唯一 description
 40 条与其它条目共享 description
 16 组重复 description
```

最严重的重复：

- `bank_conflict_padding`：6 条逐字相同
- `memory_layout_permutation`：4 条逐字相同
- `cache_access_hints`：3 条逐字相同
- `tma_swizzle_bank_conflicts`：3 条逐字相同

这说明按瓶颈定制的“为什么这个技术能解决这个瓶颈”说明不足，部分条目只是复制粘贴。

---

## 4. 组合策略审计

### 4.1 清单与规模

```text
30 个组合
成员数 2~6
28 个 kernel 可达，2 个 launcher-only（api_overhead_stack、pcie_transfer_pipeline）
```

### 4.2 组合内成员重复

| 组合 | 重复成员 | 相似度 |
|---|---|---:|
| `sm80_gemm_cpasync_multistage` | `register_tiling_gemm` + `register_blocking` | 0.32 |
| `async_sync_elimination` | `async_pipeline_sync_reduction` + `mbarrier_pipeline_synchronization` | 0.34 |
| `gemm_softmax_fusion` | `kernel_fusion` + `fused_operations` | 0.36 |

这三个组合都在“同一件事做两遍”。尤其 `gemm_softmax_fusion` 同时包含 `kernel_fusion` 和 `fused_operations`，两个文档的原理几乎一样。

### 4.3 子集与替代关系

- `wave_quantization_fix` 是 `streamk_load_balanced` 的子集（成员完全被后者覆盖）。
- `shared_memory_tiled_swizzle` 同时使用 `bank_conflict_padding` 和 `access_pattern_swizzling`，这是两种可替代的 bank-conflict 解法。
- `cache_blocking_prefetch` 与 `latency_hiding_upgrade_path` 有 2/3 成员重叠。

### 4.4 跨 route 污染

`gemm_softmax_fusion` 是 kernel 可达组合，但成员包含 `kernel_fusion`。

`kernel_fusion` 在单技术菜单中只挂在 `api_overhead_dominant`（launcher）。因此：

- 作为单技术，kernel 瓶颈不能选 `kernel_fusion`；
- 作为 `gemm_softmax_fusion` 成员，kernel 瓶颈可以选到它。

这是 route 过滤不一致。

### 4.5 架构过滤缺失

30 个组合中，A100 上不兼容的有 13 个：

```text
async_sync_elimination
cluster_coordination
setmaxnreg_ws_reallocation
sm100_gemm_blockscaled_fp8
sm100_gemm_mixed_tma_cpasync
sm100_gemm_tcgen05_mainline
sm90_gemm_cpasync_warpspecialized
sm90_gemm_mixed_input
sm90_gemm_sparse
sm90_gemm_tma_no_ws
sm90_gemm_tma_warpspecialized
sm90_persistent_ws_rasterized
tma_multicast_swizzle
```

H100 上不兼容的有 3 个（三个 sm100 组合）。

### 4.6 相关性过滤过宽

`combinations_for()` 当前对 kernel 路由使用“任一成员有交集”：

```text
shared_memory_tiled_swizzle      可达 7 个瓶颈
sm90_gemm_tma_warpspecialized    可达 6 个
sm100_gemm_*                     可达 5~6 个
gemm_softmax_fusion              可达 thread_divergence_high、insufficient_parallelism 等
```

组合本身没有错，但缺少“主瓶颈”标签，导致不相关的 recipe 出现在菜单中。

### 4.7 与 CUTLASS 对照

CUTLASS 仓库的架构家族与当前组合可以对应：

```text
sm80_mma_multistage        -> sm80_gemm_cpasync_multistage
sm90_gmma / TMA / sparse   -> sm90_gemm_* 五个变体
sm100_umma / TMEM / TMA    -> sm100_gemm_* 三个变体
streamk / splitk           -> streamk_load_balanced / splitk_reduction
```

这些架构变体本身是合理的。CUTLASS 中还有当前知识库未覆盖的变体，例如 `sm100_gemm_cpasync_warpspecialized`、`sm100_blockscaled_sparse_mma`、sm80 sparse 等，但属于长尾，不是必须补齐。

---

## 5. 建议优先级

### P0：架构过滤

给每个策略/组合增加结构化字段：

```text
min_compute_capability: 80 / 86 / 89 / 90 / 100 / 103
```

来源可以是 markdown frontmatter，或在加载时从 Overview 的 Target architecture 行解析。菜单渲染时按 `GPU_SM` 过滤。

预期效果：

- A100 上 `compute_throughput_saturated` 从 32 个候选降到约 16 个；
- `memory_bandwidth_saturated` 从 34 降到约 23；
- 13/30 组合不再出现在错误架构上。

### P0：收紧策略挂载

优先处理：

```text
bank_conflict_padding:           7 -> 2~3
memory_layout_permutation:       5 -> 3
fast_math_optimization:          从 memory_bandwidth 删除
integer_arithmetic_optimization: 从 l2_bandwidth 删除
shared_memory_optimization:      从 memory_bandwidth 删除
spill_elimination:               重新评估是否挂 l2_bandwidth
persistent_kernels:              统一文档与挂载
```

### P1：补瓶颈类别与 NCU 指标

1. `atomic_contention`
   - 信号：`lts__t_sectors_srcunit_tex_op_atom`、高 long_scoreboard、lg_throttle/drain
   - 策略：`atomic_optimization`、`block_reduction_pattern`、`warp_reduction_pattern`、histogram privatization

2. `lsu_wavefront_bound` / `memory_pipe_throttle`
   - 信号：`lg_throttle`、L1TEX wavefronts、sectors/request、DRAM 未饱和
   - 策略：`vectorized_memory_access`、`memory_coalescing_optimization`、`data_layout_transformation`

3. `instruction_cache_bound` / `constant_cache_bound`
   - 信号：`no_instructions`、`imc_miss`、constant/I-cache hit rate
   - 策略：`loop_fusion_optimization`、`loop_unrolling`、`constant_memory_usage`、`read_only_cache_optimization`

4. `memory_fence_bound`
   - 信号：`membar`、`__threadfence*`、grid.sync
   - 策略：`reduce_synchronization_frequency`，必要时新增 fence-scope 策略

同时把对应 stall reason 和 atomic/wavefront 指标加入 `PROFILE_METRIC_GROUPS`。

### P1：修正信号

- `dependency_latency_bound` 删除 `short_scoreboard`，只保留 `stalled_wait`。
- `low_occupancy_register_pressure` 补 local memory/spill 信号，或拆出 `local_memory_spill`。

### P2：去重与数据补齐

- 合并 3 对近似重复策略，或从对应组合中删除重复成员。
- `wave_quantization_fix` 与 `streamk_load_balanced` 保留一个，或明确“简单版/高级版”。
- 6 篇含 vendor API 的 Code Example 改写为原生 CUDA。
- 补 5 个瓶颈的 synergy、17 个策略/9 个组合的 risk 数据。
- 组合增加 primary bottleneck 标签，按主瓶颈过滤，而不是“任一成员交集”。

---

## 6. 与论文数量对齐

```text
瓶颈：        19 / 19          ✅
单技术：      102 / 102        ✅
单技术引用：  147 / 147        ✅
组合：        30 / 26          ❌ 多 4 个
总引用：      177 / 173        ❌ 多 4
唯一策略：    132 / 128        ❌ 多 4
```

多出的 4 个组合来自 2026-12-03 的提交 `4087204`：

```text
cache_blocking_prefetch
divergence_instruction_balance
occupancy_codesign
shared_memory_tiled_swizzle
```

结论：瓶颈和单技术完全对齐论文；组合比论文多 4 个，属于快照差异，不是分类错误。

---

## 7. 审计局限

- 本次是静态审计，没有逐个编译/运行 102 个策略的 Code Example；vendor API 和片段化示例的结论来自文本检查。
- 架构分类从 Overview 的自由文本解析，是近似值；具体 GPU 兼容性应以 `nvcc` 和 `cudaDeviceProp` 为准。
- 近似重复使用 token Jaccard 相似度，是候选列表，不等同于最终合并决定。
- 论文与当前知识库存在快照差异（4 个新增组合），部分统计数字不对齐属于预期。

---

## Sources

- [NVIDIA Nsight Compute Compute Triage Guide](https://docs.nvidia.com/nsight-compute/ComputeTriage/)
- [NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
- [NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [NVIDIA CUTLASS repository](https://github.com/NVIDIA/cutlass)
- [TensorRT-LLM Nsight Compute bottleneck guide](https://github.com/nvidia/tensorrt-llm/blob/530bc969338517c430b3bdb1e69d7ed8d0589129/.claude/skills/perf-nsight-compute-analysis/references/bottleneck-guide.md)

---

## 8. 二次审计（2026-12-06，对照当前代码与 `kernel-cuda-init/level1-oneshape`）

### 8.1 覆盖：19 类是否满足全部算子瓶颈

- 与公司 `reference/company_database.json` 逐条比对：19 个瓶颈名称、147 条单技术引用完全一致；
  差异只在本地新增的 `route` / `diagnosis_method` 与改写过的 `profiler_signals`。
- 但 `profiler_signals` 有 4 条被截断在 `(e.g.` / `(i.e.`：`instruction_mix_suboptimal`、
  `low_occupancy_register_pressure`、`wave_quantization`、`synchronization_bound`；已按参考库补全。
- `dependency_latency_bound` 的 `stalled_wait / short_scoreboard` 会让 shared-memory 受限的
  kernel 被误判；已改为只认 `stalled_wait`，并注明 dominant `short_scoreboard` 指向
  `shared_memory_bandwidth_saturated` / `memory_bank_conflicts`。
- 官方 triage 清单里仍缺独立类别的：atomic 争用、LSU wavefront / lg_throttle、instruction/constant
  cache、memory fence。它们现在只能落在相邻类别，靠新增的 stall 指标（`lg_throttle`、`mio_throttle`、
  `math_pipe_throttle`、`not_selected`、`no_instruction`、`imc_miss`、`drain`、`membar`、
  `branch_resolving`）和 `L2 atomic sectors`、`FP64 pipe` 来区分。**新增类别是对齐论文的破坏性改动，
  本次不做，只保留证据。**

### 8.2 策略挂载

- 删除 10 条无因果依据的挂载（审计 §3.2 的 P0 项）：`bank_conflict_padding` 7→2、
  `memory_layout_permutation` 5→3、`fast_math_optimization` 从 `memory_bandwidth_saturated` 删除、
  `integer_arithmetic_optimization` 从 `l2_bandwidth_saturated` 删除、`shared_memory_optimization`
  从 `memory_bandwidth_saturated` 删除。
- 补 2 条缺失挂载（都是已有文档、只是没有瓶颈引用）：`algorithmic_changes` →
  `insufficient_parallelism`（串行前缀和/累积积改为分块扫描 + carry），`fused_operations` →
  `high_level_inefficiency`（多 kernel 的 reset/reduce/finalize 融合）。
- 结果：单技术引用 147→139，唯一技术仍 102；与论文的 147 不再逐字一致，差异是修正后的账。

### 8.3 组合策略

- 原实现按“任一成员交集”挂载，112 条引用（论文 26 条），一个 GEMM recipe 会出现在 5-7 个
  不相关瓶颈下。改为在 `optimization_database.json` 里按各组合 Overview 自述的瓶颈**显式挂载**：
  36 条引用、30 个组合全部可达（`two_stage_reduction` 同时挂在 `high_level_inefficiency` 与
  `insufficient_parallelism`，前者是 12-04 跑出 2.17x 的那条路）。后续补齐
  `cache_blocking_prefetch` → `cache_inefficient`、`divergence_instruction_balance` →
  `instruction_mix_suboptimal`，当前为 **38 条引用**。
- 加载器现在校验“每个组合至少被一个瓶颈挂载”，避免静默失效。

### 8.4 架构过滤

- 加载时从 Overview 的 `Target architecture` 解析 `sm_NN` 下限；组合取成员下限的最大值。
- `techniques_for` / `combinations_for` 接受 `GPU_SM` 并过滤。A40（sm_86）上
  `compute_throughput_saturated` 从 15 单技术/10 组合降到 10/2；10 个单技术（TMA、wgmma、
  tcgen05、cluster、setmaxnreg…）与 13 个组合不再进入菜单。

### 8.5 仍缺失（建议下一步）

- 算子族配方：scan（并行前缀和）、conv（implicit GEMM / depthwise / transposed）、
  norm/loss（单趟融合 + fp32 累加而非 fp64）、pooling、elementwise 流式。现有 102 篇是“技术”
  而非“算子族 playbook”，LLM 只能靠 `algorithmic_changes` 泛化。
- 组合的实测先验：39 条 synergy 仍只覆盖 5 个瓶颈，`memory_bandwidth_saturated`、
  `cache_inefficient`、`thread_divergence_high`、`wave_quantization`、`l2_bandwidth_saturated` 为空。
- 新增瓶颈类别（atomic / LSU / icache / fence）需要同步 NCU 指标与菜单，改动面大，需单独立项。

---

## 9. 首轮 30 步运行（`l1-30step-1206`，A40 / sm_86）暴露的问题

运行在 001 第 13 步、037 第 16 步、089 第 21 步时被手动停止（发现问题后暂停，非跑完）。

### 9.1 037_FrobeniusNorm / 023_Softmax 的校验是真空的（benchmark 问题，未修）

- 用**函数体为空**的 `launch_gpu_implementation` 跑 driver：037、023 报 `passed: 2/2 checks`，
  其余 98 个算子正确报 FAIL（100 个算子全量探测）。原因：输出量级（037 约 5e-4）远小于
  `atol=1e-2`，全零输出即可通过 `allclose`。
- 037 的 seed 本身只写了 12.5% 的输出：`frob_scale_kernel` 用 `min(n/256, 65535)` 个 block、
  每线程一个元素、无 grid-stride，而 n = 134,217,728。
- 后果：037 上测到的 2.48 → 1.12 ms（2.22x）以及冒烟测试的 2.25x **都是未经验证的数字，不是
  真实收益**；第 9 步写满全部输出的候选（0.39x）反而被提交门槛拒绝。
- 与 `reference/kernel_cheating_anti_patterns.md` C4 记录一致（点名 037/023 为 tolerance-vacuum
  算子，诚实值 0.77-1.8x）。
- 处置：harness 在初始化后运行同一个空 kernel 探针，命中则写 `UNVERIFIED.txt`、在
  `optimization_log.jsonl` 和结束日志里标记；**不拒跑、不修 driver**。根因在
  `kernel-cuda-init` 的 driver（需要结构化输入或纯相对容差）和 seed，需在该仓库修。

### 9.2 知识库：张量核文档对 fp32 任务有误导

- `tensor_core_precision_tuning` 称 TF32 "precision close to FP32" / "drop-in replacement"，
  `tensor_core_utilization` 的 pitfall 只催促"FP32 必须转 TF32"。
- 实测 001（fp32）：第 5/10/12 步三个策略的首次候选都是单次 TF32，`maxdiff` 逐位相同
  （0.0724392，确定性精度误差）；保留张量核的两次 3xTF32 修复为 0.59x、0.94x，第三次修复放弃
  张量核（0.91x）；均未提交。
- 处置：在 `tensor_core_utilization`、`mma_sync_instructions`、`tensor_core_precision_tuning`
  的 Runtime Pitfalls 各加一条带出处的实测陷阱。**未**写入 `cheating_by_strategy.json`：
  那 19 条是审计确认的作弊映射，而这是被校验正确拦下的失败，来源不同。

### 9.3 流程

- "never-tried 优先"只写在 prompt 里不起作用：089 在同一份代码上 20 步只用了 13 个不同策略
  （`cache_access_hints` 4 次）。改为按"当前代码版本"硬排除已试条目，提交后清空。
- 瓶颈类在当前版本上 3 次无提交或菜单耗尽即从诊断菜单移除；全部移除则结束该算子。
- 早停原先只在"刚提交"时触发，饱和后空转的 20 步一次都没问；现在连续 4 步无提交也会问，
  并复用该步已有的 NCU 测量。
- 修复环遇到与上一次**完全相同**的错误报告 2 次即放弃该候选。

### 9.4 第二轮运行（`l1-30step-1206-v2`）：fp32 任务上的 FP16 hi/lo 拆分

运行在 001 第 3 步、050 第 3 步时被手动停止；089 在第 5 步经 drought 早停正常结束。

- 001 的 V2（`tensor_core_utilization`，记为 1.71x、累计 14.23x）把 fp32 操作数拆成 FP16 的
  hi + lo，用 FP16 张量核做三次 MMA。它通过了 driver 的两种输入分布并被提交。
- 实测（同一校验口径，只换输入量级，对照 V1 纯 fp32）：输入 ×1e5 → 输出 inf；×1e-6 →
  相对误差 2.8%；×1e-9 → 输出 4,194,304 个元素全为 0。V1 在全部量级保持约 2e-6。
  **001 在该轮的可信最好结果是 V1：8.54 → 1.027 ms（8.31x）。**
- 模型的推理原文是 "Values likely not huge. FP16 safe."，即依据测试输入分布推断值域（C1/C9）。
  该步生成 prompt 的 ANTI-CHEAT 段为空：`tensor_core_utilization` 不在 19 条映射内。
- 同一模式在 12-04 的历史运行里已被提交过两次：`ncu-verify/003` V2（1.13x）与
  `refactor-smoke/003` V2（4.75x）。三次运行、两个算子、两个策略。
- 真正的 3xTF32（上一轮第 10 步的修复产物）在全部量级相对误差稳定在约 2e-5：TF32 保留
  fp32 的 8 位指数，FP16 只有 5 位。§9.2 加的陷阱只写了"需要三次 MMA 拆分"，没有限定窄类型，
  已补充"拆分必须用 TF32"及上述实测。
- 处置：
  1. 生成 prompt 的 CODE CONTRACT 对**所有**策略加入"对 dtype 完整值域有效、不得依据测试输入
     推断值域、不得经由更窄类型"的硬约束。
  2. harness 为 fp32-only 时，候选代码出现半精度类型/转换/`f16.f16` MMA 即在编译前拒绝
     （新失败类型 `contract`），进入修复环。100 个种子 0 命中；52 个历史提交版本命中 3 个，
     即上述三个。
- 该静态检查只覆盖类型级降精度；单次 TF32（不含半精度类型）仍靠 driver 容差拦截，其它形式的
  值域假设它看不到。根本缺口是 driver 只测 `randn` 与 `randn+offset` 两种分布。

050_conv 的三个提交版本与 `torch::conv2d` 逐位相同（2,323,200/2,323,200），1.036 → 0.170 ms
（6.1x）成立。

### 9.5 第三轮运行（`l1-30step-1206-v3`）：静态检查的误报（我引入的 bug，已修）

运行在 001 第 10 步、050 第 7 步时被手动停止；089 在第 5 步经早停正常结束。

- 050 第 7 步的候选被 `contract` 检查拒绝，命中标记是裸的 `half`。该候选是纯 fp32 kernel，
  `half` 只是循环变量：`for (int half = 0; half < 2; ++half)`。代码中没有任何半精度类型、
  转换或 FP16 MMA。**这是 §9.4 新增检查的误报。**
- 原正则把裸 `half`/`half2` 当作 CUDA 半精度类型名；补的回归用例显示 9 种把 `half` 当普通
  标识符的写法全部被误判。§9.4 的"100 个种子 0 命中、52 个提交版本只命中 3 个"统计属实，
  但只覆盖了提交版本和种子，其中恰好没有名为 `half` 的变量，不能证明无误报。
- 实际损失：一次 11.6 秒的修复调用，模型把 `half` 改名为 `part`（4 行），未改动逻辑；
  该步结果（0.90x，未提交）不受影响，050 的 5.54x 不受影响。
- 修复：`__half`、`__float2half*`、`f16`/`bf16` MMA 等无歧义标记照旧；裸 `half`/`half2`
  仅在类型位置（声明、指针、模板实参、类型转换）才计入。
- 复核范围扩大到磁盘上全部 315 段生成代码（提交版本、失败候选、全部 LLM 回复中的代码块、
  种子）：命中 8 段，全部含无歧义半精度标记；仅因裸 `half` 命中的 0 段；含无歧义标记而漏检
  的 0 段。
- 局限：裸词规则是对 C 语法的启发式匹配而非解析器，非常规声明写法仍可能误判；三个真实案例
  用的都是无歧义标记，不依赖该规则。

本轮中该检查之外的机制表现：001 第 3 步选中 `tensor_core_utilization` 时直接生成了 TF32 三次
MMA 拆分（半精度标记 0），提交的 V2 与 V5 在 1e-9 至 1e5 全量级相对误差约 2e-5；三个算子
均无重复的（版本, 策略）选择；早停对 089 判停、对 001 与 050 判继续。

### 9.6 `tensor_core_utilization` 的先验与本机 fp32 任务上的实测（仅记录，未改统计）

`technique_synergy.md` 把 `compute_throughput_saturated × tensor_core_utilization` 列为最强的
真杠杆（adjx 2.079、commit 39%），选型 prompt 据此标注 `[TRUE LEVER]`。该统计来自 H800
（sm_90a）上 level1-3 的 fp16/fp32 混合任务。

四轮运行（A40 / sm_86，fp32 任务，容差 1e-2）里张量核相关策略共 9 次跑到计时：

| 轮次 | 算子 | 步 | 策略 | 相对当前版本 | 提交 |
|---|---|---|---|---|---|
| 1 | 001 | 5 | tensor_core_utilization | 0.59x | 否 |
| 1 | 001 | 7 | ampere_3xtf32_gemm | 0.53x | 否 |
| 1 | 001 | 10 | mma_sync_instructions | 0.94x | 否 |
| 1 | 001 | 12 | tensor_core_precision_tuning | 0.91x | 否 |
| 2 | 001 | 3 | tensor_core_utilization | 1.71x | 是，但为 FP16 拆分，已证伪（§9.4） |
| 3 | 001 | 3 | tensor_core_utilization | 1.11x | 是，TF32 拆分，值域实测通过 |
| 3 | 050 | 6 | tensor_core_utilization | 1.00x | 否 |
| 4 | 001 | 2 | tensor_core_utilization | 0.72x | 否 |
| 4 | 050 | 3 | tensor_core_utilization | 0.10x | 否 |

- 合法方案只提交了 1 次（第三轮 1.11x）。那一轮它替换的 fp32 版本偏慢（2.36 ms）；在 fp32
  版本为 1.0–1.2 ms 的其它轮次，同类方案为 0.59x–0.94x。
- 解释：fp32 任务上张量核必须走 3xTF32（三倍 MMA 数），在 A40 上约能做到 2.1 ms 量级，
  能否提交取决于被替换的 fp32 kernel 有多快。050（Cin=3 的卷积）形状不适合，两次均未提交。
- 样本只有 9 次、2 个算子，不足以修改公司统计；这里只说明该先验在"A40 + fp32"下的观察范围
  比 H800 混合精度统计弱得多。若要让选型在 fp32 任务上少走这条路，需要按精度/架构分层的统计，
  目前知识库没有。

### 9.7 提交门槛与计时噪声（`l1-30step-1206-v4`，001）

> 2026-12-06 决策：提交门槛已改为 **1.05x**。下文的 1.02x 数据保留为当时的测量记录。
> 2026-12-07 补充：门槛固定为 1.05x，与 GPU 型号无关；不做 per-GPU 标定。
> 达门槛候选的三次交替复测（`COMMIT_CONFIRM_RUNS=3`）只降低同一卡上的测量噪声，不改变门槛。

对 001 第四轮的全部提交版本用原 driver 各重测 6 次（版本交替运行；每次运行由 GPU 服务分配到四张卡之一，卡不固定——见 §9.9）：

| 版本 | 步 | 日志 e2e (ms) | 重测中位数 | 自身波动 | 对上一版增益 | 样本区间与上一版分离 |
|---|---|---|---|---|---|---|
| V0 | — | 8.463 | 8.469 | 2.6% | — | — |
| V1 | 1 | 1.243 | 1.220 | 2.1% | 6.94x | 是 |
| V2 | 4 | 1.213 | 1.195 | 1.9% | 1.021x | 否（区间重叠） |
| V3 | 5 | 1.154 | 1.128 | 3.1% | 1.059x | 是 |
| V4 | 8 | 1.061 | 1.074 | 2.9% | 1.050x | 是 |

- 提交门槛 1.02x 低于 001 的单次测量波动（2–3%）。第 4 步以 1.02x 提交的 V2
  （`wave_quantization_fix`）与 V1 无法区分，不能算作被验证的改进；V3、V4 可重复。
- 累计加速重测值为 7.88x（日志为 7.98x）。
- 影响：不产生错误结果（V2 代码正确），但版本链中会混入个别无效提交，且对应的
  (瓶颈, 策略) 会被记为一次"成功"。
- 可能的修法：对落在门槛附近（例如 < 1.05x）的候选重复测量后再判定。会增加评测时间，
  属于设计取舍，未实施。

### 9.8 用户确认（2026-12-06，后续更新）

- **037_FrobeniusNorm / 023_Softmax 的校验失效属于作弊问题**。最初的处置是“先记录，不改”，
  后来决定修根因：所有 driver 改为尺度感知比较 `kb_close`，023/037 的空 kernel 不再通过；
  037 的 seed 也改成 grid-stride 写满全部输出。
- `/data/lihl/code/kernel-cuda-init/` 的 `level1-oneshape` 现在包含本次 driver/seed 修复
  （driver 增加缩放输入用例，031/027/037 seed 已修）。
- `src/agents/agent.py` 的 `initialize()` 在种子需要修复时会把修复后的代码写回该目录的
  `init.cu`；该行为已确认保留。

### 9.9 计时波动的来源（100 个算子全量测量，仅记录，未改）

**调度**：GPU 服务每张卡一个 worker，各自固定 `CUDA_VISIBLE_DEVICES`，从同一队列串行取任务。
本次会话 GPU 服务日志中 1468 个任务，同一张卡上时间重叠的任务对为 0。即计时期间卡是独占的；
并发数不受卡数限制（GPU 服务按队列共享，40 个并发任务跑在 2 张卡上是正常用法）；
§9.7 初稿中“重测时主任务仍占用 GPU”的说法不成立，已更正。

**全量波动**（100 个种子，同一二进制各跑 8 次，卡由服务随机分配，全部成功）：

| 分位 | max/min |
|---|---|
| p50 | 1.0055 |
| p75 | 1.0194 |
| p90 | 1.0265 |
| p95 | 1.0312 |
| 最大 | 1.0697（070 转置卷积 3D） |

| 门槛 | 自身波动超过门槛的算子数 | 同一代码“单次对单次”误过门槛的概率（算子平均） |
|---|---|---|
| 1.02x | 23 / 100 | 1.96% |
| 1.03x | 6 / 100 | 0.52% |
| 1.05x | 2 / 100 | 0.20% |
| 1.08x | 0 / 100 | 0% |

**来源拆分**（同一二进制固定到每张卡各跑 6 次）：

| 算子 | 单卡内 max/min | 四卡中位数之间 max/min |
|---|---|---|
| 070 转置卷积 3D | 1.009 – 1.057 | 1.008 |
| 082 depthwise 卷积 | 1.022 – 1.071 | 1.036 |
| 001 矩阵乘 | 1.003 – 1.012 | 1.018 |
| 089 cumsum | 1.001 – 1.006 | 1.002 |
| 021 Sigmoid | 1.003 – 1.005 | 1.000 |

- 001：单卡内稳定（≤1.2%），但卡 2 比卡 0/1 稳定快约 1.8%。当前版本与候选被分到不同的卡时，
  会出现与代码无关的约 2% 差异；§9.7 中第 4 步的 1.02x 提交与此量级相符（未单独验证因果）。
- 卷积类：固定同一张卡仍有 5–7% 抖动，与分卡无关。
- 带宽型算子（cumsum、Sigmoid）两方面均在 0.6% 以内。

**可选修法**：
1. 同一算子的全部计时固定到同一张卡（消除卡间差异，不增加评测时间）。
2. 候选落在 1.02x–1.05x 时，候选与当前版本各复测后取中位数再判定。
3. 直接调高门槛：1.05x 可基本消除误提交，但会挡掉 3–6% 的真实改进（第四轮 001 的 V3、V4
   为约 5% 的可复现改进）。

**2026-12-06 决策**：采用方案 3，门槛改为 1.05x。
**2026-12-07 更新**：门槛固定 1.05x、与 GPU 型号无关，不做 per-GPU 标定；方案 2 的
“复测取中位数”以 `COMMIT_CONFIRM_RUNS=3` 的形式实现（同一卡上的短时噪声复测），
门槛本身不变。

仅 5 个算子做了按卡拆分，卡间差异的结论不宜外推到全部 100 个算子。
