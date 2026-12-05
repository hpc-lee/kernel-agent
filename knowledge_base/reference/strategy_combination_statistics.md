# 策略与组合策略：实测训练数据汇总

> 本文只摘录 `knowledge_base/strategies/*.md`（102 篇）与 `knowledge_base/combinations/*.md`（26 篇）文档内部**基于真实跑批总结的统计数字与实测结论**，不复制策略正文。数据由脚本从历史 run 记录生成，各文档头部的 `Historical risk profile` 行即其出处。

## 0. 数据来源与口径

| 来源文件 | 覆盖 | 样本规模 | 生成方式 | 日期 |
| ----------------------------------------------------- | ------------------------ | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------ | ------------- |
| `strategies/*.md` 的 `Historical risk profile` 行 | 85/102 篇策略 | 99,040 selections | `kernelbench-bench/gen_risk_profiles.py`（跨模型 run 历史，模型无关，无 per-model 行） | — |
| `combinations/*.md` 的同上行 | 21/26 篇组合 | 25,543 selections | 同上 | — |
| `technique_synergy.md` | 39 个 (瓶颈×技术) 对 | 12,417 version-chain 增量 / 7,227 committed selections / 1,000 算子任务 | `scripts/kb_synergy.py` | 2026-10-25 |
| `bottleneck_statistics.md` | 19 个瓶颈画像 + 6 类算子 | ~73k 回放 NCU 样本（66,891 未提交 + 6,327 提交） | `kernelbench-bench/gen_bottleneck_statistics.py` | 2026-10-24/25 |
| 同上 §5 | launcher 路径 | 4,166 launcher rounds / 失败 3,926 | `launcher_analysis_samples.csv` × `technique_outcomes.csv` | 同上 |
| 同上 §6 | 早停充分性 | 47,849 次判定 | `sufficiency_samples.csv` | 同上 |

模型/硬件：glm-5.3 max + deepseek-v41-flash，level1-3 fp16/fp32，H800（sm_90a）。

指标定义（`technique_synergy.md`）：
- **commit%**：该 (瓶颈,技术) 对下产生"提交且更快"版本的比例。
- **adjx**：位置校正后增益 = 链内增量中位数 ÷ 同位置基线中位数（V1 基线 6.5x，V13+ 1.04x）。**>1.00 才算真杠杆**；raw 增量比有位置偏置，跨对不可比。
- **log-share**：该对占所属瓶颈全部 log 空间改进的份额（贡献在 log 空间可加）。
- **EV**：每次选择的期望超额增益 = commit% × (adjx − 1)。

## 1. 全量语料规模

- 策略/组合文档累计 **124,583 次选择**（99,040 + 25,543）。
- 最大单技术样本：bank_conflict_padding 3,824、integer_arithmetic_optimization 3,583、register_tiling_gemm 3,232、memory_layout_permutation 3,179、shared_memory_optimization 3,057、instruction_scheduling_optimization 2,933、access_pattern_swizzling 2,761、prefetching_strategies 2,619、register_pressure_reduction 2,551、algorithmic_register_reduction 2,482、redundant_computation_elimination 2,450、register_blocking 2,396。
- 最小样本：tail_effect_mitigation 105、memory_coalescing_optimization 118、stream_ordered_allocation 137、block_reduction_pattern 148、fma_conversion 173、fused_operations 182、grid_wave_alignment 184、loop_fusion_optimization 187。

## 2. 策略风险画像（85 篇有数据）

数值为该技术全部 selections 上的占比；adjx 仅 24 篇给出（其余为 `—`，即该文档未生成位置校正值）。

| 策略 | n | numerics-fail | compile-fail | cuda-error | adjx(仅 24 篇有) |
| ----------------------------------- | ---- | ------------- | ------------ | ---------- | ---------------- |
| access_pattern_swizzling | 2761 | 9% | 4% | 2% | 0.99 |
| adaptive_block_sizing | 339 | 4% | 13% | 2% | — |
| algorithmic_changes | 1573 | 12% | 12% | 4% | 1.04 |
| algorithmic_optimization | 858 | 14% | 15% | 5% | — |
| algorithmic_register_reduction | 2482 | 8% | 6% | 3% | 1.00 |
| asynchronous_execution | 435 | 4% | 26% | 4% | — |
| async_pipeline_sync_reduction | 899 | 7% | 8% | 4% | — |
| bank_conflict_padding | 3824 | 5% | 3% | 2% | 0.99 |
| block_reduction_pattern | 148 | 6% | 5% | 3% | — |
| block_size_adaptation | 1493 | 6% | 13% | 4% | — |
| broadcast_optimization | 963 | 6% | 4% | 2% | — |
| cache_access_hints | 1985 | 2% | 8% | 1% | — |
| cache_aware_algorithms | 615 | 7% | 10% | 4% | — |
| cache_blocking_algorithms | 1247 | 9% | 7% | 3% | — |
| compression_techniques | 320 | 10% | 34% | 1% | — |
| constant_memory_usage | 219 | 8% | 26% | 1% | — |
| cooperative_groups | 226 | 9% | 24% | 2% | — |
| cp_async_pipelining | 1537 | 9% | 9% | 3% | 1.00 |
| cuda_graphs | 552 | 8% | 33% | 37% | — |
| data_layout_transformation | 1721 | 9% | 10% | 4% | 1.02 |
| data_structure_optimizations | 525 | 9% | 15% | 5% | — |
| double_buffering | 1129 | 6% | 7% | 2% | — |
| dynamic_shared_memory | 370 | 5% | 8% | 3% | — |
| dynamic_smem_opt_in | 303 | 7% | 6% | 3% | — |
| fast_math_optimization | 449 | 5% | 12% | 0% | — |
| fma_conversion | 173 | 6% | 8% | 1% | — |
| fused_operations | 182 | 8% | 9% | 3% | — |
| grid_size_optimization | 1430 | 2% | 9% | 2% | 1.00 |
| grid_wave_alignment | 184 | 2% | 4% | 0% | — |
| hierarchical_tiling | 699 | 8% | 9% | 4% | — |
| instruction_level_parallelism | 1173 | 6% | 5% | 2% | — |
| instruction_reordering | 2108 | 6% | 3% | 1% | 0.99 |
| instruction_scheduling_optimization | 2933 | 8% | 6% | 2% | 1.00 |
| integer_arithmetic_optimization | 3583 | 6% | 5% | 2% | 0.99 |
| kernel_fusion | 450 | 5% | 15% | 7% | — |
| l2_cache_persistence | 447 | 1% | 12% | 4% | — |
| launch_bounds_tuning | 1794 | 3% | 5% | 1% | 0.99 |
| loop_fusion_optimization | 187 | 9% | 8% | 2% | — |
| loop_unrolling | 1083 | 2% | 2% | 0% | — |
| mathematical_transformation | 1474 | 9% | 7% | 2% | 1.00 |
| mbarrier_pipeline_synchronization | 711 | 7% | 8% | 3% | — |
| memory_coalescing_optimization | 118 | 4% | 10% | 2% | — |
| memory_compute_overlap | 1184 | 8% | 8% | 4% | — |
| memory_layout_permutation | 3179 | 9% | 5% | 3% | 1.00 |
| mma_sync_instructions | 1185 | 13% | 6% | 3% | — |
| multiple_accumulators | 1981 | 5% | 4% | 2% | 1.00 |
| multi_stage_software_pipeline | 542 | 8% | 9% | 3% | — |
| occupancy_api_tuning | 1253 | 2% | 6% | 1% | — |
| occupancy_memory_codesign | 2263 | 7% | 9% | 4% | 1.00 |
| persistent_kernels | 544 | 7% | 22% | 5% | — |
| prefetching_strategies | 2619 | 5% | 6% | 2% | 0.99 |
| programmatic_dependent_launch | 272 | 3% | 36% | 9% | — |
| read_only_cache_optimization | 392 | 4% | 6% | 1% | — |
| reduce_synchronization_frequency | 1555 | 7% | 7% | 3% | 0.99 |
| redundant_access_elimination | 1167 | 5% | 7% | 3% | — |
| redundant_computation_elimination | 2450 | 7% | 7% | 2% | 0.99 |
| register_blocking | 2396 | 7% | 7% | 3% | 1.00 |
| register_pressure_reduction | 2551 | 5% | 5% | 2% | 0.99 |
| register_tiling_gemm | 3232 | 8% | 6% | 3% | 1.01 |
| resource_balanced_design | 1146 | 6% | 11% | 3% | — |
| setmaxnreg_register_reallocation | 903 | 6% | 7% | 1% | — |
| shared_memory_blocking | 1370 | 6% | 6% | 3% | — |
| shared_memory_optimization | 3057 | 8% | 9% | 4% | 1.00 |
| shared_memory_reuse | 1391 | 6% | 6% | 3% | — |
| specialized_instruction_usage | 680 | 8% | 5% | 1% | — |
| spill_elimination | 757 | 3% | 3% | 1% | — |
| stream_ordered_allocation | 137 | 5% | 15% | 2% | — |
| tail_effect_mitigation | 105 | 6% | 11% | 5% | — |
| temporal_locality_optimization | 567 | 6% | 9% | 2% | — |
| tensor_core_precision_tuning | 1610 | 13% | 17% | 3% | 1.03 |
| tensor_core_utilization | 1633 | 12% | 12% | 5% | **1.58** |
| texture_memory_usage | 270 | 6% | 11% | 1% | — |
| thread_block_cluster | 380 | 4% | 18% | 10% | — |
| thread_coarsening | 1245 | 6% | 5% | 2% | — |
| tma_async_copy | 591 | 10% | 11% | 11% | — |
| tma_swizzle_bank_conflicts | 1363 | 19% | 13% | 11% | — |
| variable_scoping_optimization | 1261 | 4% | 5% | 1% | — |
| vectorized_memory_access | 968 | 5% | 5% | 2% | — |
| warp_level_synchronization | 672 | 7% | 5% | 2% | — |
| warp_reduction_pattern | 225 | 6% | 7% | 1% | — |
| warp_specialization | 605 | 10% | 9% | 7% | — |
| warp_tiling | 1153 | 9% | 8% | 4% | — |
| wgmma_async | 1291 | 21% | 31% | 7% | — |
| workload_balancing | 265 | 6% | 6% | 3% | — |
| workload_restructuring | 928 | 9% | 8% | 5% | — |

**17 篇无风险画像**：atomic_optimization、branch_reduction_techniques、cluster_geometry_tuning、data_compression、dynamic_parallelism、pipeline_parallelism、predicated_execution、shared_memory_tiling、SIMD_operations、stream_compaction、tcgen05_blackwell、tmem_allocation_tuning、transfer_optimization、unified_memory_optimization、warp_level_primitives、work_distribution_optimization、zero_copy_memory。

> 数据分布特征：adjx ≥1.02 的只有 **tensor_core_utilization(1.58)**、ampere_3xtf32_gemm(1.24)、algorithmic_changes(1.04)、data_layout_transformation(1.02)；绝大多数常规技术的 adjx 落在 0.99–1.01，即**与同位置基线持平，不构成超额收益**。最高失败面（compile+cuda+numerics）集中在 cuda_graphs、api_overhead_stack、wgmma_async、tma_multicast_swizzle、sm90_gemm_mixed_input、compression_techniques、programmatic_dependent_launch。

## 3. 组合风险画像（21 篇有数据）

| 组合 | n | numerics-fail | compile-fail | cuda-error | adjx |
| --------------------------------- | ---- | ------------- | ------------ | ---------- | ---- |
| ampere_3xtf32_gemm | 708 | 29% | 10% | 4% | 1.24 |
| api_overhead_stack | 706 | 10% | 32% | 40% | — |
| async_sync_elimination | 2214 | 7% | 8% | 4% | — |
| cluster_coordination | 1195 | 8% | 13% | 16% | — |
| contiguous_tensor_reduction | 713 | 4% | 8% | 2% | — |
| gemm_softmax_fusion | 429 | 9% | 9% | 4% | — |
| latency_hiding_upgrade_path | 1472 | 6% | 7% | 3% | — |
| memory_compute_overlap_pipeline | 1668 | 8% | 7% | 3% | — |
| setmaxnreg_ws_reallocation | 1388 | 7% | 14% | 4% | — |
| sm80_gemm_cpasync_multistage | 799 | 14% | 9% | 4% | — |
| sm90_gemm_cpasync_warpspecialized | 2139 | 15% | 18% | 5% | 1.01 |
| sm90_gemm_mixed_input | 579 | 18% | 36% | 7% | — |
| sm90_gemm_tma_no_ws | 1931 | 13% | 19% | 8% | 1.01 |
| sm90_gemm_tma_warpspecialized | 2327 | 14% | 20% | 9% | 1.01 |
| sm90_persistent_ws_rasterized | 1005 | 12% | 24% | 10% | — |
| splitk_reduction | 1025 | 5% | 9% | 6% | — |
| streamk_load_balanced | 907 | 7% | 9% | 3% | — |
| tiled_double_buffered_cpasync | 912 | 6% | 6% | 4% | — |
| tma_multicast_swizzle | 1748 | 12% | 30% | 16% | — |
| two_stage_reduction | 460 | 4% | 6% | 1% | — |
| wave_quantization_fix | 1218 | 3% | 5% | 1% | — |

**5 篇无风险画像**：pcie_transfer_pipeline、sm90_gemm_sparse、sm100_gemm_tcgen05_mainline、sm100_gemm_mixed_tma_cpasync、sm100_gemm_blockscaled_fp8。

## 4. (瓶颈 × 技术) 收益表

按 adjx 降序，n ≥ 50 committed。达到统计门槛的共 **39 对**，其余组合样本不足。

| 瓶颈 | 技术 | n | commit% | raw | adjx | log-share | EV |
| --------------------------------- | ----------------------------------- | --- | ------- | ------ | --------------- | --------- | ------ |
| compute_throughput_saturated | tensor_core_utilization | 371 | 39% | 10.59x | 2.079 | 65% | +0.421 |
| compute_throughput_saturated | ampere_3xtf32_gemm | 100 | 58% | 8.50x | 1.674 | 15% | +0.392 |
| compute_throughput_saturated | register_tiling_gemm | 94 | 25% | 1.67x | 1.163 | 7% | +0.041 |
| high_level_inefficiency | algorithmic_changes | 90 | 16% | 1.17x | 1.104 | 56% | +0.017 |
| compute_throughput_saturated | wgmma_async | 61 | 15% | 1.12x | 1.054 | 1% | +0.008 |
| memory_latency_bound | data_layout_transformation | 56 | 20% | 1.12x | 1.050 | 5% | +0.010 |
| compute_throughput_saturated | mma_sync_instructions | 97 | 21% | 1.09x | 1.026 | 1% | +0.006 |
| hybrid_bound | algorithmic_optimization | 60 | 19% | 1.08x | 1.025 | 59% | +0.005 |
| compute_throughput_saturated | tensor_core_precision_tuning | 82 | 15% | 1.09x | 1.023 | 2% | +0.003 |
| shared_memory_bandwidth_saturated | register_tiling_gemm | 132 | 17% | 1.09x | 1.018 | 44% | +0.003 |
| low_occupancy_shared_memory | shared_memory_optimization | 200 | 18% | 1.11x | 1.017 | 73% | +0.003 |
| shared_memory_bandwidth_saturated | data_layout_transformation | 62 | 18% | 1.06x | 1.009 | 9% | +0.002 |
| low_occupancy_register_pressure | algorithmic_register_reduction | 131 | 18% | 1.10x | 1.008 | 39% | +0.001 |
| memory_latency_bound | occupancy_memory_codesign | 98 | 15% | 1.08x | 1.004 | 6% | +0.001 |
| memory_latency_bound | shared_memory_blocking | 75 | 17% | 1.10x | 1.003 | 11% | +0.000 |
| instruction_mix_suboptimal | mathematical_transformation | 157 | 24% | 1.06x | 1.002 | 10% | +0.000 |
| memory_latency_bound | cp_async_pipelining | 96 | 18% | 1.09x | 1.001 | 5% | +0.000 |
| memory_bank_conflicts | memory_layout_permutation | 133 | 20% | 1.06x | 1.000 | 13% | +0.000 |
| instruction_mix_suboptimal | instruction_scheduling_optimization | 248 | 20% | 1.06x | 0.999 | 17% | -0.000 |
| shared_memory_bandwidth_saturated | register_blocking | 95 | 17% | 1.06x | 0.998 | 17% | -0.000 |
| low_occupancy_shared_memory | block_size_adaptation | 57 | 12% | 1.07x | 0.995 | 8% | -0.001 |
| insufficient_parallelism | grid_size_optimization | 103 | 19% | 1.11x | 0.994 | 25% | -0.001 |
| memory_bank_conflicts | bank_conflict_padding | 272 | 24% | 1.12x | 0.994 | 60% | -0.002 |
| high_level_inefficiency | redundant_computation_elimination | 150 | 16% | 1.04x | 0.993 | 14% | -0.001 |
| memory_latency_bound | prefetching_strategies | 151 | 16% | 1.05x | 0.992 | 7% | -0.001 |
| instruction_mix_suboptimal | memory_layout_permutation | 51 | 22% | 1.04x | 0.991 | 2% | -0.002 |
| dependency_latency_bound | instruction_reordering | 99 | 14% | 1.05x | 0.989 | 32% | -0.001 |
| memory_bank_conflicts | access_pattern_swizzling | 150 | 17% | 1.06x | 0.988 | 12% | -0.002 |
| compute_throughput_saturated | instruction_level_parallelism | 57 | 12% | 1.04x | 0.988 | 0% | -0.002 |
| instruction_mix_suboptimal | loop_unrolling | 64 | 17% | 1.06x | 0.988 | 4% | -0.002 |
| memory_latency_bound | cache_access_hints | 54 | 11% | 1.04x | 0.987 | 1% | -0.001 |
| low_occupancy_shared_memory | shared_memory_reuse | 64 | 14% | 1.05x | 0.986 | 10% | -0.002 |
| low_occupancy_register_pressure | register_pressure_reduction | 165 | 16% | 1.05x | 0.986 | 22% | -0.002 |
| synchronization_bound | reduce_synchronization_frequency | 86 | 16% | 1.05x | 0.985 | 32% | -0.002 |
| instruction_mix_suboptimal | integer_arithmetic_optimization | 443 | 27% | 1.07x | 0.985 | 50% | -0.004 |
| dependency_latency_bound | multiple_accumulators | 63 | 12% | 1.04x | 0.985 | 19% | -0.002 |
| low_occupancy_register_pressure | launch_bounds_tuning | 83 | 14% | 1.06x | 0.983 | 12% | -0.002 |
| insufficient_parallelism | splitk_reduction | 77 | 26% | 1.34x | 0.975 | 30% | -0.007 |
| memory_latency_bound | vectorized_memory_access | 121 | 26% | 1.27x | **0.348** | 17% | -0.167 |

判读结论（文档原文）：
- **真杠杆**（adjx ≥ 1.02，位置校正后仍成立）：compute×tensor_core_utilization（类型校正后 1.44，占全部 log 改进的 34%）、compute×ampere_3xtf32_gemm（1.33）、compute×register_tiling_gemm（1.08）、high_level×algorithmic_changes（1.10）、mem_latency×data_layout_transformation（1.05）。
- **位置陷阱**（raw 好看、adjx 低于基线）：mem_latency×vectorized_memory_access（raw 1.27x，adjx 0.35——65% 用在 V1-2 开局，无法匹配结构性重写基线；V5+ 才与基线持平）、insufficient_parallelism×splitk_reduction（同型）、insufficient_parallelism×grid_size_optimization 与 memory_bank_conflicts×bank_conflict_padding（全程平 0.99，**只是常规动作，永远不该是第一步**）。
- **V1 开局**：V1 基线中位数 6.5x（gemm 46x、conv 9x），只有结构性重写（张量核 / 布局变换 / 融合）能匹配；细粒度调优（向量化、整数运算、调度）应留到 V5+，那时基线只有 1.05–1.08x。

## 5. 瓶颈 NCU 中位画像（commit 版本）

校准全部阈值与 `optimization_database.json` 中 `profiler_signals` 文本的基准。格式：中位数 (P25-P75)。

| 瓶颈 | n | SM% | MemSOL% | DRAM% | Occ% | Reg | TC% | L1% | L2% | Sec/req | StMem% | StWait% | StBar% | Dur(ms) |
| --------------------------------- | --- | ------------ | ------------ | ---------------------- | ------------ | -------------- | ---------- | ------------ | ------------ | ----------- | ------------ | ------------ | ---------------------- | --------------- |
| instruction_mix_suboptimal | 843 | 56.1 (48-68) | 56.5 (43-68) | 10.7 (5-22) | 30.6 (25-49) | 80 (63-128) | 2.8 (1-8) | 53.6 (18-75) | 88.4 (74-94) | 5.8 (3-13) | 13.6 (7-23) | 19.0 (15-24) | 5.6 (2-11) | 1.54 (0.5-4.5) |
| compute_throughput_saturated | 841 | 57.1 (39-79) | 57.6 (35-72) | 4.3 (1-18) | 38.5 (24-87) | 64 (32-123) | 0.9 (0-4) | 75.3 (37-90) | 88.5 (73-98) | 4.4 (2-12) | 16.0 (8-28) | 16.7 (11-22) | 1.2 (0-7) | 3.69 (0.7-64.7) |
| memory_latency_bound | 802 | 42.7 (29-54) | 60.4 (45-71) | 20.7 (8-42) | 24.9 (19-48) | 96 (55-128) | 1.6 (1-4) | 40.8 (11-72) | 80.4 (58-91) | 7.1 (3-16) | 35.0 (24-54) | 14.6 (10-19) | 3.5 (0-9) | 1.58 (0.4-4.4) |
| low_occupancy_register_pressure | 567 | 47.6 (35-58) | 57.9 (43-70) | 13.6 (5-26) | 24.8 (19-37) | 124 (64-128) | 3.2 (1-8) | 49.9 (17-74) | 85.3 (70-93) | 7.8 (4-16) | 18.0 (10-34) | 18.8 (13-24) | 6.1 (2-12) | 1.89 (0.6-5.3) |
| high_level_inefficiency | 512 | 51.5 (39-63) | 65.5 (53-78) | 13.8 (6-29) | 30.3 (24-49) | 80 (55-128) | 1.9 (1-5) | 51.1 (8-73) | 84.5 (68-94) | 7.9 (4-16) | 17.4 (10-34) | 16.3 (12-22) | 6.8 (3-13) | 1.08 (0.4-2.6) |
| memory_bank_conflicts | 466 | 47.6 (36-60) | 67.2 (54-79) | 9.1 (3-22) | 25.0 (23-49) | 90 (51-128) | 2.3 (1-7) | 50.1 (17-76) | 88.1 (74-94) | 8.0 (4-16) | 16.4 (8-29) | 17.5 (11-23) | 5.6 (2-10) | 2.46 (0.9-8.3) |
| low_occupancy_shared_memory | 451 | 46.4 (34-57) | 58.9 (47-70) | 14.1 (6-27) | 24.6 (18-31) | 113 (72-128) | 2.3 (1-7) | 42.8 (12-69) | 83.7 (73-93) | 7.8 (3-16) | 19.2 (10-32) | 19.0 (14-25) | 6.2 (2-12) | 1.83 (0.6-4.7) |
| api_overhead_dominant | 407 | 42.4 (14-64) | 52.3 (25-71) | 6.5 (1-21) | 24.9 (12-59) | 64 (32-126) | 0.9 (0-3) | 63.5 (17-87) | 79.0 (59-95) | 6.6 (2-16) | 19.5 (10-40) | 13.8 (7-20) | 3.7 (0-12) | 0.73 (0.2-6.5) |
| shared_memory_bandwidth_saturated | 339 | 52.7 (41-61) | 76.7 (66-86) | 13.0 (7-23) | 26.4 (24-48) | 91 (64-128) | 3.1 (2-8) | 55.2 (17-76) | 86.2 (76-93) | 7.0 (4-15) | 16.1 (10-26) | 15.8 (11-19) | 6.1 (2-11) | 1.29 (0.6-2.9) |
| insufficient_parallelism | 301 | 7.5 (1-26) | 17.6 (7-51) | 0.7 (0-11) | 12.5 (12-31) | 48 (34-96) | 0.1 (0-1) | 52.0 (4-88) | 83.8 (50-97) | 11.7 (3-16) | 41.7 (19-79) | 10.8 (4-19) | 3.2 (0-12) | 0.33 (0.1-7.8) |
| hybrid_bound | 203 | 61.2 (54-69) | 65.2 (58-71) | 16.6 (9-27) | 25.0 (19-42) | 96 (64-149) | 2.4 (2-5) | 41.3 (13-73) | 84.3 (74-94) | 6.8 (1-13) | 13.8 (8-22) | 17.5 (13-22) | 8.0 (3-16) | 0.73 (0.3-2.0) |
| dependency_latency_bound | 181 | 50.9 (41-61) | 56.0 (42-66) | 14.3 (5-24) | 24.6 (14-33) | 126 (80-154) | 4.4 (1-12) | 38.6 (8-62) | 86.6 (72-93) | 6.7 (3-16) | 10.2 (5-17) | 23.8 (19-29) | 5.6 (3-10) | 1.63 (0.5-3.6) |
| synchronization_bound | 163 | 42.7 (30-57) | 52.8 (27-64) | 10.2 (3-24) | 24.9 (19-49) | 90.5 (63-128) | 1.3 (1-3) | 44.6 (13-68) | 87.4 (69-95) | 5.5 (2-14) | 15.2 (8-23) | 14.8 (10-18) | **26.5 (17-40)** | 1.22 (0.4-3.4) |
| cache_inefficient | 107 | 42.7 (25-56) | 67.2 (52-80) | 32.8 (14-53) | 37.1 (24-62) | 64 (34-128) | 1.5 (0-4) | 40.1 (11-71) | 68.8 (47-90) | 10.8 (5-19) | 33.4 (15-58) | 13.7 (6-21) | 6.1 (1-11) | 2.00 (0.5-6.4) |
| memory_bandwidth_saturated | 76 | 34.5 (17-50) | 87.1 (83-90) | **87.0 (82-90)** | 61.7 (36-92) | 32.5 (28-64) | 0.0 (0-2) | 8.6 (0-50) | 35.2 (6-51) | 12.6 (2-16) | 67.9 (26-86) | 6.3 (3-11) | 1.4 (0-17) | 1.36 (0.7-3.3) |
| l2_bandwidth_saturated | 30 | 47.7 (32-61) | 74.6 (66-82) | 16.8 (10-33) | 24.9 (19-49) | 109.5 (62-128) | 2.7 (1-6) | 40.7 (2-62) | 86.7 (80-97) | 9.9 (3-17) | 17.3 (12-35) | 16.5 (11-21) | 7.9 (1-14) | 0.65 (0.4-1.8) |
| wave_quantization | 15 | 37.1 (33-51) | 68.4 (56-86) | 45.1 (24-86) | 52.1 (23-79) | 48 (32-91) | 1.2 (0-3) | 48.7 (0-75) | 51.5 (3-69) | 4.9 (3-16) | 38.4 (13-74) | 10.6 (5-15) | 3.3 (0-10) | 0.19 (0.1-1.5) |
| transfer_bandwidth_limited | 9 | 59.9 (33-82) | 59.9 (19-70) | 3.7 (1-22) | 70.6 (16-94) | 40 (32-169) | 1.0 (0-2) | 73.0 (41-87) | 83.6 (75-99) | 1.5 (0-9) | 11.3 (9-21) | 11.7 (9-21) | 0.0 (0-15) | 1.16 (0.4-56.0) |
| thread_divergence_high | 5 | 59.4 (44-83) | 81.0 (64-89) | 31.0 (6-82) | 60.2 (23-84) | 48 (31-159) | 0.6 (0-3) | 83.5 (20-89) | 59.8 (49-99) | 5.8 (5-8) | 21.0 (7-35) | 17.0 (13-23) | 0.0 (0-8) | 0.96 (0.4-5.6) |

### 5.1 强特征规则（BIND）

在验证过的区间内，运行时规则可**直接绑定** LLM 的瓶颈选择（`classify` → `strong`）；区间外只给排序候选。

| 规则 | 阈值 | 判定 | validated recall | 回测证据 |
| --------- | ------------------------------------------------ | -------------------------- | ---------------- | ------------------------------------- |
| DRAM 饱和 | DRAM ≥ 82%（reduction/scan 用 85） | memory_bandwidth_saturated | **99%** | 正例 DRAM 中位 87；其余类 P75 < 53 |
| 四低特征 | SM < 26 且 MemSOL < 51 且 DRAM < 11 且 Occ ≤ 31 | insufficient_parallelism | 52% | 典型修复族为 grid/block 重构 |
| 屏障停顿 | #1 stall，≥17%，且 ≥1.3× 次席 | synchronization_bound | ~46% | 正例 StBar 中位 26.5；其余类 P75 ≤ 13 |

## 6. 算子类型诊断分布（145k 带标签诊断样本，`_TYPE_PRIORS` 来源）

| 算子类型 | 诊断分布 |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| convolution | instruction_mix_suboptimal 18%、compute_throughput_saturated 14%、memory_latency_bound 11%、low_occupancy_register_pressure 10%、high_level_inefficiency 9%、memory_bank_conflicts 9% |
| elementwise | memory_latency_bound 67%、instruction_mix_suboptimal 33% |
| gemm | compute_throughput_saturated 14%、memory_latency_bound 12%、api_overhead_dominant 12%、low_occupancy_register_pressure 10%、instruction_mix_suboptimal 9%、low_occupancy_shared_memory 7% |
| reduction | memory_latency_bound 16%、insufficient_parallelism 13%、high_level_inefficiency 12%、low_occupancy_register_pressure 8%、instruction_mix_suboptimal 8%、memory_bandwidth_saturated 8% |
| scan | insufficient_parallelism 24%、memory_latency_bound 17%、memory_bank_conflicts 10%、high_level_inefficiency 9%、low_occupancy_shared_memory 7%、dependency_latency_bound 7% |
| transpose | memory_latency_bound 26%、low_occupancy_register_pressure 18%、compute_throughput_saturated 18%、high_level_inefficiency 9%、low_occupancy_shared_memory 6%、instruction_mix_suboptimal 6% |

## 7. 特征缓解 × 加速比四象限

`fixed` = 该瓶颈核心指标 base→new 朝预期方向变化 >5%；`up` = e2e speedup >1.02x。**特征缓解本身在约一半的尝试里并不带来提速**——这是验证门（"主导 kernel Duration < 0.95x 才算数"；memory_bandwidth_saturated 例外：该类获胜靠缩减数据量，DRAM% 并不下降）的依据。

| 瓶颈 | 特征指标 | 消除&升 | 消除&降 | 未消&升 | 未消&降 | 判对率 |
| --------------------------------- | ------------- | ------- | ------- | ------- | ------- | ------ |
| memory_latency_bound | stall_mem | 0 | 3649 | 0 | 5171 | 59% |
| low_occupancy_register_pressure | occ | 0 | 2085 | 0 | 4980 | 70% |
| instruction_mix_suboptimal | sm | 0 | 618 | 0 | 5686 | 90% |
| compute_throughput_saturated | sm | 0 | 652 | 0 | 5565 | 90% |
| low_occupancy_shared_memory | occ | 0 | 1565 | 0 | 4001 | 72% |
| high_level_inefficiency | dur_ns | 0 | 1166 | 0 | 3842 | 77% |
| shared_memory_bandwidth_saturated | stall_smem | 0 | 2305 | 0 | 2466 | 52% |
| memory_bank_conflicts | bank_conf | 0 | 2401 | 0 | 2114 | 47% |
| hybrid_bound | dur_ns | 0 | 833 | 0 | 3053 | 79% |
| dependency_latency_bound | stall_wait | 0 | 1218 | 0 | 1892 | 61% |
| synchronization_bound | stall_barrier | 0 | 1610 | 0 | 1052 | 40% |
| memory_bandwidth_saturated | dram | 0 | 640 | 0 | 1690 | 73% |
| api_overhead_dominant | dur_ns | 0 | 683 | 0 | 1327 | 66% |
| cache_inefficient | l1_hit | 0 | 441 | 0 | 1485 | 77% |
| insufficient_parallelism | grid | 0 | 358 | 0 | 1131 | 76% |
| wave_quantization | waves | 0 | 94 | 0 | 422 | 82% |
| l2_bandwidth_saturated | l2_hit | 0 | 23 | 0 | 37 | 62% |

**信息天花板**：决策树 CV 回测下，仅凭 NCU 指标做 19 类映射的 top-1 上限约 **28%**——这是规则只"建议"候选而不"决定"的原因，也是瓶颈⇒特征的反向推断对 75–80% 样本不成立的原因。加入 op_type 作为特征不改变上限（27.9% → 27.9%），按类型分别建树反而更低（加权 26.0%）；仅 elementwise（42%，n=114）和 transpose（46%，n=455）优于全局树，占比不足 1%。因此类型只以 3 个阈值分桶（reduction/scan 的 DRAM 85、reduction 的 StMem 34、gemm/conv 低占用降级）和 `_TYPE_PRIORS` 参考文本形式进入系统。

## 8. Launcher 路径统计（非 kernel 路线，Stage 0.5）

非 kernel 占比 ≥ 40% 时走该路线，不见 NCU，信号就是实测拆分。4,166 launcher rounds。

| 非 kernel 占比 | 技术 | n | commit% | 中位加速 |
| ---------------------- | ----------------------------- | ---- | --------------- | -------- |
| 40-60% | kernel_fusion | 218 | 50% | 1.33x |
| 40-60% | asynchronous_execution | 155 | 43% | 1.16x |
| 40-60% | stream_ordered_allocation | 63 | 43% | 1.61x |
| 40-60% | cuda_graphs | 279 | 24% | 1.30x |
| 40-60% | programmatic_dependent_launch | 130 | 22% | 1.18x |
| 40-60% | persistent_kernels | 216 | 21% | 1.22x |
| 40-60% | api_overhead_stack | 319 | 14% | 1.08x |
| 40-60% | async_sync_elimination | 799 | 12% | 1.06x |
| 60-80% | kernel_fusion | 62 | 71% | 1.81x |
| 60-80% | stream_ordered_allocation | 27 | 70% | 2.29x |
| 60-80% | asynchronous_execution | 51 | 39% | 1.22x |
| 60-80% | programmatic_dependent_launch | 48 | 25% | 1.13x |
| 60-80% | persistent_kernels | 65 | 22% | 1.57x |
| 60-80% | cuda_graphs | 89 | 20% | 1.56x |
| 60-80% | api_overhead_stack | 113 | 12% | 1.09x |
| 60-80% | async_sync_elimination | 364 | 9% | 1.05x |
| 80-100% | stream_ordered_allocation | 45 | 24% | 1.31x |
| 80-100% | kernel_fusion | 162 | 20% | 1.32x |
| 80-100% | api_overhead_stack | 145 | 14% | 1.06x |
| 80-100% | programmatic_dependent_launch | 88 | 12% | 1.10x |
| 80-100% | cuda_graphs | 174 | 11% | 1.11x |
| 80-100% | asynchronous_execution | 222 | 11% | 1.09x |
| 80-100% | async_sync_elimination | 367 | 8% | 1.04x |
| 80-100% | persistent_kernels | 226 | 8% | 1.06x |
| **40-60% 合计** | — | 2179 | **22.2%** | 1.14x |
| **60-80% 合计** | — | 819 | **21.1%** | 1.38x |
| **80-100% 合计** | — | 1429 | **11.8%** | 1.10x |

- 诊断分布跨档位无差异（api_overhead_dominant 97–98% vs transfer_bandwidth_limited 2–3%，n=4,166）：A/B 分类不带占比档位信号，信号只在技术侧。
- **提交后占比下降的样本（n=420）中位数 = 0 个百分点**，所有 launcher 技术皆然——加速并非来自降低非 kernel 占比本身，不能把"降占比"当作机制去承诺。
- 失败模式（n=3926）：compile_fail 42%、cuda_runtime_error 28%、numerics_fail 25%。调用结构重写对编译/运行都脆；async_sync_elimination 额外带 39% numerics-fail 和 12% timeout-hang（它改语义，不只是结构）。

## 9. 早停统计（充分性判定）

47,849 次判定时刻。drought = 上次提交以来**通过验证**的未提交尝试数（失败不计）；DRAM% 取主导 kernel。下表是"该格内否决之后仍再次提交"的比例（即 prompt 中 drought×DRAM 先验的校准数据）：

| drought \ DRAM | <70 | 70-82 | 82-90 | 90+ |
| -------------- | ------------- | ------------ | ------------ | ----------- |
| 11-20 | 72% (n=812) | 64% (n=53) | 49% (n=131) | 25% (n=59) |
| 21-60 | 64% (n=17001) | 56% (n=1329) | 42% (n=2615) | 32% (n=740) |
| 61-100 | 52% (n=6107) | 45% (n=714) | 31% (n=1274) | 22% (n=341) |
| 100+ | 35% (n=4900) | 27% (n=551) | 24% (n=1204) | 17% (n=227) |

- **MUST-CONTINUE**：DRAM < 70 且 drought < 60 → 仍有 64% 再次提交（中位增益 1.2x）。不受单 kernel 口径污染（主导 kernel 未饱和 ⇒ 算子未饱和）。
- **SAFE-YES**：DRAM ≥ 90 且 drought ≥ 60 → 68% 再未提交；但**必须**按 per-kernel 拆分条件化（DRAM 只覆盖主导 kernel）。
- launcher 占比与已达总加速比对后续提交**无区分力**（48–58%、28–57% 非单调），故不写入 prompt。
- 判定质量：47.8k 次检查中只有 248 次 YES（0.5%），其中 6.9% 之后仍有提交（中位 1.028x）——停止侧本就保守，先验是锐化两端而非改变平衡。

## 10. 单文档级实测故障证据

### 10.1 策略文档内的实测段落

`Runtime Pitfalls` / `Measured Failure Modes` 里的计数来自具体 run log；分母是"首次尝试"，与 §2 风险画像（全部 selections）分母不同，**不可相加**。

| 技术 | 实测失败率 | 记录数 | 主要签名（计数） |
| -------------------------------- | ---------- | -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| compression_techniques | ~55% | 189 | near-miss numerics ≥90% 匹配 60 > 全错 44 > 编译 25 > 大张量 OOM 25 |
| l2_cache_persistence | ~35% | — | misaligned address + invalid argument（多来自 L2 setup 调用本身） |
| wgmma_async | ~24% | 268 | near-miss ≥90% 65 > illegal access 21 > 全错 19；另 140 条无细节（async trap 类） |
| bank_conflict_padding | ~21% | — | misaligned address 为主，其次 illegal access |
| cp_async_pipelining | ~18% | — | misaligned address + illegal access |
| memory_compute_overlap | ~16.1% | 108 faults | launch failure、invalid argument，外加缺同步导致的静默错数 |
| access_pattern_swizzling | ~13.9% | 356 | misaligned 33 > invalid argument 6（共享内存类技术里最高） |
| SIMD_operations | ~12.6% | 122 | misaligned 22 |
| tma_swizzle_bank_conflicts | ~12.4% | 295 | misaligned address、invalid argument |
| vectorized_memory_access | ~8.8% | 481 / 5,462 attempts | misaligned 49（直接归因）+ 大量被截断的报告 |
| memory_layout_permutation | ~7.6% | 125 | misaligned 18 > illegal access |
| shared_memory_tiling | ~6.8% | 103 | illegal access 7 > invalid argument 4 |
| tensor_core_utilization | ~4.8% | 152 faults | illegal access、invalid argument；另有 `cvt` 编译家族 |
| tma_async_copy | — | ~180 / ~110 / ~30 | `CUtensorMapInterleave_enum` 参数错位（~170 属本技术）；`__grid_constant__` 注解误用（~110）；asm 64 位操作数挂 `"r"`（~30 本技术，全 TMA/mbarrier 约 1,200） |
| mma_sync_instructions | — | — | asm 操作数 size(8) 与 `"r"` 约束不匹配，run log 反复出现 |
| setmaxnreg_register_reallocation | — | — | 全 run 历史**唯一**提交的 setmaxnreg kernel：12.21x，001_Square_matrix_multiplication fp32 V6，必须 `__launch_bounds__(256,1)` 才拿到 255 寄存器预算 |

### 10.2 组合文档内的实测段落（含已提交 kernel 的真实加速比）

| 组合 | 实测失败率 | 记录数 | 主要签名 / 已提交产物 |
| --------------------------------- | ---------------------------------- | --------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| latency_hiding_upgrade_path | ~61%（绝对数最大，2100+） | 2100+ | 两族并存：软件双缓冲 + cp.async 多级 |
| tiled_double_buffered_cpasync | ~37%（全技术最高失败率） | — | unspecified launch failure > misaligned > illegal access |
| memory_compute_overlap_pipeline | ~34% | — | unspecified launch failure > misaligned address |
| setmaxnreg_ws_reallocation | ~26% | 122 | hang/超时 32 > near-miss numerics 22 > 编译 13；唯一提交 12.21x（001 fp32） |
| tma_multicast_swizzle | ~22% | 483 | illegal instruction 101 > near-miss ≥90% 74 > 编译 54 > hang 45；已提交 **1.17x**（074_conv_transposed_1D_dilated） |
| sm90_gemm_cpasync_warpspecialized | ~8.8%（三个 sm_90a GEMM 变体里最高） | 187 | misaligned 14 = launch failure 14 > illegal access 7；已提交 **87.61x**（006_Matmul_with_large_K_dimension fp32） |
| sm90_gemm_tma_warpspecialized | ~6.9% | **1,287**（文档称全数据集最大计数） | misaligned 58 > launch 49 > illegal 37 > invalid argument 34，集中在 CUtensorMap 编码与传递；另外 asm `"r"` 约 720 次编译失败（全量约 1,200）；已提交 **12.21x**（001 fp32） |
| contiguous_tensor_reduction | ~6.0% | 400 / 6,675 attempts | misaligned 48 > illegal access 6，另有大量边界 bug 造成的静默错数 |
| sm90_gemm_tma_no_ws | ~5.8% | 193 | misaligned 12 > illegal 9 > launch 5；本组合专属：asm `"r"` 约 200 次、48 KB 静态 smem 上限约 160 次、mbarrier/TMA launch 故障约 200 次 |
| ampere_3xtf32_gemm | 76%（~1,500 次真实尝试） | ~1,500 | 通过仅 24%，且通过者中位 **0.80x**；≥1.5x 仅占约 350 次通过的 ~1%；WMMA TF32 只有 m16n16k8 一种 shape，错用造成约 280 次编译失败 |
| cluster_coordination | — | — | 已提交 **3.77x**（035_GroupNorm fp16，4-block cluster + DSM，numerics 已验证） |

## 11. 口径与冲突说明

1. **分母不同**：§2/§3 的 fail% 是"该技术全部 selections"的比例；§10 的"~N% 首次尝试失败"是首次尝试口径。两者不可相加，也不可互相校验——例如 compression_techniques 风险画像写 compile 34%，而其 Runtime Pitfalls 里 189 条记录中编译只占 25 条。以各自用途为准（前者做选型先验，后者做排错顺序）。
2. **adjx 覆盖面**：102 篇策略里只有 24 篇、26 篇组合里只有 4 篇带有位置校正增益；其余 `—` 表示文档未生成该值，不代表增益为 0。
3. **样本量下限**：`technique_synergy.md` 只收录 n ≥ 50 committed 的对，共 39 对；19 个瓶颈 × 102 技术的绝大部分组合没有统计，不要外推。
4. **"最大计数"两处冲突**：`sm90_gemm_tma_warpspecialized` 称其 1,287 条为全数据集最大错误计数，`latency_hiding_upgrade_path` 称其 2,100+ 为绝对数最大。两者人口口径不同，本文按原文档各自表述保留。
5. **无数据 ≠ 无风险**：17 篇策略 + 5 篇组合没有风险画像行，其中 shared_memory_tiling、SIMD_operations 实际在正文里有实测故障段（见 §10.1），只是未生成汇总行。
