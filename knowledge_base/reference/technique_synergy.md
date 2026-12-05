# Technique synergy: (bottleneck x technique) outcome statistics

Script-managed: regenerated wholesale by scripts/kb_synergy.py from
run history; manual edits are overwritten. Do not edit.

Source: 12,417 version-chain increments / 7,227 committed (technique-
labelled) selections across 1,000 operator tasks (glm-5.3 +
deepseek-v41-flash, level1-3 fp16/fp32 max campaigns, H800).
Generated: 2026-10-25

Metric definitions:
- commits / selections: share of attempts under this (bottleneck,
  technique) pair that produced a committed, faster version.
- adjx: POSITION-ADJUSTED gain - the median increment ratio divided
  by the same-position baseline (V1 median 6.5x, V13+ 1.04x ...).
  > 1.00 means the pair beat what a typical technique achieved at the
  same chain position. Raw increment ratios are position-biased and
  are NOT comparable across pairs; use adjx.
- log-share: the pair's share of the bottleneck's total log-space
  improvement (contributions are additive in log space).
- EV: expected excess gain per selection = commit% x (adjx - 1).

## Pairs ranked by adjx (n >= 50 committed)

| bottleneck | technique | n | commit% | raw | adjx | log-share | EV |
| --------------------------------- | ----------------------------------- | --- | ------- | ------ | ----- | --------- | ------ |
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
| memory_latency_bound | vectorized_memory_access | 121 | 26% | 1.27x | 0.348 | 17% | -0.167 |

## Reading guide

- TRUE levers (adjx >= 1.02, survive position correction):
  compute x tensor_core_utilization (adjx 1.44 type-corrected, 34% of
  ALL log-improvement), compute x ampere_3xtf32_gemm (1.33), compute x
  register_tiling_gemm (1.08), high_level x algorithmic_changes (1.10),
  mem_latency x data_layout_transformation (1.05).

- POSITION-TRAP pairs (look good raw, below baseline adjusted):
  mem_latency x vectorized_memory_access (raw 1.27x, adjx 0.35 - 65% of
  its uses were V1-2 openings where it cannot match the structural-
  rewrite baseline; at V5+ it meets baseline, so gate it to LATE chain
  positions), insufficient_parallelism x splitk_reduction (same shape),
  insufficient_parallelism x grid_size_optimization and
  memory_bank_conflicts x bank_conflict_padding (flat 0.99 everywhere -
  routine actions, never a first move).

- V1 OPENING guidance: V1 median baseline is 6.5x (gemm 46x, conv 9x) -
  only structural rewrites (tensor cores, layout transformation, fusion)
  can match it. Fine-grained tuning (vectorization, integer arithmetic,
  scheduling) belongs at V5+ where the baseline is 1.05-1.08x.
