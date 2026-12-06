# Optimization Strategy Documents

Each file corresponds to one optimization technique in `optimization_database.json`.
The filename MUST match the technique name exactly (`<technique>.md`).

The strategy selection menu uses each document's Overview and Applicable
Scenarios. When a strategy is picked, generation receives Principle,
Implementation Notes, Code Example, Caveats, and Runtime Pitfalls. The
`## References` section is kept for human provenance and is NOT injected into
the prompt. `## Code Example` is injected only for low-level APIs the model is
likely to hallucinate (sm_90+ techniques, or code using cp.async / mbarrier /
wgmma / tcgen05 / TMA / cluster / TF32 / inline PTX); common patterns
(vectorization, tiling, unrolling, occupancy) omit it. If the file is missing,
the short description from the knowledge base is used as fallback.

Total: 102 strategy documents, matching the 102 techniques
in the company 19-bottleneck set. A technique shared by several bottlenecks appears
under each of them in the index.

## Document Template

```markdown
# <technique>

## Overview
- Target architecture: <arch or "all">
- Bottleneck type: <memory bandwidth / latency / occupancy / ...>

## Principle
## Applicable Scenarios
## Implementation Notes
## Code Example
## Caveats
## Runtime Pitfalls
## References
```

## Document Index by Bottleneck Category

### high_level_inefficiency (6)
- algorithmic_changes.md
- redundant_computation_elimination.md
- data_structure_optimizations.md
- stream_compaction.md
- redundant_access_elimination.md
- tensor_core_precision_tuning.md

### memory_bandwidth_saturated (17)
- vectorized_memory_access.md
- memory_coalescing_optimization.md
- shared_memory_tiling.md
- data_layout_transformation.md
- compression_techniques.md
- tma_async_copy.md
- redundant_access_elimination.md
- bank_conflict_padding.md
- cache_access_hints.md
- fast_math_optimization.md
- grid_size_optimization.md
- mathematical_transformation.md
- occupancy_memory_codesign.md
- prefetching_strategies.md
- resource_balanced_design.md
- shared_memory_optimization.md
- tma_swizzle_bank_conflicts.md

### memory_latency_bound (18)
- shared_memory_blocking.md
- register_blocking.md
- prefetching_strategies.md
- cache_aware_algorithms.md
- texture_memory_usage.md
- cp_async_pipelining.md
- double_buffering.md
- constant_memory_usage.md
- mbarrier_pipeline_synchronization.md
- occupancy_memory_codesign.md
- hierarchical_tiling.md
- resource_balanced_design.md
- workload_restructuring.md
- algorithmic_changes.md
- cache_access_hints.md
- data_layout_transformation.md
- memory_layout_permutation.md
- vectorized_memory_access.md

### memory_bank_conflicts (5)
- bank_conflict_padding.md
- access_pattern_swizzling.md
- broadcast_optimization.md
- memory_layout_permutation.md
- tma_swizzle_bank_conflicts.md

### cache_inefficient (5)
- cache_blocking_algorithms.md
- temporal_locality_optimization.md
- l2_cache_persistence.md
- read_only_cache_optimization.md
- cache_access_hints.md

### compute_throughput_saturated (15)
- tensor_core_utilization.md
- instruction_level_parallelism.md
- fast_math_optimization.md
- specialized_instruction_usage.md
- SIMD_operations.md
- register_tiling_gemm.md
- warp_tiling.md
- mma_sync_instructions.md
- multi_stage_software_pipeline.md
- warp_specialization.md
- wgmma_async.md
- tensor_core_precision_tuning.md
- tcgen05_blackwell.md
- tmem_allocation_tuning.md
- tma_swizzle_bank_conflicts.md

### instruction_mix_suboptimal (7)
- instruction_scheduling_optimization.md
- loop_fusion_optimization.md
- mathematical_transformation.md
- loop_unrolling.md
- integer_arithmetic_optimization.md
- bank_conflict_padding.md
- memory_layout_permutation.md

### thread_divergence_high (4)
- predicated_execution.md
- branch_reduction_techniques.md
- warp_level_primitives.md
- work_distribution_optimization.md

### low_occupancy_register_pressure (7)
- register_pressure_reduction.md
- variable_scoping_optimization.md
- spill_elimination.md
- launch_bounds_tuning.md
- algorithmic_register_reduction.md
- occupancy_api_tuning.md
- setmaxnreg_register_reallocation.md

### low_occupancy_shared_memory (6)
- shared_memory_optimization.md
- dynamic_shared_memory.md
- shared_memory_reuse.md
- block_size_adaptation.md
- occupancy_api_tuning.md
- dynamic_smem_opt_in.md

### insufficient_parallelism (9)
- thread_coarsening.md
- persistent_kernels.md
- grid_size_optimization.md
- cooperative_groups.md
- warp_reduction_pattern.md
- block_reduction_pattern.md
- atomic_optimization.md
- thread_block_cluster.md
- workload_balancing.md

### hybrid_bound (6)
- memory_compute_overlap.md
- adaptive_block_sizing.md
- algorithmic_optimization.md
- fused_operations.md
- SIMD_operations.md
- bank_conflict_padding.md

### api_overhead_dominant (7)
- kernel_fusion.md
- cuda_graphs.md
- persistent_kernels.md
- asynchronous_execution.md
- dynamic_parallelism.md
- programmatic_dependent_launch.md
- stream_ordered_allocation.md

### transfer_bandwidth_limited (5)
- transfer_optimization.md
- data_compression.md
- zero_copy_memory.md
- unified_memory_optimization.md
- pipeline_parallelism.md

### wave_quantization (3)
- grid_wave_alignment.md
- tail_effect_mitigation.md
- cluster_geometry_tuning.md

### synchronization_bound (3)
- reduce_synchronization_frequency.md
- warp_level_synchronization.md
- async_pipeline_sync_reduction.md

### dependency_latency_bound (5)
- multiple_accumulators.md
- instruction_reordering.md
- fma_conversion.md
- bank_conflict_padding.md
- memory_layout_permutation.md

### shared_memory_bandwidth_saturated (8)
- data_layout_transformation.md
- register_tiling_gemm.md
- thread_coarsening.md
- double_buffering.md
- cp_async_pipelining.md
- tma_swizzle_bank_conflicts.md
- register_blocking.md
- bank_conflict_padding.md

### l2_bandwidth_saturated (11)
- register_tiling_gemm.md
- register_blocking.md
- shared_memory_reuse.md
- cache_blocking_algorithms.md
- memory_layout_permutation.md
- access_pattern_swizzling.md
- bank_conflict_padding.md
- data_layout_transformation.md
- spill_elimination.md
- integer_arithmetic_optimization.md
- tma_async_copy.md
