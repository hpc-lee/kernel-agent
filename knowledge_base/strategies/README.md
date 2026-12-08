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

Total: 99 strategy documents, matching the 99 techniques in the 24-bottleneck set (22 kernel + 2 launcher). A technique shared by several bottlenecks appears under each of them in the index.

## Document Template

```markdown
# <technique>

## Overview
- Target architecture: all
  <!-- or an explicit SM whitelist, e.g. "sm_90a" or "sm_100a, sm_103a, sm_110a";
       allowed values: all | sm_80, sm_86, sm_89, sm_90a, sm_100a, sm_103a, sm_110a, sm_120a, sm_121a.
       No "+" floors, no parentheses, no prose: the line is both the documentation and the filter. -->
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

### high_level_inefficiency (7)
- algorithmic_changes.md
- redundant_computation_elimination.md
- data_structure_optimizations.md
- stream_compaction.md
- redundant_access_elimination.md
- tensor_core_precision_tuning.md
- fused_operations.md

### memory_bandwidth_saturated (14)
- vectorized_memory_access.md
- memory_coalescing_optimization.md
- shared_memory_tiling.md
- data_layout_transformation.md
- compression_techniques.md
- tma_async_copy.md
- redundant_access_elimination.md
- cache_access_hints.md
- grid_size_optimization.md
- mathematical_transformation.md
- occupancy_memory_codesign.md
- prefetching_strategies.md
- resource_balanced_design.md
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
- async_pipeline_sync_reduction.md
- occupancy_memory_codesign.md
- hierarchical_tiling.md
- resource_balanced_design.md
- workload_restructuring.md
- algorithmic_changes.md
- cache_access_hints.md
- data_layout_transformation.md
- memory_layout_permutation.md
- vectorized_memory_access.md

### lsu_wavefront_bound (4)
- vectorized_memory_access.md
- memory_coalescing_optimization.md
- data_layout_transformation.md
- memory_layout_permutation.md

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
- register_blocking.md
- warp_tiling.md
- mma_sync_instructions.md
- multi_stage_software_pipeline.md
- warp_specialization.md
- wgmma_async.md
- tensor_core_precision_tuning.md
- tcgen05_blackwell.md
- tmem_allocation_tuning.md
- tma_swizzle_bank_conflicts.md

### instruction_mix_suboptimal (5)
- instruction_scheduling_optimization.md
- loop_fusion_optimization.md
- mathematical_transformation.md
- loop_unrolling.md
- integer_arithmetic_optimization.md

### instruction_cache_bound (4)
- loop_fusion_optimization.md
- loop_unrolling.md
- constant_memory_usage.md
- read_only_cache_optimization.md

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

### local_memory_spill (4)
- spill_elimination.md
- register_pressure_reduction.md
- launch_bounds_tuning.md
- algorithmic_register_reduction.md

### low_occupancy_shared_memory (6)
- shared_memory_optimization.md
- dynamic_shared_memory.md
- shared_memory_reuse.md
- block_size_adaptation.md
- occupancy_api_tuning.md
- dynamic_smem_opt_in.md

### insufficient_parallelism (10)
- thread_coarsening.md
- persistent_kernels.md
- grid_size_optimization.md
- cooperative_groups.md
- warp_reduction_pattern.md
- block_reduction_pattern.md
- atomic_optimization.md
- thread_block_cluster.md
- workload_balancing.md
- algorithmic_changes.md

### hybrid_bound (5)
- memory_compute_overlap.md
- adaptive_block_sizing.md
- algorithmic_optimization.md
- fused_operations.md
- SIMD_operations.md

### api_overhead_dominant (6)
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

### memory_fence_bound (3)
- reduce_synchronization_frequency.md
- warp_level_synchronization.md
- cooperative_groups.md

### dependency_latency_bound (3)
- multiple_accumulators.md
- instruction_reordering.md
- fma_conversion.md

### shared_memory_bandwidth_saturated (7)
- data_layout_transformation.md
- thread_coarsening.md
- double_buffering.md
- cp_async_pipelining.md
- tma_swizzle_bank_conflicts.md
- register_blocking.md
- bank_conflict_padding.md

### l2_bandwidth_saturated (8)
- register_blocking.md
- shared_memory_reuse.md
- cache_blocking_algorithms.md
- memory_layout_permutation.md
- access_pattern_swizzling.md
- data_layout_transformation.md
- spill_elimination.md
- tma_async_copy.md

### atomic_contention (4)
- atomic_optimization.md
- warp_reduction_pattern.md
- block_reduction_pattern.md
- multiple_accumulators.md
