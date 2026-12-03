# Optimization Strategy Documents

Each file corresponds to one optimization technique in `optimization_database.json`.
The filename MUST match the technique name exactly (`<technique>.md`).

When `select_optimization` picks a strategy, the full markdown content of this
directory is injected into the code-generation prompt; if the file is missing,
the short description from the knowledge base is used as fallback.

Total: 104 strategy documents (106 entries in the JSON; `occupancy_api_tuning`
and `SIMD_operations` are shared across two categories).

## Document Template

```markdown
# <technique>

## Overview
- Target architecture: sm_XX+ (or "all")
- Bottleneck type: memory bandwidth / latency / occupancy / parallelism / algorithm
- Expected gain: high / medium / low

## Principle
(The hardware mechanism and why it works, 3-8 sentences)

## Applicable Scenarios
(What kernel characteristics make this strategy suitable)

## Implementation Notes
(Concrete steps)

## Code Example
(CUDA code snippet)

## Caveats
(Side effects, limitations, common pitfalls)

## References
- CUDA C++ Programming Guide §X
- PTX ISA §Y
- Other sources
```

All documents are written in English. API names, instruction names, metric
names, and architecture annotations are verified against the CUDA C++
Programming Guide, PTX ISA, and Nsight Compute guides.

## Document Index by Bottleneck Category

### high_level_inefficiency (3)
- algorithmic_changes.md
- redundant_computation_elimination.md
- data_structure_optimizations.md

### memory_bandwidth_saturated (7)
- vectorized_memory_access.md
- memory_coalescing_optimization.md
- shared_memory_tiling.md
- data_layout_transformation.md
- compression_techniques.md
- tma_async_copy.md
- redundant_access_elimination.md

### memory_latency_bound (9)
- shared_memory_latency_blocking.md
- register_blocking.md
- prefetching_strategies.md
- cache_aware_algorithms.md
- texture_memory_usage.md
- cp_async_pipelining.md
- double_buffering.md
- constant_memory_usage.md
- mbarrier_pipeline_synchronization.md

### memory_bank_conflicts (5)
- bank_conflict_padding.md
- access_pattern_swizzling.md
- broadcast_optimization.md
- shared_memory_layout_permutation.md
- tma_swizzle_bank_conflicts.md

### cache_inefficient (5)
- cache_blocking_algorithms.md
- temporal_locality_optimization.md
- l2_cache_persistence.md
- read_only_cache_optimization.md
- cache_access_hints.md

### compute_throughput_saturated (14)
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

### instruction_mix_suboptimal (5)
- instruction_scheduling_optimization.md
- loop_fusion_optimization.md
- mathematical_transformation.md
- loop_unrolling.md
- integer_arithmetic_optimization.md

### thread_divergence_high (5)
- predicated_execution.md
- branch_reduction_techniques.md
- warp_level_primitives.md
- stream_compaction.md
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

### insufficient_parallelism (11)
- work_per_thread_increase.md
- thread_coarsening.md
- persistent_kernels.md
- grid_size_optimization.md
- cooperative_groups.md
- warp_reduction_pattern.md
- block_reduction_pattern.md
- atomic_optimization.md
- thread_block_cluster.md
- workload_balancing.md
- cluster_geometry_tuning.md

### hybrid_bound (5)
- memory_compute_overlap.md
- input_adaptive_block_sizing.md
- arithmetic_intensity_rebalancing.md
- fused_operations.md
- SIMD_operations.md

### compound_occupancy_memory_bound (4)
- occupancy_memory_codesign.md
- hierarchical_tiling.md
- resource_balanced_design.md
- workload_restructuring.md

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

### wave_quantization (2)
- grid_wave_alignment.md
- tail_effect_mitigation.md

### synchronization_bound (3)
- reduce_synchronization_frequency.md
- warp_level_synchronization.md
- async_pipeline_sync_reduction.md

### dependency_latency_bound (3)
- multiple_accumulators.md
- dependency_chain_reordering.md
- fma_conversion.md
