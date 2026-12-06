# Code Example runtime verification

GPU: NVIDIA A40, compute capability 8.6 (sm_86), shared GPU service.
Each runnable example is compiled as a CUDA translation unit with a
per-document driver, submitted through the shared GPU queue, and
compared against a CPU reference on the GPU.

## Counts

| status | count |
| --- | ---: |
| arch_skipped | 24 |
| fragment | 30 |
| pass | 75 |
| resource_skipped | 1 |
| snippet | 4 |
| **total** | **134** |

## Not executed

- `combination/ampere_3xtf32_gemm` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `combination/async_sync_elimination` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `combination/cluster_coordination` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `combination/dead_work_elimination` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `combination/gemm_softmax_fusion` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `combination/latency_hiding_upgrade_path` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `combination/memory_compute_overlap_pipeline` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `combination/pcie_transfer_pipeline` — **snippet**: the Code Example only shows driver-side calls; the kernels and launch context it references are not defined
- `combination/setmaxnreg_ws_reallocation` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `combination/shared_memory_tiled_swizzle` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `combination/sm100_gemm_blockscaled_fp8` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `combination/sm100_gemm_mixed_tma_cpasync` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `combination/sm100_gemm_tcgen05_mainline` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `combination/sm80_gemm_cpasync_multistage` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `combination/sm90_gemm_cpasync_warpspecialized` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `combination/sm90_gemm_mixed_input` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `combination/sm90_gemm_sparse` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `combination/sm90_gemm_tma_no_ws` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `combination/sm90_gemm_tma_warpspecialized` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `combination/sm90_persistent_ws_rasterized` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `combination/splitk_reduction` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `combination/streamk_load_balanced` — **snippet**: the Code Example only shows driver-side calls; the kernels and launch context it references are not defined
- `combination/tiled_double_buffered_cpasync` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `combination/tma_multicast_swizzle` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `strategy/algorithmic_register_reduction` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/asynchronous_execution` — **snippet**: the Code Example only shows driver-side calls; the kernels and launch context it references are not defined
- `strategy/block_size_adaptation` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/cache_access_hints` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/cache_blocking_algorithms` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/cluster_geometry_tuning` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `strategy/constant_memory_usage` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/cuda_graphs` — **snippet**: the Code Example only shows driver-side calls; the kernels and launch context it references are not defined
- `strategy/dynamic_parallelism` — **arch_skipped**: CDP1 is available on sm_86, but this document targets the improved CDP2 path (sm_90+) and now points at the CUDA samples reference; its previous example was a pseudocode fragment
- `strategy/dynamic_smem_opt_in` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/grid_wave_alignment` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/instruction_reordering` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/launch_bounds_tuning` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/memory_coalescing_optimization` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/multiple_accumulators` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/occupancy_memory_codesign` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/persistent_kernels` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/programmatic_dependent_launch` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `strategy/register_pressure_reduction` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/resource_balanced_design` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/setmaxnreg_register_reallocation` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `strategy/shared_memory_optimization` — **resource_skipped**: before_smem needs 2*128*128*4 = 128 KiB dynamic smem; the A40 per-block opt-in limit is 99 KiB, so the before/after pair cannot run on this GPU
- `strategy/spill_elimination` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/stream_ordered_allocation` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/tcgen05_blackwell` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `strategy/thread_block_cluster` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `strategy/tma_async_copy` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `strategy/tma_swizzle_bank_conflicts` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `strategy/tmem_allocation_tuning` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `strategy/transfer_optimization` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/warp_specialization` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `strategy/warp_tiling` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/wgmma_async` — **arch_skipped**: the document points at an upstream sm_90+ implementation; the technique cannot run on the sm_86 A40 workers
- `strategy/work_distribution_optimization` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program
- `strategy/zero_copy_memory` — **fragment**: the Code Example is intentionally incomplete (pseudocode / ... markers), not an executable program

## Failures

None among the 75 runnable sm_86 examples.

## sm_86 allowlist

- `strategy/adaptive_block_sizing` — the compile verifier skipped this document conservatively; it was added to the sm_86 allowlist and compiled/run on the GPU
- `strategy/cooperative_groups` — the compile verifier skipped this document conservatively; it was added to the sm_86 allowlist and compiled/run on the GPU
- `strategy/shared_memory_blocking` — the compile verifier skipped this document conservatively; it was added to the sm_86 allowlist and compiled/run on the GPU
