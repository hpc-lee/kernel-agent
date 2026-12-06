# sm90_persistent_ws_rasterized

## Overview
- Members (in application order): persistent_kernels -> warp_specialization -> thread_block_cluster -> cluster_geometry_tuning -> tma_async_copy
- Target architecture: sm_90a
- Bottleneck type: insufficient parallelism / wave quantization (persistent CTAs and rasterization improve L2 reuse and tail balance)

## Principle
`persistent_kernels` sets the grid: instead of one block per output tile, the kernel is launched with a grid equal to the resident capacity (clusters per SM x SMs), and each cluster loops over many tiles, claiming work from a persistent tile scheduler. `thread_block_cluster` + `cluster_geometry_tuning` shape the scheduling unit: tiles are assigned per cluster (the scheduler rasterizes over cluster IDs, not block IDs), and a 2x1x1 cluster is the typical geometry that gives TMA multicast along the N dimension; the scheduler maps `cluster_id -> (work_idx_m, work_idx_n)` with a `log2_swizzle` XOR-swizzle so consecutive clusters are scheduled onto consecutive M-tiles (raster order along N), spreading L2 pressure. `warp_specialization` organizes each 256-thread CTA as two warpgroups — warpgroup 0 is the producer (4 warps), warpgroup 1 is the consumer (4 warps) — and `tma_async_copy` is the producer's tool: the producer warpgroup issues `cp.async.bulk.tensor` loads with multicast masks and mbarrier `complete_tx::bytes` completion, while the consumer warpgroup waits on the barrier and runs wgmma. A static assertion ensures the tile scheduler is a persistent scheduler; per-tile work, cluster-local rasterization, and the mbarrier handoff inside the mainloop pipeline are recomputed each iteration so the same resident clusters drain the whole grid without relaunch.

## Applicable Scenarios
- an sm_90a GEMM with many output tiles
- launch overhead or the tail wave limits non-persistent scheduling
- cluster rasterization can improve L2 locality
- the persistent scheduler supports the tile shape

## Code Example

Upstream reference: NVIDIA CUTLASS, commit `dc45f979ae336a235da1676b311f35efeb30149a` (BSD-3-Clause).

- `include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp` — the persistent warp-specialized kernel (line 60).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp#L60
- `include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp` — `PersistentTileSchedulerSm90` (line 40) and the raster-order options.
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp#L40
- `examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu` — exposes `--rasterization` and `--swizzle` for the persistent scheduler (options at lines 183 and 193).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu#L183

This technique requires the sm_90a target (Hopper). The project's verified workers are sm_86 (A40), which do not support it, so this document intentionally provides no local code example. The linked implementation is the reference for the full instruction, descriptor, and synchronization sequence.

## References
- CUTLASS references: `include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized.hpp` (WarpGroupRole Producer/Consumer, static_assert PersistentScheduler, mainloop pipeline with mbarrier), `include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp` (PersistentTileSchedulerSm90, RasterOrder::AlongN, log2_swizzle cluster swizzle), `include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp` (TMA multicast masks)
- Member strategy docs: strategies/persistent_kernels.md, strategies/warp_specialization.md, strategies/thread_block_cluster.md, strategies/cluster_geometry_tuning.md, strategies/tma_async_copy.md
