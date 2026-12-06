# sm90_gemm_tma_warpspecialized

## Overview
- Members (in application order): tma_async_copy -> async_pipeline_sync_reduction -> warp_specialization -> wgmma_async -> register_blocking -> tma_swizzle_bank_conflicts
- Target architecture: sm_90a
- Bottleneck type: compute throughput (Hopper warp-specialized TMA GEMM mainloop)

## Principle
This is the Hopper mainline GEMM: the CTA is split into producer and consumer warp groups, and the two communicate only through mbarrier phase transitions, never `__syncthreads`. At kernel level there is one load warpgroup and the block is sized as `size(TiledMma) + 128` threads, so a 128x128x64 tile uses 8 warps: warpgroup 0 is the producer (warp 0 also handles epilogue loads, warps 1-3 idle on the load path) and warpgroup 1 is the consumer. Only one elected lane issues both TMA loads for A and B per stage, each against the same per-stage mbarrier (`producer_acquire` -> get barrier -> `tma_load` with the multicast mask), so a single phase flip signals that both operands of stage `k` are fully in shared memory. The smem layouts are rank-3 `(BLK_M, BLK_K, PIPE)`/`(BLK_N, BLK_K, PIPE)` with `PIPE = Stages` (Stages >= 2), and the swizzle pattern is baked into the smem layout atom that TMA writes directly, so the consumer's GMMA reads are bank-conflict-free with zero software overhead (`tma_swizzle_bank_conflicts`). The consumer warpgroup computes with `wgmma.mma_async`: A/B are smem descriptors, each `wgmma` call issues a warpgroup-level MMA, and the arrive/commit operations group all K-blocks of one stage into one GMMA batch. With one MMA batch in flight the consumer releases the just-consumed stage right after the wait, so the producer can refill it while one MMA batch is still in flight  - the pipeline depth (Stages) and the in-flight-MMA count (1) jointly bound how many stages stay live.

## Applicable Scenarios
- the target is sm_90a
- TMA multicast and swizzled tiles are available
- producer and consumer warpgroups can be dedicated
- a deep multi-stage pipeline fits in shared memory

## Code Example

Upstream reference: NVIDIA CUTLASS, commit `dc45f979ae336a235da1676b311f35efeb30149a` (BSD-3-Clause).

- `include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized.hpp` — the Hopper warp-specialized TMA GEMM kernel (line 65).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized.hpp#L65
- `include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp` — the TMA producer and wgmma consumer with the pipeline (line 72).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp#L72
- `examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu` — a complete end-to-end example.
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu

This technique requires the sm_90a target (Hopper). The project's verified workers are sm_86 (A40), which do not support it, so this document intentionally provides no local code example. The linked implementation is the reference for the full instruction, descriptor, and synchronization sequence.

## References
- CUTLASS `include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp` (CollectiveMma for `MainloopSm90TmaGmmaWarpSpecialized<Stages, ClusterShape, KernelSchedule>`; `PipelineTmaAsync<Stages>`, `NumProducerThreadEvents = 1`, `K_PIPE_MMAS = 1`, `warpgroup_arrive/commit_batch/wait`, smem rank-3 `PIPE = Stages`)
- CUTLASS `include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized.hpp` (`NumLoadWarpGroups = 1`, `MaxThreadsPerBlock = size(TiledMma) + NumThreadsPerWarpGroup`, `WarpGroupRole {Producer, Consumer}`)
- Member strategy docs: strategies/tma_async_copy.md, strategies/async_pipeline_sync_reduction.md, strategies/warp_specialization.md, strategies/wgmma_async.md, strategies/register_blocking.md, strategies/tma_swizzle_bank_conflicts.md
