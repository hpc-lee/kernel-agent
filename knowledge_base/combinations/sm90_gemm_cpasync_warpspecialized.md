# sm90_gemm_cpasync_warpspecialized

## Overview
- Members (in application order): cp_async_pipelining -> async_pipeline_sync_reduction -> warp_specialization -> wgmma_async
- Target architecture: sm_90a
- Bottleneck type: compute throughput (Hopper GEMM with a cp.async producer and a warp-specialized wgmma consumer)

## Principle
This is the cp.async variant of the Hopper warp-specialized GEMM, used when TMA is not applicable (small tiles, unaligned strides, or a fallback path). The producer warpgroup issues `cp.async` (with per-tile predicates for M/N/K residue) from global memory into the rank-3 smem stages `(BLK_M, BLK_K, PIPE)`/`(BLK_N, BLK_K, PIPE)` with `PIPE = Stages` (`Stages >= 2`), and hands each stage over by arming an mbarrier to count cp.async completions, so it flips exactly when the stage's bytes land. The pipeline uses mbarrier phase tracking (not the `__syncthreads`-based flow), so producer and consumer progress independently. The consumer warpgroup runs wgmma, but with an asymmetric operand path: the A operand is loaded from smem into registers; a register-level double buffer prefetches the next K-block into A fragments while the current one is consumed. The B operand is first transposed in shared memory into the layout wgmma's smem descriptor expects, because raw cp.async does not transpose, unlike TMA. MMAs are issued per warpgroup with `warpgroup_arrive`/`warpgroup_commit_batch` and `warpgroup_wait<2>` keeps two batches in flight while the consumer wait on the mbarrier gates each new stage.

## Applicable Scenarios
- the target is sm_90a and TMA is not used for the A operand
- a warp-specialized producer/consumer pipeline is possible
- wgmma is available and the shared-memory operands fit
- K is large enough to amortize pipeline fill

## Code Example

Upstream reference: NVIDIA CUTLASS, commit `dc45f979ae336a235da1676b311f35efeb30149a` (BSD-3-Clause).

- `include/cutlass/gemm/kernel/sm90_gemm_warpspecialized.hpp` — the Hopper warp-specialized kernel that uses cp.async instead of TMA (line 59).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/gemm/kernel/sm90_gemm_warpspecialized.hpp#L59
- `include/cutlass/gemm/collective/sm90_mma_multistage_gmma_ss_warpspecialized.hpp` — the multistage cp.async producer and wgmma consumer (line 71).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/gemm/collective/sm90_mma_multistage_gmma_ss_warpspecialized.hpp#L71

This technique requires the sm_90a target (Hopper). The project's verified workers are sm_86 (A40), which do not support it, so this document intentionally provides no local code example. The linked implementation is the reference for the full instruction, descriptor, and synchronization sequence.

## References
- CUTLASS `include/cutlass/gemm/collective/sm90_mma_multistage_gmma_rs_warpspecialized.hpp` (CollectiveMma for `MainloopSm90CpAsyncGmmaRmemAWarpSpecialized<Stages, ClusterShape, KernelSchedule>`; `PipelineAsync<Stages>`, `cpasync_barrier_arrive`, smem->rmem A copy atoms, in-smem B transpose, `warpgroup_wait<2>`)
- Member strategy docs: strategies/cp_async_pipelining.md, strategies/async_pipeline_sync_reduction.md, strategies/warp_specialization.md, strategies/wgmma_async.md
