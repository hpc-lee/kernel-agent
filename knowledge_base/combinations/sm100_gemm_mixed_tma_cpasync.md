# sm100_gemm_mixed_tma_cpasync

## Overview
- Members (in application order): tma_async_copy -> cp_async_pipelining -> async_pipeline_sync_reduction -> warp_specialization -> tcgen05_blackwell -> tmem_allocation_tuning
- Target architecture: sm_100a, sm_101a, sm_103a
- Bottleneck type: compute throughput (Blackwell GEMM mixing TMA and cp.async producer paths)

## Principle
This Blackwell mainloop splits the two operand streams across two different asynchronous copy engines: A rides the TMA pipeline while B is moved with cp.async. The two producer paths are deliberately asymmetric: the elected lane issues the bulk A load against the TMA mbarrier, while the producer warps issue cp.async (16 bytes per thread, with N/K-bound predicates) into B's smem stages and arm a second mbarrier to count cp.async completions. This is the right tool split when the secondary operand is small, strided, or only partially covered (e.g. a K-tail with residue, where TMA alignment fails): cp.async handles the ragged tail with per-thread predicates while TMA keeps the bulk stream efficient. The MMA warp must then wait on both barriers per stage before issuing tcgen05: the TMA consumer wait gates the A descriptor and the cp.async consumer wait gates the B descriptor, and the MMA reads A from the TMA smem descriptor and B from the cp.async smem descriptor in one instruction. Accumulators remain TMEM-resident and double-buffered through an accumulator pipeline, so `tmem_allocation_tuning` applies unchanged; in 2-SM mode a cluster barrier with a per-stage phase flip coordinates the peer CTA between the two waits.

## Applicable Scenarios
- the target is sm_100a, sm_101a, or sm_103a
- one operand benefits from TMA while the other is produced with cp.async
- both producer paths can share the UMMA consumer pipeline
- tile sizes and stage counts match the two pipelines

## Code Example

Upstream reference: NVIDIA CUTLASS, commit `dc45f979ae336a235da1676b311f35efeb30149a` (BSD-3-Clause).

- `include/cutlass/gemm/kernel/sm100_gemm_mixed_tma_cpasync_warpspecialized.hpp` — the kernel that combines a TMA producer path and a cp.async producer path (line 78).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/gemm/kernel/sm100_gemm_mixed_tma_cpasync_warpspecialized.hpp#L78
- `include/cutlass/gemm/collective/sm100_mma_mixed_tma_cpasync_warpspecialized.hpp` — the corresponding collective mainloop (line 83).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/gemm/collective/sm100_mma_mixed_tma_cpasync_warpspecialized.hpp#L83
- `examples/92_blackwell_moe_gemm/92_blackwell_moe_gemm_regular.cu` — uses `KernelMixedTmaCpAsyncWarpSpecialized1SmSm100` (lines 173 and 508).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/examples/92_blackwell_moe_gemm/92_blackwell_moe_gemm_regular.cu#L173

This technique requires Blackwell datacenter hardware (sm_100a / sm_101a / sm_103a). The project's verified workers are sm_86 (A40), which do not support tcgen05 or TMEM, so this document intentionally provides no local code example. The linked implementation is the reference for the full instruction, descriptor, and synchronization sequence.

## References
- CUTLASS `include/cutlass/gemm/collective/sm100_mma_mixed_tma_cpasync_warpspecialized.hpp` (`MainloopPipelineTMA = PipelineTmaUmmaAsync<Stages>`, `MainloopPipelineCpAsync = PipelineUmmaConsumerAsync<Stages>`, `load_tma`/`load_cpasync`, `producer_commit_local(..., cpasync_barrier_arrive)`, dual `consumer_wait` + `mma_trampoline_barrier` in `mma()`)
- Member strategy docs: strategies/tma_async_copy.md, strategies/cp_async_pipelining.md, strategies/async_pipeline_sync_reduction.md, strategies/warp_specialization.md, strategies/tcgen05_blackwell.md, strategies/tmem_allocation_tuning.md
