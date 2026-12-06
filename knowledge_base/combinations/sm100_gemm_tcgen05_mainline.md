# sm100_gemm_tcgen05_mainline

## Overview
- Members (in application order): tma_async_copy -> async_pipeline_sync_reduction -> warp_specialization -> tcgen05_blackwell -> tmem_allocation_tuning -> register_blocking
- Target architecture: sm_100a, sm_101a, sm_103a
- Bottleneck type: compute throughput (Blackwell tcgen05 mainloop; TMEM and tensor-core scheduling limit throughput)

## Principle
This is the Blackwell mainline GEMM: warp specialization is carried one step further than Hopper, with five explicit warp roles in the kernel  - scheduler, mainloop-load, MMA, epilogue-load, and epilogue. A scheduler warp fetches tiles, one elected lane of the mainloop-load warp issues the TMA loads, an MMA warp runs tcgen05, and the epilogue split into load/store warps drains TMEM. The pipeline gives the producer lane a per-stage mbarrier: it locks a stage, gets the barrier, and issues the A and B TMA copies, exactly like Hopper  - but the consumer changes fundamentally. `tcgen05.mma` is issued by a single thread of the MMA warp (not a whole warpgroup), the A/B operands are read through smem descriptors, and the accumulator fragment is TMEM-resident: accumulators live in TMEM and are cycled through a number of accumulator-pipeline stages, where the producer waits for a TMEM buffer to empty before the next tile reuses it. Because TMEM is a per-CTA resource of 512 columns x 128 rows x 32 bits = 256 KB, double-buffering accumulators (plus the shared-memory mainloop stages) is exactly the `tmem_allocation_tuning` budget: a per-stage slice selects the accumulator, and the TMEM offsets are relocated at runtime. The register-tiling role shrinks accordingly: with results in TMEM, per-thread register pressure drops to just the A/B fragments, and the MMA warp's registers are free for descriptor operands. 2-SM mode pairs two CTAs per MMA through a 2-SM TMA load and an atom-thread-ID slice, with an MMA trampoline cluster barrier used for the peer CTA.

## Applicable Scenarios
- the target is sm_100a, sm_101a, or sm_103a
- a GEMM or attention mainloop can use UMMA/tcgen05
- TMEM allocation and the accumulator pipeline are the limiting resources
- TMA multicast and the required cluster shapes are available

## Code Example

Upstream reference: NVIDIA CUTLASS, commit `dc45f979ae336a235da1676b311f35efeb30149a` (BSD-3-Clause).

- `include/cutlass/gemm/kernel/sm100_gemm_tma_warpspecialized.hpp` — the Blackwell TMA warp-specialized kernel (line 67).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/gemm/kernel/sm100_gemm_tma_warpspecialized.hpp#L67
- `include/cutlass/gemm/collective/sm100_mma_warpspecialized.hpp` — the tcgen05 collective mainloop (line 81).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/gemm/collective/sm100_mma_warpspecialized.hpp#L81
- `examples/70_blackwell_gemm/70_blackwell_fp16_gemm.cu` — a complete Blackwell GEMM built from this kernel (schedule at line 138).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/examples/70_blackwell_gemm/70_blackwell_fp16_gemm.cu#L138

This technique requires Blackwell datacenter hardware (sm_100a / sm_101a / sm_103a). The project's verified workers are sm_86 (A40), which do not support tcgen05 or TMEM, so this document intentionally provides no local code example. The linked implementation is the reference for the full instruction, descriptor, and synchronization sequence.

## References
- CUTLASS `include/cutlass/gemm/collective/sm100_mma_warpspecialized.hpp` (CollectiveMma for `MainloopSm100TmaUmmaWarpSpecialized<Stages, SchedulerPipelineStageCount, AccumulatorPipelineStageCount, ClusterShape, ArchTag>`; `PipelineTmaUmmaAsync`, `is_tmem` accumulators, `accumulator_pipeline.producer_acquire`, `UMMA::ScaleOut`, TMA 2SM atoms)
- CUTLASS `include/cutlass/gemm/kernel/sm100_gemm_tma_warpspecialized.hpp` (`WarpCategory {MMA, Sched, MainloopLoad, EpilogueLoad, Epilogue}`, TMEM allocator + `TmemAllocBarrier`)
- Member strategy docs: strategies/tma_async_copy.md, strategies/async_pipeline_sync_reduction.md, strategies/warp_specialization.md, strategies/tcgen05_blackwell.md, strategies/tmem_allocation_tuning.md, strategies/register_blocking.md
