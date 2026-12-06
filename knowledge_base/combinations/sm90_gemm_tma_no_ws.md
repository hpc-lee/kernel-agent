# sm90_gemm_tma_no_ws

## Overview
- Members (in application order): tma_async_copy -> async_pipeline_sync_reduction -> wgmma_async -> multi_stage_software_pipeline
- Target architecture: sm_90a
- Bottleneck type: compute throughput (Hopper GEMM without warp specialization; TMA producer and wgmma consumer share warps)

## Principle
This is the non-warp-specialized Hopper mainloop: a single warpgroup of 128 threads (4 warps for the standard 128x128x64 GMMA atom) is registered in the pipeline as both producer and consumer, so the same warps issue TMA loads and then run the MMAs. The TMA loads are still issued by exactly one elected lane against per-stage mbarriers, but no dedicated producer warps exist; the other lanes wait at the barrier with the MMA work. The pipeline is split into two counters: `K_PIPE_MAX = Stages` bounds the TMA buffers while `K_PIPE_MMAS` bounds the number of GMMA batches kept in flight, with `K_PIPE_TMAS = K_PIPE_MAX - K_PIPE_MMAS` buffers always reserved for in-flight TMA loads. The prologue fills the pipeline with `min(K_PIPE_MAX, k_tile_count)` TMA loads, then the warpgroup consumes stages in lockstep: consumer wait on the phase-tracking mbarrier, warpgroup arrive + wgmma + commit per stage, then wait for the in-flight MMA count before releasing the buffer. This trades the warp-specialization overlap for simplicity and occupancy: the 128-thread block footprint leaves room for more CTAs per SM, which itself hides latency across blocks instead of across producer/consumer warps.

## Applicable Scenarios
- the target is sm_90a and warp specialization is not desired
- TMA can supply tiles to a single-role warpgroup
- enough stages are available to hide TMA latency
- the register and shared-memory budget fits the non-specialized schedule

## Code Example

Upstream reference: NVIDIA CUTLASS, commit `dc45f979ae336a235da1676b311f35efeb30149a` (BSD-3-Clause).

- `include/cutlass/gemm/kernel/sm90_gemm_tma.hpp` — the Hopper TMA GEMM kernel without warp specialization (line 61).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/gemm/kernel/sm90_gemm_tma.hpp#L61
- `include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss.hpp` — the single-warp-group TMA/wgmma mainloop (line 71).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss.hpp#L71

This technique requires the sm_90a target (Hopper). The project's verified workers are sm_86 (A40), which do not support it, so this document intentionally provides no local code example. The linked implementation is the reference for the full instruction, descriptor, and synchronization sequence.

## References
- CUTLASS `include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss.hpp` (CollectiveMma for `MainloopSm90TmaGmma<Stages, ClusterShape, PipelineAsyncMmaStages>`; `ThreadCount = size(TiledMma)`, role `ProducerConsumer`, `K_PIPE_MAX/K_PIPE_MMAS/K_PIPE_TMAS`, prologue TMA count `min(K_PIPE_MAX, k_tile_count)`, `warpgroup_wait<K_PIPE_MMAS>`)
- Member strategy docs: strategies/tma_async_copy.md, strategies/async_pipeline_sync_reduction.md, strategies/wgmma_async.md, strategies/multi_stage_software_pipeline.md
