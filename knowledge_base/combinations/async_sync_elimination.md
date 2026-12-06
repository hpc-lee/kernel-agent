# async_sync_elimination

## Overview
- Members (in application order): async_pipeline_sync_reduction -> warp_specialization
- Target architecture: sm_90a
- Bottleneck type: synchronization (block-wide barriers serialize the sm_90a pipeline)

## Principle
`async_pipeline_sync_reduction` is both the goal and the mechanism: replace the `__syncthreads()`-per-stage producer-consumer rendezvous with mbarrier / `cuda::pipeline` phase counters, so only the threads that actually need a tile block on it. With TMA (`cp.async.bulk.tensor`) the copy can arrive at the mbarrier automatically on completion, so a consumer's `__mbarrier_test_wait` spins only on the data it needs while the producer keeps loading; the strategy document covers both the high-level `cuda::pipeline` API and the low-level mbarrier arrive/wait primitives. `warp_specialization` creates the partition that makes this pay: a small producer warpgroup issues bulk copies and arrives, the consumer warpgroups wait on the mbarrier, run tensor-core MMA, and release the stage through a second (empty) barrier set, so producers never block on consumers' compute. The handoff chain per stage is: producer loads stage s and arrives on `ready_bar[s]`; consumer's `test_wait` passes; consumer computes; consumer arrives on `empty_bar[s]`; producer's wait on `empty_bar[s]` passes and the stage is reused. This requires an sm_90a warp-specialized kernel for the TMA-accelerated producer path; the expected arrival counts must match exactly and producers must `arrive_and_drop` on exit or the consumers hang.

The same handoff is expressed with per-stage mbarriers: a producer arrives on the data barrier, the consumer waits on its phase, and a second barrier returns the buffer to the producer (producer/consumer warpgroup roles).

## Applicable Scenarios
- sm_90a warp-specialized GEMM where `__syncthreads()` per stage is the top stall
- producer and consumer stages can be decoupled with mbarrier arrive/wait
- TMA bulk copies complete asynchronously
- the pipeline has enough stages to hide copy latency

## Code Example

Upstream reference: NVIDIA CUTLASS, commit `dc45f979ae336a235da1676b311f35efeb30149a` (BSD-3-Clause).

- `include/cutlass/pipeline/sm90_pipeline.hpp` — `PipelineTmaAsync` (line 271) replaces block-wide barriers with per-stage producer/consumer synchronization.
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/pipeline/sm90_pipeline.hpp#L271
- `include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized.hpp` — the warp-specialized kernel that consumes the pipeline (line 65).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized.hpp#L65
- `examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu` — an end-to-end example.
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu

This technique requires the sm_90a target (Hopper). The project's verified workers are sm_86 (A40), which do not support it, so this document intentionally provides no local code example. The linked implementation is the reference for the full instruction, descriptor, and synchronization sequence.

## References
- CUTLASS template: include/cutlass/gemm/kernel/sm90_mma_tma_gmma_ss_warpspecialized.hpp (canonical warp-specialized TMA + mbarrier mainloop, referenced by warp_specialization.md)
- Member strategy docs: strategies/async_pipeline_sync_reduction.md, strategies/warp_specialization.md
