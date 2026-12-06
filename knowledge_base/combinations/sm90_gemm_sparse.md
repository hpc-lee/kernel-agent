# sm90_gemm_sparse

## Overview
- Members (in application order): compression_techniques -> tma_async_copy -> async_pipeline_sync_reduction -> warp_specialization -> wgmma_async
- Target architecture: sm_90a
- Bottleneck type: compute throughput (Hopper sparse GEMM; metadata and three TMA streams must stay in lockstep)

## Principle
This combines 2:4 structured sparsity with the Hopper warp-specialized TMA pipeline: the dense A matrix is replaced by a compressed A plus a metadata (E) tensor, and the hardware sparse tensor core does the rest. The configuration fixes the compression: the sparsity selector is 2 (2:4), metadata is 4 bits per 4-element chunk (2 bits/element for FP16/BF16, 4 bits for TF32), so a K-tile of A shrinks to half its dense bytes and E is 1/8 of dense A. The producer lane issues three TMA loads per stage  - A, E, and B  - all against the same per-stage mbarrier (one producer thread event), with multicast masks applied to A/E along one cluster axis and B along the other; the E tensor uses its own TMA descriptor because its stride/layout differs from A. The consumer warpgroup first copies the stage's metadata smem -> registers and then issues the sparse wgmma with the metadata zipped to the A descriptor: each 64x64x16 wgmma sub-tile carries the 2:4 selection bits so the tensor core skips the zero columns of A. Sync follows the standard Hopper pattern (phase-tracking consumer waits, warpgroup arrive/commit, and a bounded number of in-flight MMA batches), so the E-fragment load and the sparse MMA overlap with the next TMA stage. The effective win is bandwidth + math: half the A bytes move (`compression_techniques`) and the tensor core does half the MACs, while the pipeline structure stays identical to the dense mainline.

## Applicable Scenarios
- the target is sm_90a and the operands are 2:4 structured sparse
- sparse metadata is available in the required layout
- TMA can stream A, E, and B concurrently
- the problem size amortizes the sparse pipeline overhead

## Code Example

Upstream reference: NVIDIA CUTLASS, commit `dc45f979ae336a235da1676b311f35efeb30149a` (BSD-3-Clause).

- `examples/62_hopper_sparse_gemm/62_hopper_sparse_gemm.cu` — a complete structured-sparse Hopper GEMM, including the compressor that builds the metadata (sparse kernel setup at line 100).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/examples/62_hopper_sparse_gemm/62_hopper_sparse_gemm.cu#L100
- `include/cutlass/gemm/collective/sm90_sparse_mma_tma_gmma_ss_warpspecialized.hpp` — the sparse mainloop with its metadata and operand pipelines (line 73).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/gemm/collective/sm90_sparse_mma_tma_gmma_ss_warpspecialized.hpp#L73

This technique requires the sm_90a target (Hopper). The project's verified workers are sm_86 (A40), which do not support it, so this document intentionally provides no local code example. The linked implementation is the reference for the full instruction, descriptor, and synchronization sequence.

## References
- CUTLASS `include/cutlass/gemm/collective/sm90_sparse_mma_tma_gmma_ss_warpspecialized.hpp` (CollectiveMma for `MainloopSm90TmaGmmaWarpSpecializedSparse<Stages, ClusterShape, KernelSchedule>`; 3 TMA streams A/E/B under one `PipelineTmaAsync<Stages>` barrier, `make_zip_tensor(tCrA, tErE)` sparse wgmma, `K_PIPE_MMAS` gating)
- CUTLASS `include/cutlass/gemm/collective/builders/sm90_sparse_config.inl` (`ElementASparsity == 2`, 4-bit metadata per chunk, 2 bits/element FP16/BF16, 4 bits TF32)
- Member strategy docs: strategies/compression_techniques.md, strategies/tma_async_copy.md, strategies/async_pipeline_sync_reduction.md, strategies/warp_specialization.md, strategies/wgmma_async.md
