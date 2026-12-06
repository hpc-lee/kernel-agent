# sm90_gemm_mixed_input

## Overview
- Members (in application order): tma_async_copy -> async_pipeline_sync_reduction -> warp_specialization -> wgmma_async -> tensor_core_precision_tuning
- Target architecture: sm_90a
- Bottleneck type: compute throughput (Hopper GEMM with mixed input dtypes; dequantization must overlap MMA)

## Principle
This is the Hopper mainline with A and B in different precisions (e.g. FP8 x BF16, FP8 x FP16, or TF32 x BF16), each operand having its own TMA descriptor sized for its own element width. The single elected producer lane issues the A-load and the B-load against the same per-stage mbarrier, so the two streams of different widths still complete as one synchronization event; optional scale/zero tensors for FP8 blockwise scaling are loaded into the same stage. On the consumer side the operand asymmetry is handled in registers: the mixed-precision A path copies A smem -> registers with a per-K-block prefetch of block `kb+2` while block `kb` is being consumed, and converts/dequantizes it in registers before the wgmma, while B is read directly through its smem descriptor. At least four K-blocks must remain in flight per stage (a 64-element K-tile with an m64n64k16 wgmma gives four), and an outstanding-batch bound of at most seven keeps the released stage refillable by TMA. Because the wide operand (say FP16/BF16) and narrow operand (FP8) consume different bytes per tile, the TMA transaction bytes and the mbarrier `expect_tx` count are computed per operand, which keeps the stage budget matched to the slower stream.

## Applicable Scenarios
- the target is sm_90a and A/B have different precisions
- dequantization can be fused into the mainloop
- TMA descriptors support the operand layouts
- the tolerance permits on-the-fly conversion

## Code Example

Upstream reference: NVIDIA CUTLASS, commit `dc45f979ae336a235da1676b311f35efeb30149a` (BSD-3-Clause).

- `examples/55_hopper_mixed_dtype_gemm/55_hopper_mixed_dtype_gemm.cu` — the Hopper mixed-input GEMM, including on-the-fly conversion and scaling modes (kernel schedule at line 154).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/examples/55_hopper_mixed_dtype_gemm/55_hopper_mixed_dtype_gemm.cu#L154
- `include/cutlass/gemm/collective/sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp` — the collective that overlaps dequantization with the wgmma mainloop (line 81).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/gemm/collective/sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp#L81

This technique requires the sm_90a target (Hopper). The project's verified workers are sm_86 (A40), which do not support it, so this document intentionally provides no local code example. The linked implementation is the reference for the full instruction, descriptor, and synchronization sequence.

## References
- CUTLASS `include/cutlass/gemm/collective/sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp` (CollectiveMma for `MainloopSm90TmaGmmaRmemAWarpSpecializedMixedInput<Stages, ClusterShape, KernelSchedule>`; per-operand TMA descriptors under one `PipelineTmaAsync<Stages>` barrier, smem->rmem A copy + `dequantize_A_kblock`, `K_BLOCK_MAX >= 4` assert, `warpgroup_wait<min(K_BLOCK_MAX-1,7)>`)
- Member strategy docs: strategies/tma_async_copy.md, strategies/async_pipeline_sync_reduction.md, strategies/warp_specialization.md, strategies/wgmma_async.md, strategies/tensor_core_precision_tuning.md
