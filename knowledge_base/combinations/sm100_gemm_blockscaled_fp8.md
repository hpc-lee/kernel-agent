# sm100_gemm_blockscaled_fp8

## Overview
- Members (in application order): tma_async_copy -> cp_async_pipelining -> warp_specialization -> tcgen05_blackwell -> tmem_allocation_tuning -> tensor_core_precision_tuning
- Target architecture: sm_100a, sm_101a, sm_103a
- Bottleneck type: compute throughput (Blackwell block-scaled FP8 GEMM; tensor cores and TMEM must be fed continuously)

## Principle
Block-scaled FP8 GEMM (per-tile scale factors, e.g. `fp8 with SFVecSize=32` blocks) adds two narrow auxiliary streams to the Blackwell mainline: the scale factors SFA/SFB. The producer lane issues four TMA loads per stage  - A, B, SFA and SFB (u16)  - all against the single per-stage mbarrier, so one phase flip makes the full operand set of stage k visible; the auxiliary streams are where `cp_async_pipelining` still applies when the narrow, strided payload does not justify a TMA descriptor, with the scale-factor stream moved through cp.async and an mbarrier counting cp.async completions. Scale factors are staged in shared memory (each with its own `PIPE = Stages` mode) and then moved into TMEM before the MMA: the MMA warp copies smem->TMEM with the UTCCP (TMEM copy engine), producing TMEM-resident SFA/SFB fragments that sit next to the accumulator. This is a pure TMEM-allocation play: 256 KB of TMEM per CTA must hold the double-buffered FP32 accumulators plus the scale-factor fragments, and the per-stage offsets lay them out (an overlapping-accumulator variant can even overlap the accumulator pipeline with the MMA loop). The tcgen05 MMA itself is then one instruction stream: a tiled MMA with runtime e4m3/e5m2 formats set from the instruction descriptor, per-K-block scale-out zero/one, reading A/B smem descriptors plus the TMEM scale factors  - the FP8 precision (`tensor_core_precision_tuning`) is what makes the extra scale-factor plumbing pay off, roughly doubling FP16 tensor throughput on Blackwell.

## Applicable Scenarios
- the target is sm_100a, sm_101a, or sm_103a
- block-scaled FP8 operands with per-block scale factors
- TMA and the tcgen05 mainloop are available
- the problem is large enough to amortize TMEM allocation and scale-factor loads

## Code Example

Upstream reference: NVIDIA CUTLASS, commit `dc45f979ae336a235da1676b311f35efeb30149a` (BSD-3-Clause).

- `include/cutlass/gemm/collective/sm100_blockscaled_mma_warpspecialized.hpp` — the block-scaled Blackwell mainloop (line 81).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/gemm/collective/sm100_blockscaled_mma_warpspecialized.hpp#L81
- `include/cutlass/detail/sm100_blockscaled_layout.hpp` — the scale-factor layout used by the block-scaled MMA.
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/detail/sm100_blockscaled_layout.hpp
- `examples/72_blackwell_narrow_precision_gemm/72c_blackwell_mixed_mxfp8_bf16_gemm.cu` — a complete block-scaled MXFP8/BF16 GEMM (kernel schedule at line 139).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/examples/72_blackwell_narrow_precision_gemm/72c_blackwell_mixed_mxfp8_bf16_gemm.cu#L139

This technique requires Blackwell datacenter hardware (sm_100a / sm_101a / sm_103a). The project's verified workers are sm_86 (A40), which do not support tcgen05 or TMEM, so this document intentionally provides no local code example. The linked implementation is the reference for the full instruction, descriptor, and synchronization sequence.

## References
- CUTLASS `include/cutlass/gemm/collective/sm100_blockscaled_mma_warpspecialized.hpp` (CollectiveMma for `MainloopSm100TmaUmmaWarpSpecializedBlockScaled<Stages, SchedulerPipelineStageCount, AccumulatorPipelineStageCount, ...>`; four TMA streams A/B/SFA/SFB under one `PipelineTmaUmmaAsync<Stages>` barrier, `SmemLayoutSFA/SFB` with `PIPE = Stages`, `make_utccp_copy(SM100_UTCCP_4x32dp128bit_2cta/1cta)` smem->TMEM, TMEM `tCtSFA/tCtSFB` fragments, `UMMA::ScaleOut`, runtime `a_format_/b_format_`)
- CUTLASS `include/cutlass/gemm/collective/sm100_blockscaled_mma_mixed_tma_cpasync_warpspecialized.hpp` (cp.async scale-factor stream variant)
- Member strategy docs: strategies/tma_async_copy.md, strategies/cp_async_pipelining.md, strategies/warp_specialization.md, strategies/tcgen05_blackwell.md, strategies/tmem_allocation_tuning.md, strategies/tensor_core_precision_tuning.md
