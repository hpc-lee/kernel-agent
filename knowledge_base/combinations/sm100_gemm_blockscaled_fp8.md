# sm100_gemm_blockscaled_fp8

## Overview
<!-- TODO: risk profile stats pending from user -->
- Members (in application order): tma_async_copy -> cp_async_pipelining -> warp_specialization -> tcgen05_blackwell -> tmem_allocation_tuning -> tensor_core_precision_tuning
- Target architecture: sm_100a, sm_101a
- Bottleneck type: compute throughput (Blackwell block-scaled FP8 GEMM; tensor cores and TMEM must be fed continuously)

## Principle
Block-scaled FP8 GEMM (per-tile scale factors, e.g. `fp8 with SFVecSize=32` blocks) adds two narrow auxiliary streams to the Blackwell mainline: the scale factors SFA/SFB. In `sm100_blockscaled_mma_warpspecialized.hpp` (`MainloopSm100TmaUmmaWarpSpecializedBlockScaled<Stages, SchedulerPipelineStageCount, AccumulatorPipelineStageCount, ...>`) the producer lane issues four TMA loads per stage  - A, B, SFA and SFB (u16)  - all against the single per-stage mbarrier of `PipelineTmaUmmaAsync<Stages>` (`producer_acquire` -> `producer_get_barrier` -> `copy(observed_tma_load_a_/b_/sfa_/sfb_.with(bar, mcast), ...)`), so one phase flip makes the full operand set of stage k visible; the auxiliary streams are where the `cp_async_pipelining` strategy still applies in the sibling `sm100_blockscaled_mma_mixed_tma_cpasync_warpspecialized.hpp` variant, which moves the scale-factor stream through cp.async with `cpasync_barrier_arrive` when the narrow, strided payload does not justify a TMA descriptor. Scale factors are staged in shared memory (`SmemLayoutSFA/SFB` with their own `PIPE = Stages` mode) and then moved into TMEM before the MMA: the MMA warp copies smem->TMEM with `make_utccp_copy` using `SM100_UTCCP_4x32dp128bit_2cta/1cta` (UTCCP = TMEM copy engine), producing TMEM-resident `tCtSFA/tCtSFB` fragments that sit next to the accumulator in `TmemStorage`. This is a pure TMEM-allocation play: 256 KB of TMEM per CTA must hold the double-buffered FP32 accumulators plus the scale-factor fragments, and `set_tmem_offsets`/`slice_accumulator` lay them out per stage (`AccumulatorPipelineStageCount` buffers; the `IsOverlappingAccum` variant even overlaps the accumulator pipeline with the MMA loop). The tcgen05 MMA itself is then one instruction stream: `tiled_mma` with runtime `a_format_/b_format_` (e4m3/e5m2) set from `idesc_`, `UMMA::ScaleOut::Zero/One` per K-block, reading A/B smem descriptors plus the TMEM scale factors  - the FP8 precision (tensor_core_precision_tuning) is what makes the extra scale-factor plumbing pay off, roughly doubling FP16 tensor throughput on Blackwell.

CUTLASS's reference is `include/cutlass/gemm/collective/sm100_blockscaled_mma_warpspecialized.hpp` (`MainloopSm100TmaUmmaWarpSpecializedBlockScaled`), with scale-factor streams and `SmemLayoutSFA/SFB`.

## Applicable Scenarios
- the target is sm_100a or sm_101a
- block-scaled FP8 operands with per-block scale factors
- TMA and the tcgen05 mainloop are available
- the problem is large enough to amortize TMEM allocation and scale-factor loads

## Code Example
```cuda
// sm_100a block-scaled FP8 GEMM, 128x128x64 tile, Stages = 4, SFVecSize = 32
// Four streams: A(fp8), B(fp8), SFA(u16), SFB(u16)  - per-stage, one mbarrier
// Warp roles: Sched / MainloopLoad / MMA / EpilogueLoad / Epilogue
// [tensor_core_precision_tuning] e4m3 inputs, fp32 accumulation

__shared__ alignas(128) uint8_t sA[STAGES][BLK_M][BLK_K];   // fp8
__shared__ alignas(128) uint8_t sB[STAGES][BLK_N][BLK_K];
__shared__ alignas(128) uint16_t sSFA[STAGES][BLK_M*BLK_K/SF];   // scale A
__shared__ alignas(128) uint16_t sSFB[STAGES][BLK_N*BLK_K/SF];   // scale B
mbarrier bar[STAGES];

// ---------------- PRODUCER (elected lane) ----------------------------------------
void producer_loop() {         // [tma_async_copy]
  int pipe = 0;
  while (k_tiles--) {
    producer_acquire(pipe);
    mbarrier* bar = producer_get_barrier(pipe);
    if (elect_one_sync()) {
      tma_a.copy_async(sA[pipe],   gA   + k*BLK_K, bar, mcast_a);
      tma_b.copy_async(sB[pipe],   gB   + k*BLK_K, bar, mcast_b);
      tma_sfa.copy_async(sSFA[pipe], gSFA + k*SF_K, bar, mcast_sfa);
      tma_sfb.copy_async(sSFB[pipe], gSFB + k*SF_K, bar, mcast_sfb);
    }
    pipe = (pipe + 1) % STAGES;
  }
  // narrow/strided scale stream may instead use cp.async + cpasync_barrier_arrive
  // (sibling sm100_blockscaled_mma_mixed_tma_cpasync_warpspecialized.hpp) [cp_async_pipelining]
}

// ---------------- MMA WARP ---------------------------------------------------------
void mma_loop() {
  // TMEM layout: 2 accumulator buffers + SFA/SFB fragments      [tmem_allocation_tuning]
  tmem_t acc[2]  = tmem_alloc(ACC_STAGES=2);
  tmem_t tSFA, tSFB = tmem_alloc_scale(1);   // scale-factor TMEM fragments

  for (int k = 0; k < K_TILES; ++k) {
    int st = k % STAGES;
    pipeline.consumer_wait(st);              // [mbarrier_pipeline_synchronization]
    accumulator_pipeline.producer_acquire(acc_pipe);   // TMEM buffer empty

    // move scale factors smem -> TMEM with UTCCP before the MMAs
    utccp_copy(tSFA, sSFA[st]);              // SM100_UTCCP_4x32dp128bit
    utccp_copy(tSFB, sSFB[st]);

    tcgen05_mma_begin(acc[acc_pipe], sA_desc[st], sB_desc[st], tSFB, scale_d = ZERO);
    for (int kb = 1; kb < BLK_K/MMA_K; ++kb) {       // [tcgen05_blackwell]
      tcgen05_mma_begin(acc[acc_pipe], sA_desc[st], sB_desc[st], tSFB, kb, ONE);
    }
    tcgen05_mma_commit();                    // reads scale factors from TMEM
    pipeline.consumer_release(st);
    acc_pipe ^= 1;
  }
  tcgen05_mma_wait();
}
```

## References
- CUTLASS `include/cutlass/gemm/collective/sm100_blockscaled_mma_warpspecialized.hpp` (CollectiveMma for `MainloopSm100TmaUmmaWarpSpecializedBlockScaled<Stages, SchedulerPipelineStageCount, AccumulatorPipelineStageCount, ...>`; four TMA streams A/B/SFA/SFB under one `PipelineTmaUmmaAsync<Stages>` barrier, `SmemLayoutSFA/SFB` with `PIPE = Stages`, `make_utccp_copy(SM100_UTCCP_4x32dp128bit_2cta/1cta)` smem->TMEM, TMEM `tCtSFA/tCtSFB` fragments, `UMMA::ScaleOut`, runtime `a_format_/b_format_`)
- CUTLASS `include/cutlass/gemm/collective/sm100_blockscaled_mma_mixed_tma_cpasync_warpspecialized.hpp` (cp.async scale-factor stream variant)
- Member strategy docs: strategies/tma_async_copy.md, strategies/cp_async_pipelining.md, strategies/warp_specialization.md, strategies/tcgen05_blackwell.md, strategies/tmem_allocation_tuning.md, strategies/tensor_core_precision_tuning.md
- Member strategy docs: strategies/tma_async_copy.md, strategies/cp_async_pipelining.md, strategies/warp_specialization.md, strategies/tcgen05_blackwell.md, strategies/tmem_allocation_tuning.md, strategies/tensor_core_precision_tuning.md
