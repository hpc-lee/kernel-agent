# sm100_gemm_blockscaled_fp8

## Overview
- Members (in application order): tma_async_copy -> cp_async_pipelining -> warp_specialization -> tcgen05_blackwell -> tmem_allocation_tuning -> tensor_core_precision_tuning
- Target architecture: sm_100a, sm_103a, sm_110a
- Bottleneck type: compute throughput (Blackwell block-scaled FP8 GEMM; tensor cores and TMEM must be fed continuously)

## Principle
Block-scaled FP8 GEMM (per-tile scale factors, e.g. `fp8 with SFVecSize=32` blocks) adds two narrow auxiliary streams to the Blackwell mainline: the scale factors SFA/SFB. The producer lane issues four TMA loads per stage  - A, B, SFA and SFB (u16)  - all against the single per-stage mbarrier, so one phase flip makes the full operand set of stage k visible; the auxiliary streams are where `cp_async_pipelining` still applies when the narrow, strided payload does not justify a TMA descriptor, with the scale-factor stream moved through cp.async and an mbarrier counting cp.async completions. Scale factors are staged in shared memory (each with its own `PIPE = Stages` mode) and then moved into TMEM before the MMA: the MMA warp copies smem->TMEM with the UTCCP (TMEM copy engine), producing TMEM-resident SFA/SFB fragments that sit next to the accumulator. This is a pure TMEM-allocation play: 256 KB of TMEM per CTA must hold the double-buffered FP32 accumulators plus the scale-factor fragments, and the per-stage offsets lay them out (an overlapping-accumulator variant can even overlap the accumulator pipeline with the MMA loop). The tcgen05 MMA itself is then one instruction stream: a tiled MMA with runtime e4m3/e5m2 formats set from the instruction descriptor, per-K-block scale-out zero/one, reading A/B smem descriptors plus the TMEM scale factors  - the FP8 precision (`tensor_core_precision_tuning`) is what makes the extra scale-factor plumbing pay off, roughly doubling FP16 tensor throughput on Blackwell.

Two encoding facts decide whether this works at all: the scale factors are ue8m0 (8-bit
each) and the TMA descriptor carries them as `internal_type=Int16` — TWO 8-bit factors
packed per 16-bit unit — so the smem staging views SF tiles as u16. The smem->TMEM move
uses `make_utccp_copy` with `SM100_UTCCP_4x32dp128bit_2cta` (1cta variant for single-CTA
mode), producing the TMEM-resident `tCtSFA/tCtSFB` fragments. Getting the packing wrong
reads plausible-but-wrong scales and fails only on the accuracy check, not on a fault.

## Applicable Scenarios
- the target is sm_100a, sm_101a, or sm_103a
- block-scaled FP8 operands with per-block scale factors
- TMA and the tcgen05 mainloop are available
- the problem is large enough to amortize TMEM allocation and scale-factor loads

## Code Example

```cuda
// sm_100a block-scaled FP8 GEMM, 128x128x64 tile, Stages = 4, SFVecSize = 32
// Four streams: A(fp8), B(fp8), SFA(u16), SFB(u16) - per-stage, one mbarrier
// Warp roles: Sched / MainloopLoad / MMA / EpilogueLoad / Epilogue
// [tensor_core_precision_tuning] e4m3 inputs, fp32 accumulation
__shared__ alignas(128) uint8_t  sA[STAGES][BLK_M][BLK_K];         // fp8
__shared__ alignas(128) uint8_t  sB[STAGES][BLK_N][BLK_K];
__shared__ alignas(128) uint16_t sSFA[STAGES][BLK_M*BLK_K/SF];     // scale A
__shared__ alignas(128) uint16_t sSFB[STAGES][BLK_N*BLK_K/SF];     // scale B
mbarrier bar[STAGES];

// ---------------- PRODUCER (elected lane) ----------------------------------------
void producer_loop() {   // [tma_async_copy]
    int pipe = 0;
    while (k_tiles--) {
        producer_acquire(pipe);
        mbarrier* bar = producer_get_barrier(pipe);
        if (elect_one_sync()) {
            tma_a.copy_async(sA[pipe], gA + k*BLK_K, bar, mcast_a);
            tma_b.copy_async(sB[pipe], gB + k*BLK_K, bar, mcast_b);
            tma_sfa.copy_async(sSFA[pipe], gSFA + k*SF_K, bar, mcast_sfa);
            tma_sfb.copy_async(sSFB[pipe], gSFB + k*SF_K, bar, mcast_sfb);
        }
        pipe = (pipe + 1) % STAGES;
    }
    // narrow/strided scale stream may instead use cp.async + cpasync_barrier_arrive
    // (see the sm100_gemm_mixed_tma_cpasync combination) [cp_async_pipelining]
}

// ---------------- MMA WARP ---------------------------------------------------------
void mma_loop() {
    // TMEM layout: 2 accumulator buffers + SFA/SFB fragments [tmem_allocation_tuning]
    tmem_t acc[2] = tmem_alloc(ACC_STAGES=2);
    tmem_t tSFA, tSFB = tmem_alloc_scale(1);   // scale-factor TMEM fragments

    for (int k = 0; k < K_TILES; ++k) {
        int st = k % STAGES;
        pipeline.consumer_wait(st);                        // [mbarrier_pipeline_synchronization]
        accumulator_pipeline.producer_acquire(acc_pipe);   // TMEM buffer empty

        // move scale factors smem -> TMEM with UTCCP before the MMAs
        utccp_copy(tSFA, sSFA[st]);   // SM100_UTCCP_4x32dp128bit
        utccp_copy(tSFB, sSFB[st]);

        // block-scaled UMMA needs BOTH scale-factor fragments: dropping tSFA
        // means the A matrix is never descaled -> wrong numerics.
        tcgen05_mma_begin(acc[acc_pipe], sA_desc[st], sB_desc[st], tSFA, tSFB, scale_d = ZERO);
        for (int kb = 1; kb < BLK_K/MMA_K; ++kb) {   // [tcgen05_blackwell]
            tcgen05_mma_begin(acc[acc_pipe], sA_desc[st], sB_desc[st], tSFA, tSFB, kb, ONE);
        }
        tcgen05_mma_commit();   // reads scale factors from TMEM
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
