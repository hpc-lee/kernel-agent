# sm100_gemm_tcgen05_mainline

## Overview
- Members (in application order): tma_async_copy -> async_pipeline_sync_reduction -> warp_specialization -> tcgen05_blackwell -> tmem_allocation_tuning -> register_blocking
- Target architecture: sm_100*, sm_103*, sm_110*
- Bottleneck type: compute throughput (Blackwell tcgen05 mainloop; TMEM and tensor-core scheduling limit throughput)

## Principle
This is the Blackwell mainline GEMM: warp specialization is carried one step further than Hopper, with five explicit warp roles in the kernel  - scheduler, mainloop-load, MMA, epilogue-load, and epilogue. A scheduler warp fetches tiles, one elected lane of the mainloop-load warp issues the TMA loads, an MMA warp runs tcgen05, and the epilogue split into load/store warps drains TMEM. The pipeline gives the producer lane a per-stage mbarrier: it locks a stage, gets the barrier, and issues the A and B TMA copies, exactly like Hopper  - but the consumer changes fundamentally. `tcgen05.mma` is issued by a single thread of the MMA warp (not a whole warpgroup), the A/B operands are read through smem descriptors, and the accumulator fragment is TMEM-resident: accumulators live in TMEM and are cycled through a number of accumulator-pipeline stages, where the producer waits for a TMEM buffer to empty before the next tile reuses it. Because TMEM is a per-CTA resource of 512 columns x 128 rows x 32 bits = 256 KB, double-buffering accumulators (plus the shared-memory mainloop stages) is exactly the `tmem_allocation_tuning` budget: a per-stage slice selects the accumulator, and the TMEM offsets are relocated at runtime. The register-tiling role shrinks accordingly: with results in TMEM the mainloop reads A/B purely through smem descriptors  - no operand register fragments  - and register tiling now applies to the TMEM->register epilogue fragment handling. 2-SM mode pairs two CTAs per MMA through a 2-SM TMA load and an atom-thread-ID slice, with an MMA trampoline cluster barrier used for the peer CTA.

The five warp roles have fixed numeric identities in the reference kernel
(`WarpCategory {MMA=0, Sched=1, MainloopLoad=2, EpilogueLoad=3, Epilogue=4}`), and the
pipeline type is `PipelineTmaUmmaAsync<Stages, ClusterShape, AtomThrShapeMNK>` over the
collective `MainloopSm100TmaUmmaWarpSpecialized<Stages, SchedulerPipelineStageCount,
AccumulatorPipelineStageCount, ...>`. The accumulator is TMEM-resident and asserted as such
(`static_assert(is_tmem<FrgEngine>)`); `slice_accumulator(tmem_storage, stage)` selects the
per-stage slice and `set_tmem_offsets` relocates them at runtime. In 2-SM mode
(`AtomThrShapeMNK` size 2) the MMA-leader CTA signals its peer through the pipeline's
`umma_arrive_multicast_2x1SM` release path rather than a plain barrier.

## Applicable Scenarios
- the target is sm_100a, sm_101a, or sm_103a
- a GEMM or attention mainloop can use UMMA/tcgen05
- TMEM allocation and the accumulator pipeline are the limiting resources
- TMA multicast and the required cluster shapes are available

## Implementation Notes

### CuTe mapping
The call sequence is the same on every architecture; only the atom and the load primitive change. Read the row that matches the compile target - this section is not tied to one GPU.

| Target | Constructible atom (tf32 / fp16) | Load |
| --- | --- | --- |
| sm_80 / sm_86 / sm_89 | SM80_16x8x8_F32TF32TF32F32_TN / SM80_16x8x16_F32F16F16F32_TN | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread, then wait for the pipeline's remaining stages |
| sm_90a | SM90_64x128x8_F32TF32TF32_SS_TN{} / SM90_64x128x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>{} | SM90_TMA_LOAD{} — bulk tensor load with a per-stage mbarrier |
| sm_100a (CUTLASS 3.8+) | SM100_MMA_TF32_SS<float, float, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} / SM100_MMA_F16BF16_SS<half_t, half_t, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} | SM100_TMA_2SM_LOAD |
| sm_120 (CUTLASS 4.x) | SM120_16x8x32_TN<float_e2m1_t, float_e2m1_t, float>{} | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread |

- This technique itself applies only on sm_100a; the other rows show the equivalent primitive on that target, not a way to run this technique there.
- On every row: build the TiledMMA from the atom, form per-thread shared-memory views (partition_A / partition_B), size the register accumulator with partition_C, then issue the multiply-accumulate through CuTe's gemm.
- If the target has no tensor-core path at all, keep the scalar/vectorized form described above; do not force an atom onto it.
- Scope: this is the CuTe variant; the PTX description above remains authoritative for instruction semantics - do not mix the two.

## Code Example

```cuda
// sm_100a GEMM, 128x128x64 tile, Stages = 4, AccumulatorPipelineStageCount = 2
// Warp roles: Sched(w0), MainloopLoad(w1, one lane), MMA(w2), EpilogueLoad(w3), Epilogue(w4+)
//             [warp_specialization]
// --- TMEM budget: 2 accumulator buffers + double-buffered accumulation [tmem_allocation_tuning]
// 256 KB TMEM per CTA (512 cols x 128 rows x 32b); 128x128 fp32 acc = 64 KB per buffer

// ---------------- MAINLOOP LOAD warp (single elected lane) ---------------------
void producer_loop() {
    int pipe = 0;
    while (k_tiles--) {
        pipeline.producer_acquire(pipe);   // wait stage free
        mbarrier* bar = pipeline.producer_get_barrier(pipe);
        if (elect_one_sync()) {            // [tma_async_copy]
            tma_a.copy_async(sA[pipe], gA + k*BLK_K, bar, mcast_a);   // SM90_TMA_LOAD(_MULTICAST)
            tma_b.copy_async(sB[pipe], gB + k*BLK_K, bar, mcast_b);   // or SM100_TMA_2SM_LOAD (CUTLASS 3.8+)
        }
        pipe = (pipe + 1) % STAGES;
    }
}

// ---------------- MMA warp (single thread issues tcgen05) -----------------------
void mma_loop() {
    // accumulators double-buffered in TMEM
    tmem_t acc[2] = tmem_alloc(ACC_STAGES=2);   // slice per AccumulatorPipelineStageCount
    int acc_pipe = 0;

    for (int k = 0; k < K_TILES; ++k) {
        int st = k % STAGES;
        pipeline.consumer_wait(st);                        // [mbarrier_pipeline_synchronization]
        accumulator_pipeline.producer_acquire(acc_pipe);   // wait TMEM buffer empty
        tmem_t C = acc[acc_pipe];
        tcgen05_mma_begin(C, sA_desc[st], sB_desc[st], scale_d = ZERO);   // first K-block
        for (int kb = 1; kb < BLK_K/MMA_K; ++kb) {                        // [tcgen05_blackwell]
            tcgen05_mma_begin(C, sA_desc[st], sB_desc[st], kb, scale_d = ONE);
        }
        tcgen05_mma_commit();          // async MMA; C lives in TMEM
        pipeline.consumer_release(st);
        acc_pipe ^= 1;
    }
    tcgen05_mma_wait();
}
// EpilogueLoad/Epilogue warps then read C from TMEM (tcgen05.ld) and store to gmem;
// register_tiling_gemm now applies to that TMEM->register epilogue fragment handling
// (the mainloop reads A/B purely through smem descriptors — no operand register fragments).
```
