# sm90_gemm_mixed_input

## Overview
- Members (in application order): tma_async_copy -> async_pipeline_sync_reduction -> warp_specialization -> wgmma_async -> tensor_core_precision_tuning
- Target architecture: sm_90a
- Bottleneck type: compute throughput (Hopper GEMM with mixed input dtypes; dequantization must overlap MMA)

## Principle
This is the Hopper mainline with A and B in different precisions (e.g. FP8 x BF16, FP8 x FP16, or TF32 x BF16), each operand having its own TMA descriptor sized for its own element width. The single elected producer lane issues the A-load and the B-load against the same per-stage mbarrier, so the two streams of different widths still complete as one synchronization event; optional scale/zero tensors for FP8 blockwise scaling are loaded into the same stage. On the consumer side the operand asymmetry is handled in registers: the mixed-precision A path copies A smem -> registers with a per-K-block prefetch of block `kb+2` while block `kb` is being consumed, and converts/dequantizes it in registers before the wgmma, while B is read directly through its smem descriptor. At least four K-blocks must remain in flight per stage (a 64-element K-tile with an m64n64k16 wgmma gives four), and an outstanding-batch bound of at most seven keeps the released stage refillable by TMA. Because the wide operand (say FP16/BF16) and narrow operand (FP8) consume different bytes per tile, the TMA transaction bytes and the mbarrier `expect_tx` count are computed per operand, which keeps the stage budget matched to the slower stream.

Three constraints from the reference implementation are load-bearing:
`MainloopSm90TmaGmmaRmemAWarpSpecializedMixedInput<Stages, ClusterShape, KernelSchedule>`
with `PipelineTmaAsync<Stages>` and `NumProducerThreadEvents = 1` (one elected producer lane
per stage); a static assert requiring `K_BLOCK_MAX >= 4` ("Consider increasing TileShapeK"),
i.e. with a 64-element K-tile and m64n64k16 wgmma there must be 4 in-flight MMA sub-tiles per
stage; and `warpgroup_wait<min(K_BLOCK_MAX-1, 7)>` bounding the outstanding batches so the
released stage stays refillable by TMA. Violating any of the three compiles but under- or
over-synchronizes the stage.

## Applicable Scenarios
- the target is sm_90a and A/B have different precisions
- dequantization can be fused into the mainloop
- TMA descriptors support the operand layouts
- the tolerance permits on-the-fly conversion

## Code Example

```cuda
// sm_90a mixed-input GEMM: A in fp8 (e4m3), B in bf16, CTA 128x128x64, Stages = 4
//   Producer warp: TMA for A (narrow) and B (wide) under one barrier per stage
//   Consumer warps: A -> registers + dequant, B via smem descriptor, wgmma
__shared__ alignas(128) uint8_t sA[STAGES][BLK_M][BLK_K];   // fp8, swizzled
__shared__ alignas(128) bf16 sB[STAGES][BLK_N][BLK_K];      // bf16, swizzled

// two barrier sets; see sm90_gemm_tma_warpspecialized for the protocol proof
mbarrier full_bar[STAGES];    // init count = 1 (single elected producer lane)
mbarrier empty_bar[STAGES];   // init count = CONSUMER_THREADS

// ---------------- PRODUCER ----------------------------------------------------
void producer_loop() {
    for (int k = 0; k < K_TILES; ++k) {
        int s = k % STAGES, r = k / STAGES;

        if (r >= 1) {   // blocking acquire BEFORE expect_tx
            unsigned par = (r - 1) & 1;
            while (!mbarrier_try_wait(empty_bar[s], par)) { }
        }
        mbarrier_arrive_expect_tx(full_bar[s], 1, txA + txB);   // both loads under one barrier
        tma_a.copy_async(sA[s], gA + k*BLK_K, full_bar[s]);     // [tma_async_copy]
        tma_b.copy_async(sB[s], gB + k*BLK_K, full_bar[s]);     // separate descriptor/width
    }
}

// ---------------- CONSUMER ----------------------------------------------------
void consumer_loop() {
    fp8  rA_raw[K_BLOCK_MAX][...];   // A staged in registers (RmemA path)
    bf16 rA_mma[K_BLOCK_MAX][...];   // converted fragment [tensor_core_precision_tuning]
    float acc[M][N];

    for (int k = 0; k < K_TILES; ++k) {
        int st = k % STAGES;
        unsigned par = (k / STAGES) & 1;   // per-barrier parity
        while (!mbarrier_try_wait(full_bar[st], par)) { }   // [mbarrier_pipeline_synchronization]

        // PROLOGUE: rA_mma[0] is consumed at kb=0 but the in-loop dequantize
        // only fills index (kb+1) — without this prologue the first wgmma reads an
        // UNINITIALIZED register fragment.
        ldmatrix(rA_raw[0], sA[st], 0);
        ldmatrix(rA_raw[1], sA[st], 1);
        dequantize(rA_raw[0] -> rA_mma[0]);

        // prefetch A blocks into registers, dequantize the next block
        for (int kb = 0; kb < K_BLOCK_MAX; ++kb) {
            ldmatrix(rA_raw[(kb+2) % K_BLOCK_MAX], sA[st], (kb+2) % K_BLOCK_MAX);
            dequantize(rA_raw[(kb+1) % K_BLOCK_MAX] -> rA_mma[(kb+1) % K_BLOCK_MAX]);

            warpgroup_arrive();
            wgmma_mma_async(acc, reg_frag(rA_mma[kb]), smem_desc(sB[st]), kb, scale);
            warpgroup_commit_batch();
        }
        warpgroup_wait(min(K_BLOCK_MAX - 1, 7));   // [wgmma_async]

        // Release the PREVIOUS tile's stage: the in-flight batches still read the
        // CURRENT stage's sB descriptors.
        if (k > 0) mbarrier_arrive(empty_bar[(k - 1) % STAGES]);
    }
    warpgroup_wait(0);
    mbarrier_arrive(empty_bar[(K_TILES - 1) % STAGES]);
}
```

## References
- CUTLASS `include/cutlass/gemm/collective/sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp` (CollectiveMma for `MainloopSm90TmaGmmaRmemAWarpSpecializedMixedInput<Stages, ClusterShape, KernelSchedule>`; per-operand TMA descriptors under one `PipelineTmaAsync<Stages>` barrier, smem->rmem A copy + `dequantize_A_kblock`, `K_BLOCK_MAX >= 4` assert, `warpgroup_wait<min(K_BLOCK_MAX-1,7)>`)
- Member strategy docs: strategies/tma_async_copy.md, strategies/async_pipeline_sync_reduction.md, strategies/warp_specialization.md, strategies/wgmma_async.md, strategies/tensor_core_precision_tuning.md
