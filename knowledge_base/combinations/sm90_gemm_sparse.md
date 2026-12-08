# sm90_gemm_sparse

## Overview
- Members (in application order): compression_techniques -> tma_async_copy -> async_pipeline_sync_reduction -> warp_specialization -> wgmma_async
- Target architecture: sm_90a
- Applicable SM: sm_90a
- Bottleneck type: compute throughput (Hopper sparse GEMM; metadata and three TMA streams must stay in lockstep)

## Principle
This combines 2:4 structured sparsity with the Hopper warp-specialized TMA pipeline: the dense A matrix is replaced by a compressed A plus a metadata (E) tensor, and the hardware sparse tensor core does the rest. The configuration fixes the compression: the sparsity selector is 2 (2:4), metadata is 4 bits per 4-element chunk (2 bits/element for FP16/BF16, 4 bits for TF32), so a K-tile of A shrinks to half its dense bytes and E is 1/8 of dense A. The producer lane issues three TMA loads per stage  - A, E, and B  - all against the same per-stage mbarrier (one producer thread event), with multicast masks applied to A/E along one cluster axis and B along the other; the E tensor uses its own TMA descriptor because its stride/layout differs from A. The consumer warpgroup first copies the stage's metadata smem -> registers and then issues the sparse wgmma with the metadata zipped to the A descriptor: each 64x64x16 wgmma sub-tile carries the 2:4 selection bits so the tensor core skips the zero columns of A. Sync follows the standard Hopper pattern (phase-tracking consumer waits, warpgroup arrive/commit), but the sparse mainloop drains fully (K_PIPE_MMAS = 0) before releasing the stage: with even one batch in flight the producer could overwrite A/E/B smem that the in-flight sparse wgmma still reads via descriptors. The effective win is bandwidth + math: half the A bytes move (`compression_techniques`) and the tensor core does half the MACs, while the pipeline structure stays identical to the dense mainline.

## Applicable Scenarios
- the target is sm_90a and the operands are 2:4 structured sparse
- sparse metadata is available in the required layout
- TMA can stream A, E, and B concurrently
- the problem size amortizes the sparse pipeline overhead

## Code Example

```cuda
// sm_90a 2:4 sparse GEMM, A compressed (dense*0.5 + E metadata), CTA 128x128x64, Stages = 4
// compression_techniques: A stored as (dense_sparse, metadata E) [A = half the bytes, E = 1/8]
__shared__ alignas(128) half sA[STAGES][BLK_M][BLK_K/2];   // 2:4 compressed A
__shared__ alignas(128) u8   sE[STAGES][BLK_M][BLK_K/8];   // 4-bit metadata chunks
__shared__ alignas(128) half sB[STAGES][BLK_N][BLK_K];

// two barrier sets; protocol identical to sm90_gemm_tma_warpspecialized
mbarrier full_bar[STAGES];    // init count = 1 (single elected producer lane)
mbarrier empty_bar[STAGES];   // init count = CONSUMER_THREADS

// ---------------- PRODUCER (elected lane) --------------------------------------
void producer_loop() {
    for (int k = 0; k < K_TILES; ++k) {
        int s = k % STAGES, r = k / STAGES;

        if (r >= 1) {   // blocking acquire BEFORE expect_tx
            unsigned par = (r - 1) & 1;
            while (!mbarrier_try_wait(empty_bar[s], par)) { }
        }
        mbarrier_arrive_expect_tx(full_bar[s], 1, txA + txE + txB);
        tma_a.copy_async(sA[s], gSparse + k*BLK_K, full_bar[s]);   // [tma_async_copy]
        tma_e.copy_async(sE[s], gE + k*BLK_K, full_bar[s]);        // metadata stream
        tma_b.copy_async(sB[s], gB + k*BLK_K, full_bar[s]);
    }
}

// ---------------- CONSUMER (warpgroup) -----------------------------------------
void consumer_loop() {
    float acc[M][N];
    u8 rE[K_BLOCK_MAX][...];   // metadata fragment per K-block

    for (int k = 0; k < K_TILES; ++k) {
        int st = k % STAGES;
        unsigned par = (k / STAGES) & 1;   // per-barrier parity
        while (!mbarrier_try_wait(full_bar[st], par)) { }   // [mbarrier_pipeline_synchronization]

        ld_metadata(rE, sE[st]);   // E smem -> registers for this stage

        warpgroup_arrive();
        for (int kb = 0; kb < BLK_K/MMA_K; ++kb) {
            // sparse wgmma: A descriptor + E selection bits [wgmma_async]
            wgmma_sparse_mma_async(acc, smem_desc(sA[st]), rE[kb], smem_desc(sB[st]), kb, scale);
        }
        warpgroup_commit_batch();

        // The sparse mainloop drains fully (K_PIPE_MMAS = 0) before releasing:
        // releasing with even 1 batch in flight lets the producer overwrite A/E/B
        // smem that the in-flight sparse wgmma still reads via descriptors.
        warpgroup_wait(0);
        mbarrier_arrive(empty_bar[st]);
    }
}
```

## References
- CUTLASS `include/cutlass/gemm/collective/sm90_sparse_mma_tma_gmma_ss_warpspecialized.hpp` (CollectiveMma for `MainloopSm90TmaGmmaWarpSpecializedSparse<Stages, ClusterShape, KernelSchedule>`; 3 TMA streams A/E/B under one `PipelineTmaAsync<Stages>` barrier, `make_zip_tensor(tCrA, tErE)` sparse wgmma, `K_PIPE_MMAS` gating)
- CUTLASS `include/cutlass/gemm/collective/builders/sm90_sparse_config.inl` (`ElementASparsity == 2`, 4-bit metadata per chunk, 2 bits/element FP16/BF16, 4 bits TF32)
- Member strategy docs: strategies/compression_techniques.md, strategies/tma_async_copy.md, strategies/async_pipeline_sync_reduction.md, strategies/warp_specialization.md, strategies/wgmma_async.md
