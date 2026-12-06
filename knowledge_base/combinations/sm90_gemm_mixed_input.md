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
```cuda
// sm_90a mixed-input GEMM: A in fp8 (e4m3), B in bf16, CTA 128x128x64, Stages = 4
// Producer warp: TMA for A (narrow) and B (wide) under one barrier per stage
// Consumer warps: A -> registers + dequant, B via smem descriptor, wgmma

__shared__ alignas(128) uint8_t sA[STAGES][BLK_M][BLK_K];  // fp8, swizzled
__shared__ alignas(128) bf16    sB[STAGES][BLK_N][BLK_K];  // bf16, swizzled
mbarrier bar[STAGES];    // data ready
mbarrier empty[STAGES];  // stage free (pre-armed before the loop)

// ---------------- PRODUCER ----------------------------------------------------
void producer_loop() {
  int pipe = 0;
  for (int k = 0; k < K_TILES; ++k) {
    mbarrier_wait(empty[pipe], phase(pipe));               // stage free
    mbarrier_arrive_expect_tx(bar[pipe], 1, txA + txB);    // both loads under one barrier
    tma_a.copy_async(sA[pipe], gA + k*BLK_K, bar[pipe]);   // [tma_async_copy]
    tma_b.copy_async(sB[pipe], gB + k*BLK_K, bar[pipe]);   // separate descriptor/width
    pipe = (pipe + 1) % STAGES;
  }
}

// ---------------- CONSUMER ----------------------------------------------------
void consumer_loop() {
  fp8 rA_raw[K_BLOCKS][...];           // A staged in registers
  bf16 rA_mma[K_BLOCKS][...];          // converted fragment        [tensor_core_precision_tuning]
  float acc[M][N];
  for (int k = 0; k < K_TILES; ++k) {
    int st = k % STAGES;
    mbarrier_wait(bar[st], phase(st)); // [async_pipeline_sync_reduction]

    // prefetch A blocks into registers, dequantize the next block
    for (int kb = 0; kb < K_BLOCKS; ++kb) {
      ldmatrix(rA_raw[(kb+2) % K_BLOCKS], sA[st], (kb+2) % K_BLOCKS);
      dequantize(rA_raw[(kb+1) % K_BLOCKS] -> rA_mma[(kb+1) % K_BLOCKS]);
      warpgroup_arrive();
      wgmma_mma_async(acc, reg_frag(rA_mma[kb]), smem_desc(sB[st]), kb, scale);
      warpgroup_commit_batch();
    }
    warpgroup_wait(min(K_BLOCKS - 1, 7));      // [wgmma_async]
    mbarrier_arrive(empty[st]);                // release the stage
    phase(st)++;
  }
}
```

## References
- CUTLASS `include/cutlass/gemm/collective/sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp` (CollectiveMma for `MainloopSm90TmaGmmaRmemAWarpSpecializedMixedInput<Stages, ClusterShape, KernelSchedule>`; per-operand TMA descriptors under one `PipelineTmaAsync<Stages>` barrier, smem->rmem A copy + `dequantize_A_kblock`, `K_BLOCK_MAX >= 4` assert, `warpgroup_wait<min(K_BLOCK_MAX-1,7)>`)
- Member strategy docs: strategies/tma_async_copy.md, strategies/async_pipeline_sync_reduction.md, strategies/warp_specialization.md, strategies/wgmma_async.md, strategies/tensor_core_precision_tuning.md
