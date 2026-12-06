# sm90_gemm_cpasync_warpspecialized

## Overview
- Members (in application order): cp_async_pipelining -> async_pipeline_sync_reduction -> warp_specialization -> wgmma_async
- Target architecture: sm_90a
- Bottleneck type: compute throughput (Hopper GEMM with a cp.async producer and a warp-specialized wgmma consumer)

## Principle
This is the cp.async variant of the Hopper warp-specialized GEMM, used when TMA is not applicable (small tiles, unaligned strides, or a fallback path). The producer warpgroup issues `cp.async` (with per-tile predicates for M/N/K residue) from global memory into the rank-3 smem stages `(BLK_M, BLK_K, PIPE)`/`(BLK_N, BLK_K, PIPE)` with `PIPE = Stages` (`Stages >= 2`), and hands each stage over by arming an mbarrier to count cp.async completions, so it flips exactly when the stage's bytes land. The pipeline uses mbarrier phase tracking (not the `__syncthreads`-based flow), so producer and consumer progress independently. The consumer warpgroup runs wgmma, but with an asymmetric operand path: the A operand is loaded from smem into registers; a register-level double buffer prefetches the next K-block into A fragments while the current one is consumed. The B operand is first transposed in shared memory into the layout wgmma's smem descriptor expects, because raw cp.async does not transpose, unlike TMA. MMAs are issued per warpgroup with `warpgroup_arrive`/`warpgroup_commit_batch` and `warpgroup_wait<2>` keeps two batches in flight while the consumer wait on the mbarrier gates each new stage.

## Applicable Scenarios
- the target is sm_90a and TMA is not used for the A operand
- a warp-specialized producer/consumer pipeline is possible
- wgmma is available and the shared-memory operands fit
- K is large enough to amortize pipeline fill

## Code Example
```cuda
// sm_90a cp.async warp-specialized GEMM. 128x128x64 tile, Stages = 3
// Producer warps (wg 0): cp.async gmem -> smem, mbarrier commit
// Consumer warps (wg 1): ldmatrix A -> regs, transpose B in smem, wgmma

__shared__ float sA[STAGES][BLK_M][BLK_K];   // A in native layout, read via ldmatrix
__shared__ float sB[STAGES][BLK_N][BLK_K];   // B transposed in-place for GMMA
__shared__ float gmma_sB[STAGES][BLK_N][BLK_K];
mbarrier bar[STAGES];    // data ready
mbarrier empty[STAGES];  // stage free (pre-armed before the loop)

// ---------------- PRODUCER ----------------------------------------------------
void producer_cpasync_loop() {
  int pipe = 0;
  for (int k = 0; k < K_TILES; ++k) {
    mbarrier_wait(empty[pipe], phase(pipe));                // stage free
    mbarrier_arrive_expect_tx(bar[pipe], 128, tx_bytes);   // 128 threads issue cp.async
    cp_async_copy(sA[pipe], gA + k*BLK_K);                 // 16B per thread, predicated
    cp_async_copy(sB[pipe], gB + k*BLK_K);                 // [cp_async_pipelining]
    cp_async_commit_group();
    // the completion of the cp.async groups supplies bar[pipe]'s tx bytes
    pipe = (pipe + 1) % STAGES;
  }
}

// ---------------- CONSUMER ----------------------------------------------------
void consumer_wgmma_loop() {
  float rA[K_BLOCKS][...];                 // A fragments in registers
  float acc[M][N];
  for (int k = 0; k < K_TILES; ++k) {
    int st = k % STAGES;
    mbarrier_wait(bar[st], phase(st));     // [async_pipeline_sync_reduction]

    for (int kb = 0; kb < K_BLOCKS; ++kb) {
      ldmatrix(rA[(kb+1) % K_BLOCKS], sA[st], (kb+1) % K_BLOCKS);  // prefetch A
      transpose(sB[st] -> gmma_sB[st], kb);               // smem->smem transpose of B
      warpgroup_arrive();
      wgmma_mma_async(acc, reg_frag(rA[kb]), smem_desc(gmma_sB[st]), kb, scale);
      warpgroup_commit_batch();
    }
    warpgroup_wait(2);                     // [wgmma_async] keep 2 batches in flight
    mbarrier_arrive(empty[st]);            // release stage to producer
    phase(st)++;
  }
}
```

## References
- CUTLASS `include/cutlass/gemm/collective/sm90_mma_multistage_gmma_rs_warpspecialized.hpp` (CollectiveMma for `MainloopSm90CpAsyncGmmaRmemAWarpSpecialized<Stages, ClusterShape, KernelSchedule>`; `PipelineAsync<Stages>`, `cpasync_barrier_arrive`, smem->rmem A copy atoms, in-smem B transpose, `warpgroup_wait<2>`)
- Member strategy docs: strategies/cp_async_pipelining.md, strategies/async_pipeline_sync_reduction.md, strategies/warp_specialization.md, strategies/wgmma_async.md
