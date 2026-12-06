# sm90_gemm_tma_warpspecialized

## Overview
- Members (in application order): tma_async_copy -> async_pipeline_sync_reduction -> warp_specialization -> wgmma_async -> register_blocking -> tma_swizzle_bank_conflicts
- Target architecture: sm_90a
- Bottleneck type: compute throughput (Hopper warp-specialized TMA GEMM mainloop)

## Principle
This is the Hopper mainline GEMM: the CTA is split into producer and consumer warp groups, and the two communicate only through mbarrier phase transitions, never `__syncthreads`. At kernel level there is one load warpgroup and the block is sized as `size(TiledMma) + 128` threads, so a 128x128x64 tile uses 8 warps: warpgroup 0 is the producer (warp 0 also handles epilogue loads, warps 1-3 idle on the load path) and warpgroup 1 is the consumer. Only one elected lane issues both TMA loads for A and B per stage, each against the same per-stage mbarrier (`producer_acquire` -> get barrier -> `tma_load` with the multicast mask), so a single phase flip signals that both operands of stage `k` are fully in shared memory. The smem layouts are rank-3 `(BLK_M, BLK_K, PIPE)`/`(BLK_N, BLK_K, PIPE)` with `PIPE = Stages` (Stages >= 2), and the swizzle pattern is baked into the smem layout atom that TMA writes directly, so the consumer's GMMA reads are bank-conflict-free with zero software overhead (`tma_swizzle_bank_conflicts`). The consumer warpgroup computes with `wgmma.mma_async`: A/B are smem descriptors, each `wgmma` call issues a warpgroup-level MMA, and the arrive/commit operations group all K-blocks of one stage into one GMMA batch. With one MMA batch in flight the consumer releases the just-consumed stage right after the wait, so the producer can refill it while one MMA batch is still in flight  - the pipeline depth (Stages) and the in-flight-MMA count (1) jointly bound how many stages stay live.

## Applicable Scenarios
- the target is sm_90a
- TMA multicast and swizzled tiles are available
- producer and consumer warpgroups can be dedicated
- a deep multi-stage pipeline fits in shared memory

## Code Example
```cuda
// Pseudocode: helper calls and tile sizes are placeholders; see the PTX ISA.
// sm_90a GEMM, 128x128x64 CTA tile (8 warps: 4 producer / 4 consumer), Stages = 4
// Producer warps (warpgroup 0)                                        [warp_specialization]
// Consumer warps (warpgroup 1) run wgmma

__shared__ alignas(128) float sA[STAGES][BLK_M][BLK_K];  // TMA writes, swizzled layout
__shared__ alignas(128) float sB[STAGES][BLK_N][BLK_K];  // TMA writes, swizzled layout
mbarrier bar[STAGES];                                    // one barrier per pipeline stage

// ---------------- PRODUCER (warp 0, single elected lane) ---------------------
void producer_tma_loop() {
  int pipe = 0;
  TMA tma_a(descA), tma_b(descB);          // descriptors with swizzle + multicast masks
  for (int k = 0; k < K_TILES; ++k) {
    mbarrier_arrive_expect_tx(bar[pipe], 1, tma_bytes_a + tma_bytes_b);  // TMA tx count
    tma_a.copy_async(sA[pipe], gA + k*BLK_K, bar[pipe]);                 // [tma_async_copy]
    tma_b.copy_async(sB[pipe], gB + k*BLK_K, bar[pipe]);
    pipe = (pipe + 1) % STAGES;
    mbarrier_try_wait(bar[pipe], phase(pipe));  // wait until consumer released this stage
  }
}

// ---------------- CONSUMER (warpgroup 1) ---------------------------------------
void consumer_wgmma_loop() {
  uint64_t phase = 0;
  float acc[128/32][128/8];                // register tile per thread    [register_blocking]
  for (int k = 0; k < K_TILES; ++k) {
    // [async_pipeline_sync_reduction] wait for A and B of stage k
    mbarrier_wait(bar[k % STAGES], phase);   // phase flips when TMA tx count reaches 0

    wgmma_desc descA = smem_desc(sA[k % STAGES]);   // A/B read from smem descriptors
    wgmma_desc descB = smem_desc(sB[k % STAGES]);
    warpgroup_fence();
    wgmma_arrive();                                 // begin async batch
    for (int kb = 0; kb < BLK_K / MMA_K; ++kb) {    // 4 x wgmma 64x64x16
      wgmma_mma_async(acc, descA, descB, kb, scale_d = (kb == 0) ? ZERO : ONE);
    }
    wgmma_commit();                                 // [wgmma_async]
    wgmma_wait(1);                                  // at most 1 batch in flight
    mbarrier_arrive(bar[k % STAGES]);               // release stage back to producer
    phase++;
  }
}
```

## References
- CUTLASS `include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp` (CollectiveMma for `MainloopSm90TmaGmmaWarpSpecialized<Stages, ClusterShape, KernelSchedule>`; `PipelineTmaAsync<Stages>`, `NumProducerThreadEvents = 1`, `K_PIPE_MMAS = 1`, `warpgroup_arrive/commit_batch/wait`, smem rank-3 `PIPE = Stages`)
- CUTLASS `include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized.hpp` (`NumLoadWarpGroups = 1`, `MaxThreadsPerBlock = size(TiledMma) + NumThreadsPerWarpGroup`, `WarpGroupRole {Producer, Consumer}`)
- Member strategy docs: strategies/tma_async_copy.md, strategies/async_pipeline_sync_reduction.md, strategies/warp_specialization.md, strategies/wgmma_async.md, strategies/register_blocking.md, strategies/tma_swizzle_bank_conflicts.md
