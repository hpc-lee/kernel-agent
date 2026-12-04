# sm90_gemm_tma_no_ws

## Overview
<!-- TODO: risk profile stats pending from user -->
- Members (in application order): tma_async_copy -> mbarrier_pipeline_synchronization -> wgmma_async -> multi_stage_software_pipeline
- Target architecture: sm_90a
- Bottleneck type: compute throughput (Hopper GEMM without warp specialization; TMA producer and wgmma consumer share warps)

## Principle
This is the non-warp-specialized Hopper mainloop: a single warpgroup of 128 threads (`ThreadCount = size(TiledMma)`, i.e. 4 warps for the standard 128x128x64 GMMA atom) is registered in the pipeline as `ThreadCategory::ProducerConsumer`, so the same warps issue TMA loads and then run the MMAs. The TMA loads are still issued by exactly one lane (`warp_idx == 0 && lane_predicate`, `elect_one_sync`) against per-stage mbarriers of `PipelineTmaAsync<Stages>`, but no dedicated producer warps exist; the other lanes wait at the barrier with the MMA work. The pipeline is split into two counters: `K_PIPE_MAX = Stages` bounds the TMA buffers while `K_PIPE_MMAS = PipelineAsyncMmaStages` bounds the number of GMMA batches kept in flight, with `K_PIPE_TMAS = K_PIPE_MAX - K_PIPE_MMAS` buffers always reserved for in-flight TMA loads (`sm90_mma_tma_gmma_ss.hpp` lines 309-318). The prologue fills the pipeline with `min(K_PIPE_MAX, k_tile_count)` TMA loads, then the warpgroup consumes stages in lockstep: `consumer_wait` on the phase-tracking mbarrier, `warpgroup_arrive` + `cute::gemm` (wgmma) + `warpgroup_commit_batch` per stage, then `warpgroup_wait<K_PIPE_MMAS>` before releasing the buffer. This trades the warp-specialization overlap for simplicity and occupancy: the 128-thread block footprint leaves room for more CTAs per SM, which itself hides latency across blocks instead of across producer/consumer warps.

## Applicable Scenarios
- the target is sm_90a and warp specialization is not desired
- TMA can supply tiles to a single-role warpgroup
- enough stages are available to hide TMA latency
- the register and shared-memory budget fits the non-specialized schedule

## Code Example
```cuda
// sm_90a GEMM without warp specialization: 1 warpgroup (128 threads) is
// producer AND consumer. 128x128x64 tile, Stages = 4, PipelineAsyncMmaStages = 3
#define STAGES 4
#define MMA_STAGES 3          // K_PIPE_MMAS: 3 GMMA batches in flight
                              // K_PIPE_TMAS = STAGES - MMA_STAGES = 1

__shared__ alignas(128) float sA[STAGES][BLK_M][BLK_K];
__shared__ alignas(128) float sB[STAGES][BLK_N][BLK_K];
mbarrier bar[STAGES];

// --- prologue: fill all STAGES buffers with TMA ----------------- [multi_stage_software_pipeline]
if (warp_idx == 0 && lane_id == 0) {
  for (int p = 0; p < min(STAGES, K_TILES); ++p) {
    mbarrier_arrive_expect_tx(bar[p], 1, tma_bytes);
    tma_a.copy_async(sA[p], gA + p*BLK_K, bar[p]);   // [tma_async_copy]
    tma_b.copy_async(sB[p], gB + p*BLK_K, bar[p]);
  }
}
__syncthreads();                                    // pipeline init visible to the warpgroup

// --- main loop: every thread waits, then issues wgmma --------------------------
float acc[M][N];                                    // register accumulator tile
for (int k = 0; k < K_TILES; ++k) {
  int st = k % STAGES;
  mbarrier_wait(bar[st], phase(st));                // [mbarrier_pipeline_synchronization]

  wgmma_desc dA = smem_desc(sA[st]), dB = smem_desc(sB[st]);
  warpgroup_arrive();                               // start async batch
  for (int kb = 0; kb < BLK_K/MMA_K; ++kb) {
    wgmma_mma_async(acc, dA, dB, kb, (kb == 0) ? ZERO : ONE);
  }
  warpgroup_commit_batch();                         // [wgmma_async]

  if (k + MMA_STAGES < K_TILES) {                   // keep the pipeline fed
    if (warp_idx == 0 && lane_id == 0) {
      int wp = (k + MMA_STAGES) % STAGES;
      mbarrier_arrive_expect_tx(bar[wp], 1, tma_bytes);
      tma_a.copy_async(sA[wp], gA + (k+MMA_STAGES)*BLK_K, bar[wp]);
      tma_b.copy_async(sB[wp], gB + (k+MMA_STAGES)*BLK_K, bar[wp]);
    }
  }
  warpgroup_wait(MMA_STAGES);                       // >= K_PIPE_TMAS buffers are free
}
warpgroup_wait(0);                                  // drain
```

## References
- CUTLASS `include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss.hpp` (CollectiveMma for `MainloopSm90TmaGmma<Stages, ClusterShape, PipelineAsyncMmaStages>`; `ThreadCount = size(TiledMma)`, role `ProducerConsumer`, `K_PIPE_MAX/K_PIPE_MMAS/K_PIPE_TMAS`, prologue TMA count `min(K_PIPE_MAX, k_tile_count)`, `warpgroup_wait<K_PIPE_MMAS>`)
- Member strategy docs: strategies/tma_async_copy.md, strategies/mbarrier_pipeline_synchronization.md, strategies/wgmma_async.md, strategies/multi_stage_software_pipeline.md
- Member strategy docs: strategies/tma_async_copy.md, strategies/mbarrier_pipeline_synchronization.md, strategies/wgmma_async.md, strategies/multi_stage_software_pipeline.md
