# sm90_gemm_tma_no_ws

## Overview
- Members (in application order): tma_async_copy -> async_pipeline_sync_reduction -> wgmma_async -> multi_stage_software_pipeline
- Target architecture: sm_90a
- Bottleneck type: compute throughput (Hopper GEMM without warp specialization; TMA producer and wgmma consumer share warps)

## Principle
This is the non-warp-specialized Hopper mainloop: a single warpgroup of 128 threads (4 warps for the standard 128x128x64 GMMA atom) is registered in the pipeline as both producer and consumer, so the same warps issue TMA loads and then run the MMAs. The TMA loads are still issued by exactly one elected lane against per-stage mbarriers, but no dedicated producer warps exist; the other lanes wait at the barrier with the MMA work. The pipeline is split into two counters: `K_PIPE_MAX = Stages` bounds the TMA buffers while `K_PIPE_MMAS` bounds the number of GMMA batches kept in flight, with `K_PIPE_TMAS = K_PIPE_MAX - K_PIPE_MMAS` buffers always reserved for in-flight TMA loads. The prologue fills the pipeline with `min(K_PIPE_MAX, k_tile_count)` TMA loads, then the warpgroup consumes stages in lockstep: consumer wait on the phase-tracking mbarrier, warpgroup arrive + wgmma + commit per stage, then wait for the in-flight MMA count before releasing the buffer. This trades the warp-specialization overlap for simplicity and occupancy: the 128-thread block footprint leaves room for more CTAs per SM, which itself hides latency across blocks instead of across producer/consumer warps.

This combination shares its skeleton and helpers with `sm90_gemm_tma_warpspecialized` — read
that document's compile-correctness list first; every item applies here. The non-warp-
specialized variant is MORE error-prone on synchronization, not less:
- **Refill AFTER `warpgroup_wait(MMA_STAGES)`**: with producer and consumer roles collapsed
  into one warpgroup, that wait IS the release in program order — issuing the TMA refill (or
  re-arming `arrive.expect_tx`) before it overwrites a stage whose wgmma batch is still in
  flight and still reads it through the smem descriptors (illegal access / silent corruption).
- **Prologue `expect_tx` counts**: the byte count must be the exact combined transaction bytes
  of the A and B copies on that barrier, and the prologue arm count must match
  `min(STAGES, K_TILES)` — an armed barrier with no copy behind it never completes its phase.
- **`K_PIPE_MMAS < K_PIPE_MAX - 1`**: the reference schedule requires it (3 with STAGES=3
  FAILS its static_assert); 2 with STAGES=4 is the maximum valid config.
- **Per-barrier phase arithmetic**: `phase(st)` is a `(k / STAGES) & 1`-style per-barrier
  parity, not a global counter — a global counter runs ahead after the first pipeline wrap and
  either hangs or race-passes.
- Dropping the wait entirely stalls the pipeline as an execution timeout; nothing about the
  simpler structure excuses the arrive/expect-tx pairing.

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
#define MMA_STAGES 2   // K_PIPE_MMAS must satisfy K_PIPE_MMAS < K_PIPE_MAX - 1
// (3 < 3 FAILS this check, and the pipeline deadlocks) — 2 with
// STAGES=4 is the max valid config. K_PIPE_TMAS = STAGES - MMA_STAGES = 2.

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
__syncthreads();   // pipeline init visible to the warpgroup

// --- main loop: every thread waits, then issues wgmma --------------------------
float acc[M][N];   // register accumulator tile
for (int k = 0; k < K_TILES; ++k) {
    int st = k % STAGES;
    mbarrier_wait(bar[st], phase(st));   // [mbarrier_pipeline_synchronization]

    wgmma_desc dA = smem_desc(sA[st]), dB = smem_desc(sB[st]);
    warpgroup_arrive();                  // start async batch
    for (int kb = 0; kb < BLK_K/MMA_K; ++kb) {
        wgmma_mma_async(acc, dA, dB, kb, (kb == 0) ? ZERO : ONE);
    }
    warpgroup_commit_batch();            // [wgmma_async]
    warpgroup_wait(MMA_STAGES);          // batch k-MMA_STAGES is now drained:
                                         // stage (k-MMA_STAGES)%STAGES free.
                                         // This wait IS the release in the
                                         // merged producer-consumer role, and it
                                         // MUST precede the refill below (issuing
                                         // TMA/arrive.expect_tx first would
                                         // overwrite a stage whose wgmma batch is
                                         // still reading it via descriptors).

    if (k + MMA_STAGES < K_TILES) {      // keep the pipeline fed
        if (warp_idx == 0 && lane_id == 0) {
            int wp = (k + MMA_STAGES) % STAGES;   // == (k-(STAGES-MMA_STAGES))%STAGES, the freed stage
            mbarrier_arrive_expect_tx(bar[wp], 1, tma_bytes);
            tma_a.copy_async(sA[wp], gA + (k+MMA_STAGES)*BLK_K, bar[wp]);
            tma_b.copy_async(sB[wp], gB + (k+MMA_STAGES)*BLK_K, bar[wp]);
        }
    }
}
warpgroup_wait(0);   // drain
```

## References
- CUTLASS `include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss.hpp` (CollectiveMma for `MainloopSm90TmaGmma<Stages, ClusterShape, PipelineAsyncMmaStages>`; `ThreadCount = size(TiledMma)`, role `ProducerConsumer`, `K_PIPE_MAX/K_PIPE_MMAS/K_PIPE_TMAS`, prologue TMA count `min(K_PIPE_MAX, k_tile_count)`, `warpgroup_wait<K_PIPE_MMAS>`)
- Member strategy docs: strategies/tma_async_copy.md, strategies/async_pipeline_sync_reduction.md, strategies/wgmma_async.md, strategies/multi_stage_software_pipeline.md
