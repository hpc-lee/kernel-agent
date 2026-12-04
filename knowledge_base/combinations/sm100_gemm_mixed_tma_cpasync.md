# sm100_gemm_mixed_tma_cpasync

## Overview
<!-- TODO: risk profile stats pending from user -->
- Members (in application order): tma_async_copy -> cp_async_pipelining -> mbarrier_pipeline_synchronization -> warp_specialization -> tcgen05_blackwell -> tmem_allocation_tuning
- Target architecture: sm_100a, sm_101a
- Bottleneck type: compute throughput (Blackwell GEMM mixing TMA and cp.async producer paths)

## Principle
This Blackwell mainloop splits the two operand streams across two different asynchronous copy engines: A rides the TMA pipeline while B is moved with cp.async (`sm100_mma_mixed_tma_cpasync_warpspecialized.hpp`, `MainloopPipelineTMA = PipelineTmaUmmaAsync<Stages, ...>` for A, `MainloopPipelineCpAsync = PipelineUmmaConsumerAsync<Stages, ...>` for B). The two producer paths are deliberately asymmetric: `load_tma` has the elected lane issue the bulk A load against the TMA mbarrier (`producer_acquire` -> `tma_barrier` -> `copy(observed_tma_load_a_.with(bar, mcast_a), ...)`), while `load_cpasync` has the producer warps issue `copy_if` (cp.async, 16B per thread, with N/K-bound predicates) into B's smem stages and commits each stage with `producer_commit_local(pipe, cutlass::arch::cpasync_barrier_arrive)`  - an mbarrier armed to count cp.async completions. This is the right tool split when the secondary operand is small, strided, or only partially covered (e.g. a K-tail with residue, where TMA alignment fails): cp.async handles the ragged tail with per-thread predicates while TMA keeps the bulk stream efficient. The MMA warp must then wait on BOTH barriers per stage before issuing tcgen05: `mainloop_pipeline_tma.consumer_wait` (leader CTA only) and `mainloop_pipeline_cpasync.consumer_wait` gate `read_stage_tma` and `read_stage_cpasync` respectively, and the UMMA reads A from the TMA smem descriptor and B from the cp.async smem descriptor in the same `cute::gemm(tiled_mma, tCrA(_,_,kb,st_tma), tCrB(_,_,kb,st_cpasync), accumulators)`. Accumulators remain TMEM-resident and double-buffered through `AccumulatorPipelineStageCount` (`accumulator_pipeline.producer_acquire`), so `tmem_allocation_tuning` applies unchanged; in 2-SM mode a `mma_trampoline_barrier` (cluster barrier with phase flip per stage) coordinates the peer CTA between the two waits.

## Applicable Scenarios
- the target is sm_100a or sm_101a
- one operand benefits from TMA while the other is produced with cp.async
- both producer paths can share the UMMA consumer pipeline
- tile sizes and stage counts match the two pipelines

## Code Example
```cuda
// sm_100a mixed TMA + cp.async GEMM: A via TMA, B via cp.async, tile 128x128x64, Stages = 4
// Warp roles: Sched / MainloopLoad (TMA + cp.async) / MMA / EpilogueLoad / Epilogue

__shared__ alignas(128) half sA[STAGES][BLK_M][BLK_K];   // TMA-written
__shared__ alignas(128) half sB[STAGES][BLK_N][BLK_K];   // cp.async-written
mbarrier tma_bar[STAGES];      // PipelineTmaUmmaAsync: A stages
mbarrier cp_bar[STAGES];       // PipelineUmmaConsumerAsync: B stages

// ---------------- PRODUCER: two engines, one pipeline rhythm ---------------------
void producer_tma_a() {        // [tma_async_copy]
  int pipe = 0;
  while (k_tiles--) {
    producer_acquire(tma_pipe, pipe);
    if (elect_one_sync())
      tma_a.copy_async(sA[pipe], gA + k*BLK_K, tma_bar[pipe], mcast_a);
    pipe = (pipe + 1) % STAGES;
  }
}
void producer_cpasync_b() {    // [cp_async_pipelining]
  int pipe = 0;
  while (k_tiles--) {
    producer_acquire(cp_pipe, pipe);
    cp_async_copy_if(sB[pipe], gB + k*BLK_K, pred_m, pred_n);  // 16B/thread, predicated
    producer_commit_local(pipe, cpasync_barrier_arrive);       // mbarrier tracks cp.async
    pipe = (pipe + 1) % STAGES;
  }
}

// ---------------- MMA WARP --------------------------------------------------------
void mma_loop() {
  tmem_t acc[2] = tmem_alloc(2);             // [tmem_allocation_tuning]
  for (int k = 0; k < K_TILES; ++k) {
    int st_t = k % STAGES, st_c = k % STAGES;
    tma_pipeline.consumer_wait(st_t);        // [mbarrier_pipeline_synchronization]
    cp_pipeline.consumer_wait(st_c);         // BOTH barriers must flip
    accumulator_pipeline.producer_acquire(acc_pipe);   // TMEM buffer empty
    tcgen05_mma_begin(acc[acc_pipe], sA_desc[st_t], sB_desc[st_c], ZERO);
    for (int kb = 1; kb < BLK_K/MMA_K; ++kb)
      tcgen05_mma_begin(acc[acc_pipe], sA_desc[st_t], sB_desc[st_c], kb, ONE);
    tcgen05_mma_commit();                    // [tcgen05_blackwell]
    tma_pipeline.consumer_release(st_t);
    cp_pipeline.consumer_release(st_c);
    acc_pipe ^= 1;
  }
  tcgen05_mma_wait();
}
```

## References
- CUTLASS `include/cutlass/gemm/collective/sm100_mma_mixed_tma_cpasync_warpspecialized.hpp` (`MainloopPipelineTMA = PipelineTmaUmmaAsync<Stages>`, `MainloopPipelineCpAsync = PipelineUmmaConsumerAsync<Stages>`, `load_tma`/`load_cpasync`, `producer_commit_local(..., cpasync_barrier_arrive)`, dual `consumer_wait` + `mma_trampoline_barrier` in `mma()`)
- Member strategy docs: strategies/tma_async_copy.md, strategies/cp_async_pipelining.md, strategies/mbarrier_pipeline_synchronization.md, strategies/warp_specialization.md, strategies/tcgen05_blackwell.md, strategies/tmem_allocation_tuning.md
- Member strategy docs: strategies/tma_async_copy.md, strategies/cp_async_pipelining.md, strategies/mbarrier_pipeline_synchronization.md, strategies/warp_specialization.md, strategies/tcgen05_blackwell.md, strategies/tmem_allocation_tuning.md
