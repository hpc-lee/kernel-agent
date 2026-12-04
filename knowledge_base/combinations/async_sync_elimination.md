# async_sync_elimination

## Overview
<!-- TODO: risk profile stats pending from user -->
- Members (in application order): async_pipeline_sync_reduction -> mbarrier_pipeline_synchronization -> warp_specialization
- Target architecture: sm_90a
- Bottleneck type: synchronization (block-wide barriers serialize the sm_90a pipeline)

## Principle
`async_pipeline_sync_reduction` is the goal: replace the `__syncthreads()`-per-stage producer-consumer rendezvous with phase-based synchronization, so only the threads that actually need a tile block on it. `mbarrier_pipeline_synchronization` is the mechanism: arrive/wait phase counters where `cp.async.bulk.tensor` (TMA) can arrive at the mbarrier automatically on completion, so a consumer's `__mbarrier_test_wait` spins only on the data it needs while the producer keeps loading. `warp_specialization` creates the partition that makes this pay: a small producer warpgroup issues bulk copies and arrives, the consumer warpgroups wait on the mbarrier, run tensor-core MMA, and release the stage through a second (empty) barrier set, so producers never block on consumers' compute. The handoff chain per stage is: producer loads stage s and arrives on `ready_bar[s]`; consumer's `test_wait` passes; consumer computes; consumer arrives on `empty_bar[s]`; producer's wait on `empty_bar[s]` passes and the stage is reused. This requires an sm_90a warp-specialized kernel for the TMA-accelerated producer path; the expected arrival counts must match exactly and producers must `arrive_and_drop` on exit or the consumers hang.

CUTLASS implements the same handoff in `include/cutlass/pipeline/sm90_pipeline.hpp` (`PipelineTmaAsync`, `PipelineAsync`) and `include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized.hpp` (producer/consumer warpgroup roles).

## Applicable Scenarios
- sm_90a warp-specialized GEMM where `__syncthreads()` per stage is the top stall
- producer and consumer stages can be decoupled with mbarrier arrive/wait
- TMA bulk copies complete asynchronously
- the pipeline has enough stages to hide copy latency

## Code Example
```cuda
// Warp-specialized producer/consumer pipeline with mbarrier phase sync (sm_90a).
#define NUM_STAGES 4
#define PRODUCER_WARPS 1

__global__ void ws_gemm_pipeline(const half* A, const half* B, float* C,
                                 int M, int N, int K) {
    __shared__ half sA[NUM_STAGES][128][64];
    __shared__ half sB[NUM_STAGES][64][128];
    // mbarrier_pipeline_synchronization: two barrier sets per stage
    __shared__ __mbarrier_t ready_bar[NUM_STAGES];   // data ready for consumers
    __shared__ __mbarrier_t empty_bar[NUM_STAGES];   // stage free for producers

    int warp_id = threadIdx.x / 32;
    bool is_producer = (warp_id < PRODUCER_WARPS);

    if (threadIdx.x == 0) {
        #pragma unroll
        for (int s = 0; s < NUM_STAGES; s++) {
            __mbarrier_init(&ready_bar[s], PRODUCER_WARPS * 32);  // producers arrive
            __mbarrier_init(&empty_bar[s], blockDim.x);           // consumers arrive
        }
    }
    __syncthreads();   // one-time setup only; not per stage

    int k_tiles = (K + 63) / 64;

    if (is_producer) {
        // warp_specialization: producer warps only load
        for (int k = 0; k < k_tiles; k++) {
            int s = k % NUM_STAGES;
            __mbarrier_token_t token = __mbarrier_arrive(&empty_bar[s]);  // wait stage free
            while (!__mbarrier_test_wait(&empty_bar[s], token)) { }

            // async_pipeline_sync_reduction: TMA bulk copy arrives on ready_bar[s]
            // on completion (cp.async.bulk.tensor with mbarrier completion); here
            // the arrive is explicit for clarity:
            //   tma_load_tile(sA[s], sB[s], k);       // sm_90a: cp.async.bulk.tensor
            __mbarrier_arrive(&ready_bar[s]);
        }
        // producers leave barrier participation; consumers must not wait on them
        // (mbarrier.arrive_and_drop on ready_bar, or a "no more data" flag)
    } else {
        // warp_specialization: consumer warps only compute
        for (int k = 0; k < k_tiles; k++) {
            int s = k % NUM_STAGES;
            __mbarrier_token_t token = __mbarrier_arrive(&ready_bar[s]);
            while (!__mbarrier_test_wait(&ready_bar[s], token)) { }   // wait tile k

            wgmma_compute(sA[s], sB[s]);            // tensor-core MMA on the tile

            __mbarrier_arrive(&empty_bar[s]);       // release the stage to producers
        }
    }
}
```

## References
- CUTLASS template: include/cutlass/gemm/kernel/sm90_mma_tma_gmma_ss_warpspecialized.hpp (canonical warp-specialized TMA + mbarrier mainloop, referenced by warp_specialization.md)
- Member strategy docs: strategies/async_pipeline_sync_reduction.md, strategies/mbarrier_pipeline_synchronization.md, strategies/warp_specialization.md
