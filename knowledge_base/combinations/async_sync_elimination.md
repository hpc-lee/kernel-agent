# async_sync_elimination

## Overview
- Members (in application order): async_pipeline_sync_reduction -> warp_specialization
- Target architecture: sm_90a
- Applicable SM: sm_90a
- Bottleneck type: synchronization (block-wide barriers serialize the sm_90a pipeline)

## Principle
`async_pipeline_sync_reduction` is both the goal and the mechanism: replace the `__syncthreads()`-per-stage producer-consumer rendezvous with mbarrier / `cuda::pipeline` phase counters, so only the threads that actually need a tile block on it. With TMA (`cp.async.bulk.tensor`) the copy can arrive at the mbarrier automatically on completion, so a consumer's `__mbarrier_test_wait` spins only on the data it needs while the producer keeps loading; the strategy document covers both the high-level `cuda::pipeline` API and the low-level mbarrier arrive/wait primitives. `warp_specialization` creates the partition that makes this pay: a small producer warpgroup issues bulk copies and arrives, the consumer warpgroups wait on the mbarrier, run tensor-core MMA, and release the stage through a second (empty) barrier set, so producers never block on consumers' compute. The handoff chain per stage is: producer loads stage s and arrives on `ready_bar[s]`; consumer's `test_wait` passes; consumer computes; consumer arrives on `empty_bar[s]`; producer's wait on `empty_bar[s]` passes and the stage is reused. This requires an sm_90a warp-specialized kernel for the TMA-accelerated producer path; the expected arrival counts must match exactly and producers must `arrive_and_drop` on exit or the consumers hang.

The same handoff is expressed with per-stage mbarriers: a producer arrives on the data barrier, the consumer waits on its phase, and a second barrier returns the buffer to the producer (producer/consumer warpgroup roles).

## Applicable Scenarios
- sm_90a warp-specialized GEMM where `__syncthreads()` per stage is the top stall
- producer and consumer stages can be decoupled with mbarrier arrive/wait
- TMA bulk copies complete asynchronously
- the pipeline has enough stages to hide copy latency

## Code Example

```cuda
// Warp-specialized producer/consumer pipeline with mbarrier phase sync (sm_90a).
// The __mbarrier_* builtins are NOT pulled in by cuda_runtime.h —
// #include <cuda_pipeline_primitives.h> is required or every
// __mbarrier_t / __mbarrier_init is an undefined identifier.
#include <cuda_pipeline_primitives.h>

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
    const int PRODUCER_THREADS  = PRODUCER_WARPS * 32;
    const int CONSUMER_THREADS  = blockDim.x - PRODUCER_THREADS;

    if (threadIdx.x == 0) {
        #pragma unroll
        for (int s = 0; s < NUM_STAGES; s++) {
            // ONLY the side that produces the signal arrives on a barrier;
            // the waiting side polls parity and never touches the count.
            __mbarrier_init(&ready_bar[s], PRODUCER_THREADS);   // producers arrive only
            __mbarrier_init(&empty_bar[s], CONSUMER_THREADS);   // consumers arrive only
        }
    }
    __syncthreads();   // one-time setup only; not per stage

    int k_tiles = (K + 63) / 64;

    if (is_producer) {
        // warp_specialization: producer warps only load.
        for (int k = 0; k < k_tiles; k++) {
            int s = k % NUM_STAGES;

            // Stages start empty: only wait for the consumer's release from the
            // second pass over this stage on. empty_bar[s] has completed
            // (k / NUM_STAGES - 1) consumer phases at that point, so the parity
            // to wait on is ((k / NUM_STAGES) - 1) & 1 (parity, not a token —
            // producers do NOT arrive on empty_bar).
            if (k >= NUM_STAGES) {
                unsigned par = ((k / NUM_STAGES) - 1) & 1;
                while (!__mbarrier_test_wait_parity(&empty_bar[s], par)) { }
            }

            // async_pipeline_sync_reduction: TMA bulk copy arrives on ready_bar[s]
            // on completion (cp.async.bulk.tensor mbarrier completion, plus ONE
            // producer-side arrive.expect_tx registering the byte count); here
            // the per-thread arrive stands in for the TMA path:
            // tma_load_tile(sA[s], sB[s], k);   // sm_90a: cp.async.bulk.tensor
            __mbarrier_arrive(&ready_bar[s]);
        }
        // producers leave barrier participation; consumers must not wait on them
        // (mbarrier.arrive_and_drop on ready_bar, or a "no more data" flag)
    } else {
        // warp_specialization: consumer warps only compute.
        for (int k = 0; k < k_tiles; k++) {
            int s = k % NUM_STAGES;

            // Wait on the producer phase for this stage by PARITY — consumers
            // never arrive on ready_bar (arriving would over-count the phase;
            // ready_bar[s]'s r-th completion has parity (r & 1), r = k/NUM_STAGES).
            unsigned par = (k / NUM_STAGES) & 1;
            while (!__mbarrier_test_wait_parity(&ready_bar[s], par)) { }

            wgmma_compute(sA[s], sB[s]);      // tensor-core MMA on the tile
            __mbarrier_arrive(&empty_bar[s]); // release the stage to producers
        }
    }
}
```

## References
- CUTLASS template: include/cutlass/gemm/kernel/sm90_mma_tma_gmma_ss_warpspecialized.hpp (canonical warp-specialized TMA + mbarrier mainloop, referenced by warp_specialization.md)
- Member strategy docs: strategies/async_pipeline_sync_reduction.md, strategies/warp_specialization.md
