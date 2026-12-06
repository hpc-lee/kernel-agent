# async_sync_elimination

## Overview
- Members (in application order): async_pipeline_sync_reduction -> warp_specialization
- Target architecture: sm_90a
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
#include <cuda/pipeline>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

// One producer warp fills a stage; the consumer warps wait only for the
// stage they are about to read (no per-stage __syncthreads()).
constexpr int STAGES    = 4;
constexpr int PRODUCERS = 32;

__device__ void wgmma_compute(const half* sA, const half* sB) {
    // Issue the wgmma mainloop for one 128x64 x 64x128 stage.
    // (The MMA sequence is orthogonal to the synchronization shown here.)
    (void)sA; (void)sB;
}

__global__ void ws_pipeline(const half* __restrict__ A,
                            const half* __restrict__ B, int k_tiles) {
    __shared__ __align__(16) half sA[STAGES][128][64];
    __shared__ __align__(16) half sB[STAGES][64][128];
    __shared__ cuda::pipeline_shared_state<cuda::thread_scope_block, STAGES> state;

    auto block = cg::this_thread_block();
    auto pipe  = cuda::make_pipeline(block, &state, size_t(PRODUCERS));

    if (threadIdx.x < PRODUCERS) {
        auto producers = cg::tiled_partition<PRODUCERS>(block);
        for (int k = 0; k < k_tiles; ++k) {
            pipe.producer_acquire();              // stage is free
            cuda::memcpy_async(producers, sA[k % STAGES], A + k * 64,
                               sizeof(sA[0]), pipe);
            cuda::memcpy_async(producers, sB[k % STAGES], B + k * 64,
                               sizeof(sB[0]), pipe);
            pipe.producer_commit();               // arrive on the stage barrier
        }
    } else {
        for (int k = 0; k < k_tiles; ++k) {
            pipe.consumer_wait();                 // stage k is ready
            wgmma_compute(&sA[k % STAGES][0][0], &sB[k % STAGES][0][0]);
            pipe.consumer_release();              // hand the stage back
        }
    }
}
```

## References
- CUTLASS template: include/cutlass/gemm/kernel/sm90_mma_tma_gmma_ss_warpspecialized.hpp (canonical warp-specialized TMA + mbarrier mainloop, referenced by warp_specialization.md)
- Member strategy docs: strategies/async_pipeline_sync_reduction.md, strategies/warp_specialization.md
