# latency_hiding_upgrade_path

## Overview
<!-- TODO: risk profile stats pending from user -->
- Members (in application order): double_buffering -> cp_async_pipelining -> prefetching_strategies
- Target architecture: sm_80
- Bottleneck type: memory latency (global loads are not overlapped with compute)

## Principle
`double_buffering` is the entry point: it replaces the serialized load-then-compute loop with a ping-pong of two shared-memory buffers, but it is explicitly a 2-stage pipeline whose handoff is a pair of `__syncthreads()` calls per tile. The member documents chain the upgrade: double_buffering.md states that double buffering "is a concrete form of prefetching (see prefetching_strategies)" and that "on sm_80+, cp.async is a stronger technique than pure software double buffering", and it points to cp_async_pipelining.md for the multi-stage extension ("extend to 3, 4, or more stages"). `cp_async_pipelining` is the sm_80 hardware mechanism that replaces the software buffer swap: `cp.async` copies global-to-shared bypass the register file and run on a dedicated engine, and the `commit_group` / `wait_group` pair replaces the `__syncthreads()` handoff with a group-count discipline (`wait_group STAGES-1` keeps exactly STAGES groups in flight). `prefetching_strategies` is the generic principle beneath both — issue loads early so latency overlaps compute — and its "next-tile prefetch" sliding-window loop is exactly the shape the pipeline implements; the prefetch distance (tens to hundreds of instructions) maps onto the stage count, and its prefetch/compute ratio caveat (~1:10) warns against over-staging. The three combine into one pipeline: 2 software buffers at minimum, STAGES=3-5 cp.async stages at sm_80, with a prologue preload of the first STAGES tiles so the steady-state loop never waits on the tile it is about to consume.

CUTLASS's multi-stage implementation is `include/cutlass/gemm/collective/sm80_mma_multistage.hpp` (`MainloopSm80CpAsync<Stages>`), where the stage count and `cp_async_wait<Stages-2>` distance encode the prefetch depth.

## Applicable Scenarios
- `long_scoreboard` dominates and memory throughput stays below peak
- the loop has independent iterations that can be prefetched
- double buffering or cp.async is available on the target architecture
- the shared-memory budget allows at least two stages

## Code Example
```cuda
// Latency-hiding upgrade path for a tiled GEMM (sm_80+).
// Stage 1 (double_buffering): 2 shared-memory buffers, software swap.
// Stage 2 (cp_async_pipelining): commit_group/wait_group, STAGES buffers.
// Stage 3 (prefetching_strategies): prologue preload = sliding-window prefetch.
#include <cuda_pipeline.h>

#define TILE_M 128
#define TILE_N 128
#define TILE_K 32
#define STAGES 4          // upgrade: 2 (double buffer) -> 3-5 (cp.async pipeline)

__global__ void gemm_latency_upgrade(float* C, const float* A, const float* B,
                                     int M, int N, int K) {
    // cp_async_pipelining: one buffer per stage; double_buffering is STAGES == 2
    __shared__ float sA[STAGES][TILE_M][TILE_K];
    __shared__ float sB[STAGES][TILE_K][TILE_N];

    // prefetching_strategies: prologue preloads the first STAGES tiles, so the
    // first wait below is already satisfied (prefetch distance = STAGES-1 tiles)
    #pragma unroll
    for (int s = 0; s < STAGES; s++) {
        __pipeline_memcpy_async(&sA[s][0][0], &A[blockIdx.y * TILE_M * K + s * TILE_K],
                                sizeof(float) * TILE_M * TILE_K);  // 16B-aligned cp.async
        __pipeline_memcpy_async(&sB[s][0][0], &B[s * TILE_K * N + blockIdx.x * TILE_N],
                                sizeof(float) * TILE_K * TILE_N);
        __pipeline_commit();          // commit_group: close this copy group
    }

    float acc[TILE_M / 32][TILE_N / 32] = {0};

    for (int k = 0; k < K / TILE_K; k++) {
        if (k + STAGES < K / TILE_K) {                    // issue load for tile k+STAGES
            int s = (k + STAGES) % STAGES;
            __pipeline_memcpy_async(&sA[s][0][0], &A[blockIdx.y * TILE_M * K + (k + STAGES) * TILE_K],
                                    sizeof(float) * TILE_M * TILE_K);
            __pipeline_memcpy_async(&sB[s][0][0], &B[(k + STAGES) * TILE_K * N + blockIdx.x * TILE_N],
                                    sizeof(float) * TILE_K * TILE_N);
        }
        __pipeline_commit();

        // cp_async_pipelining handoff: wait until the current tile's group is done;
        // the most recent STAGES-1 groups (the prefetch window) stay in flight
        __pipeline_wait_prior(STAGES - 1);
        __syncthreads();              // make the stage visible to the whole block

        mma_compute(acc, sA[k % STAGES], sB[k % STAGES]);   // compute overlaps next loads

        __syncthreads();              // stage k%STAGES is free to be overwritten
    }
    // epilogue: write acc to C ...
}
```

## References
- CUTLASS `include/cutlass/gemm/collective/sm80_mma_multistage.hpp` (multi-stage cp.async prefetch)
- CUTLASS `include/cutlass/transform/threadblock/predicated_tile_iterator.h` (tile prefetch iterator)
- Member strategy docs: strategies/double_buffering.md, strategies/cp_async_pipelining.md, strategies/prefetching_strategies.md
