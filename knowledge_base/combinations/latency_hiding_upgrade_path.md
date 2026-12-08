# latency_hiding_upgrade_path

## Overview
- Members (in application order): double_buffering -> cp_async_pipelining -> prefetching_strategies
- Target architecture: all
- Bottleneck type: memory latency (global loads are not overlapped with compute)

## Principle
`double_buffering` is the entry point: it replaces the serialized load-then-compute loop with a ping-pong of two shared-memory buffers, but it is explicitly a 2-stage pipeline whose handoff is a pair of `__syncthreads()` calls per tile. The member documents chain the upgrade: double_buffering.md states that double buffering "is a concrete form of prefetching (see prefetching_strategies)" and that "on sm_80+, cp.async is a stronger technique than pure software double buffering", and it points to cp_async_pipelining.md for the multi-stage extension ("extend to 3, 4, or more stages"). `cp_async_pipelining` is the sm_80 hardware mechanism that replaces the software buffer swap: `cp.async` copies global-to-shared bypass the register file and run on a dedicated engine, and the `commit_group` / `wait_group` pair replaces the `__syncthreads()` handoff with a group-count discipline (`wait_group STAGES-1` keeps exactly STAGES groups in flight). `prefetching_strategies` is the generic principle beneath both — issue loads early so latency overlaps compute — and its "next-tile prefetch" sliding-window loop is exactly the shape the pipeline implements; the prefetch distance (tens to hundreds of instructions) maps onto the stage count, and its prefetch/compute ratio caveat (~1:10) warns against over-staging. The three combine into one pipeline: 2 software buffers at minimum, STAGES=3-5 cp.async stages at sm_80, with a prologue preload of the first STAGES tiles so the steady-state loop never waits on the tile it is about to consume.

The multi-stage implementation uses `Stages` rotating shared-memory buffers, where the stage count and a `cp_async_wait<Stages-2>` distance encode the prefetch depth.

Runtime traps for this combination:
- **Software double-buffer form**: `__syncthreads()` on BOTH sides of each buffer swap; a
  missing sync is a silent data race that surfaces as an unspecified launch failure much later.
- **cp.async form**: all rules from `strategies/cp_async_pipelining.md` Runtime Pitfalls
  apply (prologue STAGES-1, uniform commits, wait for the current tile only, wait +
  `__syncthreads()` before consuming).
- **Prefetch guard vs tail**: the last STAGES-1 iterations must skip the prefetch issue
  (guard `k + STAGES - 1 < K_tiles`) but still commit; the partial-tile K-tail must be
  handled (zero-fill or scalar), not read as a full tile.
- **Hopper cluster launches**: cluster dims must not exceed the device limit and nonportable
  sizes need opt-in — a bad cluster config fails with `invalid argument` / cluster
  misconfiguration at launch.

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
#define STAGES 4   // upgrade: 2 (double buffer) -> 3-5 (cp.async pipeline)

__global__ void gemm_latency_upgrade(float* C, const float* A, const float* B,
                                     int M, int N, int K) {
    // cp_async_pipelining: one buffer per stage; double_buffering is STAGES == 2
    // 4-3 stages x 128x32 fp32 tiles = 96-128 KB total > 48 KB static cap: these
    // MUST be dynamic shared memory. Host side (before first launch):
    //   cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, BYTES);
    //   kernel<<<grid, block, BYTES>>>(...)
    // See strategies/dynamic_smem_opt_in.md.
    extern __shared__ float smem[];
    auto sA = reinterpret_cast<float(*)[TILE_M][TILE_K]>(smem);                              // [STAGES][TILE_M][TILE_K]
    auto sB = reinterpret_cast<float(*)[TILE_K][TILE_N]>(smem + STAGES * TILE_M * TILE_K);   // [STAGES][TILE_K][TILE_N]

    // prefetching_strategies: prologue preloads the first STAGES tiles, so the
    // first wait below is already satisfied (prefetch distance = STAGES-1 tiles)
    #pragma unroll
    // Prologue: prefetch only STAGES-1 tiles — buffer (k+STAGES-1)%STAGES is the
    // WRITER while k%STAGES%... see the steady-state loop; preloading all STAGES
    // tiles would still be fine for index algebra, but prefetching STAGES-1 makes
    // the steady-state issue index k+STAGES-1 land on a free buffer (the classic
    // overwrite-before-consume race is issuing into the buffer about to be read).
    for (int s = 0; s < STAGES - 1; s++) {
        __pipeline_memcpy_async(&sA[s][0][0], &A[blockIdx.y * TILE_M * K + s * TILE_K],
                                sizeof(float) * TILE_M * TILE_K);   // 16B-aligned cp.async
        __pipeline_memcpy_async(&sB[s][0][0], &B[s * TILE_K * N + blockIdx.x * TILE_N],
                                sizeof(float) * TILE_K * TILE_N);
        __pipeline_commit();   // commit_group: close this copy group
    }

    float acc[TILE_M / 32][TILE_N / 32] = {0};

    for (int k = 0; k < K / TILE_K; k++) {
        if (k + STAGES - 1 < K / TILE_K) {   // issue load for tile k+STAGES-1 (ahead window = STAGES-1)
            int s = (k + STAGES - 1) % STAGES;
            __pipeline_memcpy_async(&sA[s][0][0], &A[blockIdx.y * TILE_M * K + (k + STAGES - 1) * TILE_K],
                                    sizeof(float) * TILE_M * TILE_K);
            __pipeline_memcpy_async(&sB[s][0][0], &B[(k + STAGES - 1) * TILE_K * N + blockIdx.x * TILE_N],
                                    sizeof(float) * TILE_K * TILE_N);
        }
        __pipeline_commit();

        // cp_async_pipelining handoff: wait until the current tile's group is done;
        // the most recent STAGES-1 groups (the prefetch window) stay in flight
        __pipeline_wait_prior(STAGES - 2);   // keep STAGES-2 newest groups in flight; tile k's group must be DONE
        __syncthreads();                     // make the stage visible to the whole block

        mma_compute(acc, sA[k % STAGES], sB[k % STAGES]);   // compute overlaps next loads
        __syncthreads();                                    // stage k%STAGES is free to be overwritten
    }
    // epilogue: write acc to C ...
}
```

## References
- CUTLASS `include/cutlass/gemm/collective/sm80_mma_multistage.hpp` (multi-stage cp.async prefetch)
- CUTLASS `include/cutlass/transform/threadblock/predicated_tile_iterator.h` (tile prefetch iterator)
- Member strategy docs: strategies/double_buffering.md, strategies/cp_async_pipelining.md, strategies/prefetching_strategies.md
