# memory_compute_overlap_pipeline

## Overview
- Members (in application order): memory_compute_overlap -> cp_async_pipelining -> multi_stage_software_pipeline
- Target architecture: all
- Bottleneck type: hybrid (memory and compute are both busy but are not overlapped)

## Principle
`memory_compute_overlap` is the goal-level strategy for the hybrid-bound state: neither memory throughput nor compute throughput is saturated, so the win comes from running them concurrently instead of serially. `cp_async_pipelining` is the hardware mechanism that makes the overlap cheap: `cp.async` copies global-to-shared bypass the register file and run on a dedicated engine, so issuing a load costs no thread instruction slots, and `commit_group` / `wait_group` give precise control over how many copies are in flight. `multi_stage_software_pipeline` sets the depth and the structure: a prologue preloads the first STAGES tiles, the main loop commits one new group per iteration and waits with `__pipeline_wait_prior(STAGES - 1)`, so the wait blocks exactly until the current tile's copies are done while stages k+1 .. k+STAGES-1 keep loading. The handoff discipline is the group count: always committing — even an empty group in the drain phase — keeps exactly STAGES groups in flight so the wait semantics stay uniform. A single `__syncthreads()` per tile then makes the shared-memory buffers visible to the whole block before compute.

The same overlap is expressed by a multi-stage cp.async mainloop on sm_80, and by a TMA/mbarrier pipeline on sm_90+.

Runtime traps for this combination:
- **Commit exactly one group per main-loop iteration, EVEN in the drain phase** (when
  `k + STAGES - 1 >= K_tiles`, commit an empty group): the `wait_prior(STAGES-1)`
  arithmetic assumes a uniform group cadence.
- **Stage indexing**: issue into buffer `(k + STAGES - 1) % STAGES`, consume from
  `k % STAGES`; the two must never coincide while the consume is in flight.
- **One `__syncthreads()` per tile between the wait and the compute, and one after compute**
  before the next iteration's loads may overwrite the stage.
- **smem budget check** with the actual `STAGES x tile` shape (> 48 KB needs the dynamic-smem
  opt-in).

## Applicable Scenarios
- both Compute and Memory throughput are moderate and neither saturates
- loads and math can be issued from independent pipeline stages
- sm_80+ cp.async or sm_90+ TMA is available
- shared memory holds multiple stages

## Code Example

```cuda
// Tiled GEMM, hybrid-bound: overlap tile loads with tile math (sm_80+).
#include <cuda_pipeline.h>

#define TILE_M 128
#define TILE_N 128
#define TILE_K 32
#define STAGES 4   // multi_stage_software_pipeline: depth (3-5 typical)

__global__ void gemm_pipelined(float* C, const float* A, const float* B,
                               int M, int N, int K) {
    // One shared-memory buffer per pipeline stage
    // 4-3 stages x 128x32 fp32 tiles = 96-128 KB total > 48 KB static cap: these
    // MUST be dynamic shared memory. Host side (before first launch):
    //   cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, BYTES);
    //   kernel<<<grid, block, BYTES>>>(...)
    // See strategies/dynamic_smem_opt_in.md.
    extern __shared__ float smem[];
    auto sA = reinterpret_cast<float(*)[TILE_M][TILE_K]>(smem);                              // [STAGES][TILE_M][TILE_K]
    auto sB = reinterpret_cast<float(*)[TILE_K][TILE_N]>(smem + STAGES * TILE_M * TILE_K);   // [STAGES][TILE_K][TILE_N]

    // === Prologue: cp_async_pipelining preloads the first STAGES-1 tiles ===
    #pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        __pipeline_memcpy_async(&sA[s][0][0],
                                &A[(blockIdx.x * TILE_M) * K + s * TILE_K],
                                sizeof(float) * TILE_M * TILE_K);   // cp.async: no register round trip
        __pipeline_memcpy_async(&sB[s][0][0],
                                &B[s * TILE_K * N + blockIdx.y * TILE_N],
                                sizeof(float) * TILE_K * TILE_N);
        __pipeline_commit();   // commit_group: boundary of a group
    }

    float acc[TILE_M / 32][TILE_N / 32] = {0};

    for (int k = 0; k < K / TILE_K; k++) {
        // Issue the async load of tile k+STAGES-1 (overlaps with compute of tile k)
        if (k + STAGES - 1 < K / TILE_K) {
            int s_next = (k + STAGES - 1) % STAGES;
            int k_next = k + STAGES - 1;
            __pipeline_memcpy_async(&sA[s_next][0][0],
                                    &A[(blockIdx.x * TILE_M) * K + k_next * TILE_K],
                                    sizeof(float) * TILE_M * TILE_K);
            __pipeline_memcpy_async(&sB[s_next][0][0],
                                    &B[k_next * TILE_K * N + blockIdx.y * TILE_N],
                                    sizeof(float) * TILE_K * TILE_N);
        }
        __pipeline_commit();   // always commit: keeps exactly STAGES groups in flight,
                               // including during the drain (empty groups complete immediately)

        // === memory_compute_overlap: wait only for the current tile, then compute ===
        __pipeline_wait_prior(STAGES - 1);   // wait_group: current tile's copies done
        __syncthreads();                     // make the tile visible to the whole block

        int s_cur = k % STAGES;
        mma_compute(acc, sA[s_cur], sB[s_cur]);   // compute overlaps the next loads
        __syncthreads();                          // safe to overwrite this stage in the next iteration
    }
    // epilogue: write acc to C ...
}
```

## References
- CUTLASS `include/cutlass/gemm/collective/sm80_mma_multistage.hpp` (multi-stage overlap)
- Member strategy docs: strategies/memory_compute_overlap.md, strategies/cp_async_pipelining.md, strategies/multi_stage_software_pipeline.md
