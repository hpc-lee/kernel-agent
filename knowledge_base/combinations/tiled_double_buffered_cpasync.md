# tiled_double_buffered_cpasync

## Overview
- Members (in application order): shared_memory_tiling -> double_buffering -> cp_async_pipelining
- Target architecture: all
- Bottleneck type: memory latency (tile loads are not overlapped with compute)

## Principle
`shared_memory_tiling` is the base layer: it cuts global traffic by loading each reusable tile into shared memory once, and its Implementation Notes explicitly hand off to the other two members ("Double buffering / multi-stage pipelining: overlap load and compute (see cp_async_pipelining / double_buffering) to further hide latency"). `double_buffering` then duplicates the shared tile into two ping-pong buffers so the next tile's load overlaps the current tile's compute; its handoff is the alternating `buf = 1 - buf` with a mandatory `__syncthreads()` on both sides of the compute phase. `cp_async_pipelining` is the sm_80 upgrade that removes the software copy from the critical path: the buffer swap becomes a stage index modulo STAGES, the `__syncthreads()`-guarded load becomes `cp.async` + `commit_group`, and the "is the current tile ready" check becomes `wait_group STAGES-1`. The tile sizes must match across all three members — the shared tile dimensions (TILE_M x TILE_K, TILE_K x TILE_N) define the smem buffer per stage, so adding stages consumes smem linearly (one full tile copy per stage) and the stage count is bounded by the 48KB/164KB shared memory budget, exactly the occupancy trade-off both double_buffering and cp_async_pipelining warn about.

The stage buffers are exactly a tiled double buffer: each stage holds one operand tile, and the wait distance (`Stages-2`) encodes how many stages are in flight.

Runtime traps that make this combination fail (verify each before responding):
- **smem budget check**: `STAGES x tile_bytes` often exceeds 48 KB → dynamic smem + the
  `cudaFuncSetAttribute` opt-in. Compute the total from the ACTUAL tile shape and stage
  count before writing the kernel; one stage too many is an instant launch failure.
- **Prologue prefetches at most STAGES-1 tiles**; the steady-state issue index
  `k + STAGES - 1` must map to a buffer not currently being read. An off-by-one in the stage
  modulo (`(k + STAGES) % STAGES` vs `(k + STAGES - 1) % STAGES`) is the classic
  overwrite-before-consume race.
- **K-tail**: when `K % TILE_K != 0`, the last partial tile must be zero-filled or handled
  scalar — reading the full tile from global reads out of bounds (illegal memory access) and
  computes garbage into the accumulator.
- **`__syncthreads()` on BOTH sides of the compute phase**: after the wait (buffer visible to
  the block) and after compute (safe to overwrite the stage the next iteration loads into).

## Applicable Scenarios
- the target is sm_80+ with cp.async
- the shared-memory tile fits at least two stages
- the loop has independent tile iterations
- global loads are coalesced but latency-bound

## Code Example

```cuda
// Tiled GEMM: shared-memory tiling + double buffering + cp.async multi-stage (sm_80+).
#include <cuda_pipeline.h>

#define TILE_M 128   // shared_memory_tiling: tile shapes chosen for reuse
#define TILE_N 128
#define TILE_K 32
#define STAGES 3     // double_buffering is STAGES=2; 3-5 stages hide deeper latency

__global__ void gemm_tiled_double_cpasync(float* C, const float* A, const float* B,
                                          int M, int N, int K) {
    // shared_memory_tiling: tiles resident in smem, reused K/TILE_K times
    // 4-3 stages x 128x32 fp32 tiles = 96-128 KB total > 48 KB static cap: these
    // MUST be dynamic shared memory. Host side (before first launch):
    //   cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, BYTES);
    //   kernel<<<grid, block, BYTES>>>(...)
    // See strategies/dynamic_smem_opt_in.md.
    extern __shared__ float smem[];
    auto sA = reinterpret_cast<float(*)[TILE_M][TILE_K]>(smem);                              // [STAGES][TILE_M][TILE_K]
    auto sB = reinterpret_cast<float(*)[TILE_K][TILE_N]>(smem + STAGES * TILE_M * TILE_K);   // [STAGES][TILE_K][TILE_N]

    // Prologue: preload the first STAGES tiles (cp.async, no register round trip)
    #pragma unroll
    // Prologue: prefetch only STAGES-1 tiles — buffer (k+STAGES-1)%STAGES is the
    // WRITER while k%STAGES%... see the steady-state loop; preloading all STAGES
    // tiles would still be fine for index algebra, but prefetching STAGES-1 makes
    // the steady-state issue index k+STAGES-1 land on a free buffer (the classic
    // overwrite-before-consume race is issuing into the buffer about to be read).
    for (int s = 0; s < STAGES - 1; s++) {
        __pipeline_memcpy_async(&sA[s][0][0], &A[blockIdx.y * TILE_M * K + s * TILE_K],
                                sizeof(float) * TILE_M * TILE_K);
        __pipeline_memcpy_async(&sB[s][0][0], &B[s * TILE_K * N + blockIdx.x * TILE_N],
                                sizeof(float) * TILE_K * TILE_N);
        __pipeline_commit();
    }

    float acc[TILE_M / 32][TILE_N / 32] = {0};

    for (int k = 0; k < K / TILE_K; k++) {
        if (k + STAGES - 1 < K / TILE_K) {   // double_buffering: load next tile now
            int s = (k + STAGES - 1) % STAGES;   // NOT (k+STAGES)%STAGES == k%STAGES:
                                                 // that is the buffer compute is READING
            __pipeline_memcpy_async(&sA[s][0][0], &A[blockIdx.y * TILE_M * K + (k + STAGES - 1) * TILE_K],
                                    sizeof(float) * TILE_M * TILE_K);
            __pipeline_memcpy_async(&sB[s][0][0], &B[(k + STAGES - 1) * TILE_K * N + blockIdx.x * TILE_N],
                                    sizeof(float) * TILE_K * TILE_N);
        }
        __pipeline_commit();

        // cp_async_pipelining handoff: wait for the current tile, not the whole pipeline
        __pipeline_wait_prior(STAGES - 2);   // keep STAGES-2 newest groups in flight; tile k's group must be DONE
        __syncthreads();

        // Compute from the current stage; the stage index replaces the buffer toggle
        mma_compute(acc, sA[k % STAGES], sB[k % STAGES]);
        __syncthreads();   // current stage is safe to overwrite by the load above
    }
    // epilogue: write acc to C ...
}
```

## References
- CUTLASS `include/cutlass/gemm/collective/sm80_mma_multistage.hpp` (multi-stage cp.async mainloop)
- CUTLASS `include/cutlass/transform/threadblock/predicated_tile_iterator.h` (tile iterator)
- Member strategy docs: strategies/shared_memory_tiling.md, strategies/double_buffering.md, strategies/cp_async_pipelining.md
