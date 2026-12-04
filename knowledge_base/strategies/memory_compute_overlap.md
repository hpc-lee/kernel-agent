# memory_compute_overlap

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: sm_80+ (hardware-accelerated `cp.async`); all (software pipelining)
- Bottleneck type: mixed compute + memory (hybrid bound)

## Principle

When a kernel is neither fully memory-bound nor fully compute-bound, **overlapping computation and
memory access** can improve hardware utilization. The core idea: while computing on the current
data, asynchronously load the next batch, so the memory units and the compute units work in parallel.

Common implementation approaches:

1. **Double buffering**: use two shared memory buffers; one is used for compute while the other is
   loaded with the next batch. Their roles swap when switching.

2. **`cp.async` multi-stage pipelines** (sm_80+): use the `cp.async` instruction with `commit_group` /
   `wait_group` to build a 3-5 stage pipeline, deeply overlapping compute with loads and better
   hiding global memory latency.

3. **Software prefetch + loop unrolling**: use cache-hint loads (e.g., `__ldcs`, the streaming load
   that bypasses L1 retention) or early loads with manual unrolling, so the compiler can schedule
   independent load instructions.

This overlap is most effective when the arithmetic intensity (FLOPs / Byte) is near the balance point.

## Applicable Scenarios

- Iterative tiled algorithms (GEMM, convolution, attention, stencil)
- NCU shows neither compute nor memory saturated (mixed bottleneck)
- The current implementation is single-stage: "load the whole tile, then compute"
- Each iteration's compute volume is large enough (to cover the load latency)

## Implementation Notes

1. Analyze the arithmetic intensity of the algorithm and confirm it is in the hybrid region
2. Allocate N buffer stages (shared memory), typically 2-5
3. Use a loop pipeline structure:
   ```
   prologue: preload the first N-1 tiles
   main loop:
     load tile k+N-1 (asynchronously)
     wait for tile k to be ready
     compute tile k
   epilogue: process the remaining tiles
   ```
4. On sm_80+, prefer `cp.async` + `cuda::pipeline` for a hardware-accelerated pipeline
5. On older architectures, use ordinary loads + `__syncthreads()` buffer switching for a software double buffer
6. Tune the number of pipeline stages to balance shared memory usage against latency hiding

## Code Example

```cuda
// Double buffering + cp.async pipeline (sm_80+)
#include <cuda_pipeline.h>

#define TILE_M 128
#define TILE_N 128
#define TILE_K 32
#define STAGES 4

// Cooperative 16-byte cp.async copy of a [ROWS][COLS] tile with leading dimension LD.
template <typename T, int ROWS, int COLS>
__device__ __forceinline__ void cp_async_tile(T* dst, const T* src, int ld) {
    constexpr int VEC = 16 / sizeof(T);
    for (int r = 0; r < ROWS; ++r) {
        for (int c = threadIdx.x * VEC; c < COLS; c += blockDim.x * VEC) {
            __pipeline_memcpy_async(dst + r * COLS + c, src + r * ld + c,
                                    sizeof(T) * VEC);
        }
    }
}

__global__ void gemm_pipelined(float* C, const float* A, const float* B,
                               int M, int N, int K) {
    __shared__ float sA[STAGES][TILE_M][TILE_K];
    __shared__ float sB[STAGES][TILE_K][TILE_N];

    // Prologue: preload the first STAGES-1 tiles
    #pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        int k = s;
        cp_async_tile<float, TILE_M, TILE_K>(
            &sA[s][0][0], A + (blockIdx.x * TILE_M) * K + k * TILE_K, K);
        cp_async_tile<float, TILE_K, TILE_N>(
            &sB[s][0][0], B + (k * TILE_K) * N + blockIdx.y * TILE_N, N);
        __pipeline_commit();
    }

    float acc[TILE_M / 32][TILE_N / 32] = {0};

    for (int k = 0; k < K / TILE_K; k++) {
        // Preload the next tile (advance the pipeline)
        if (k + STAGES - 1 < K / TILE_K) {
            int s_next = (k + STAGES - 1) % STAGES;
            int k_next = k + STAGES - 1;
            cp_async_tile<float, TILE_M, TILE_K>(
                &sA[s_next][0][0],
                A + (blockIdx.x * TILE_M) * K + k_next * TILE_K, K);
            cp_async_tile<float, TILE_K, TILE_N>(
                &sB[s_next][0][0],
                B + (k_next * TILE_K) * N + blockIdx.y * TILE_N, N);
        }
        // Always commit: keeps exactly STAGES groups in flight, so the wait below
        // always blocks until the current tile is ready, including in the drain
        // phase (a group with no copies completes immediately)
        __pipeline_commit();

        // Wait for the current tile to be ready
        __pipeline_wait_prior(STAGES - 2);  // tile k is the oldest in flight
        __syncthreads();

        // Compute the current tile (overlaps with loading the next tile)
        int s_cur = k % STAGES;
        mma_compute(acc, sA[s_cur], sB[s_cur]);

        __syncthreads();
    }

    // Write back the results...
}
```

## Caveats

- Multi-stage pipelining increases shared memory usage (one buffer per stage), which can lower occupancy
- More pipeline stages is not always better; 3-4 stages are usually enough to hide global memory latency
- `cp.async` requires sm_80+, so compile with `-arch=sm_80` or higher
- Each iteration must have enough compute volume, otherwise pipeline switching overhead dominates
- Boundary handling: the last few tiles need special treatment (no more data to prefetch);
  make sure the drain phase still waits for the in-flight tiles before computing them
- Correct synchronization barriers are required to guarantee data visibility across pipeline stages

## Runtime Pitfalls

- **Wait without a following `__syncthreads()`** — `__pipeline_wait_prior` orders only the calling thread's own async copies, so other warps can still be waiting on theirs when compute starts and read a partially filled tile. Fix/check: follow every wait with `__syncthreads()` before any thread consumes the shared tile.
- **Skipped commits in the drain phase** — If `__pipeline_commit()` is omitted when no next tile exists, the in-flight group count shrinks and `__pipeline_wait_prior(STAGES - 1)` stops blocking, so the last tiles are computed before their copies land. Fix/check: commit an empty group every iteration to keep the group count constant.
- **Every thread copying the whole tile** — Calling `__pipeline_memcpy_async` with the full tile size from all threads duplicates the copy per thread, and per-thread copies larger than the instruction limit fall back to synchronous loads; the result is redundant traffic with no overlap. Fix/check: partition the tile so each thread issues one small aligned `cp.async`, and confirm LDGSTS appears in SASS.
- **Pipeline exceeds the shared-memory budget** — Multiple float stages for both A and B can pass the default static limit (compile error), and the equivalent dynamic allocation fails at launch with cudaErrorInvalidValue (1) until the opt-in size is raised. Fix/check: compute the exact stage footprint, reduce STAGES, or call `cudaFuncSetAttribute` for dynamic shared memory.
- **cp.async silently downgraded** — On a target below sm_80, or with an unaligned or oversized copy, `__pipeline_memcpy_async` degrades to a synchronous copy: the pipeline serializes and performance drops with no API error. Fix/check: compile for sm_80+, keep copies small and aligned, and verify the async path in SASS/NCU.
- **Accumulator tile truncated by integer division** — `float acc[TILE_M / 32][TILE_N / 32]` silently drops trailing rows or columns when a tile dimension is not a multiple of the warp tile, so those output elements are never accumulated. Fix/check: assert divisibility or round the dimensions up and mask the extra lanes.

## References

- CUDA C++ Programming Guide §10.27 "Asynchronous Data Copies"
- CUDA C++ Programming Guide §10.28 "Asynchronous Data Copies using cuda::pipeline"
- CUDA C++ Best Practices Guide §10.2.3.4 "Asynchronous Copy from Global Memory to Shared Memory"
- PTX ISA: `cp.async`, `cp.async.commit_group`, `cp.async.wait_group` instructions
