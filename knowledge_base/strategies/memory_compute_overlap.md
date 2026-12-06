# memory_compute_overlap

## Overview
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
// Double-buffered copy/compute overlap with cp.async (sm_80+).
// Compile with: nvcc -arch=sm_80 (or higher)
#include <cuda_pipeline.h>

constexpr int THREADS = 256;
constexpr int VEC = 4;               // one 16-byte chunk per thread
constexpr int TILE = THREADS * VEC;  // floats per stage buffer
constexpr int TILES_PER_BLOCK = 8;

__global__ void __launch_bounds__(THREADS) overlap_transform(
    const float* __restrict__ in, float* __restrict__ out, int n) {
    __shared__ __align__(16) float buf[2][TILE];

    const int n_tiles = n / TILE;  // assumes n is a multiple of TILE
    const int first = blockIdx.x * TILES_PER_BLOCK;
    const int last = (first + TILES_PER_BLOCK < n_tiles)
                         ? first + TILES_PER_BLOCK : n_tiles;
    if (first >= n_tiles) return;

    const int off = threadIdx.x * VEC;

    // Prologue: start the first copy and commit it as group 0.
    __pipeline_memcpy_async(&buf[0][off], &in[first * TILE + off], 16);
    __pipeline_commit();

    for (int t = first; t < last; ++t) {
        const int cur = (t - first) & 1;  // buffer being computed
        const int nxt = cur ^ 1;          // buffer being filled

        // Start the next tile's copy before computing: the copy engine runs
        // while the ALUs process the current buffer.
        if (t + 1 < last)
            __pipeline_memcpy_async(&buf[nxt][off], &in[(t + 1) * TILE + off], 16);
        __pipeline_commit();       // one commit per tile, also in the drain phase
        __pipeline_wait_prior(1);  // the current tile's copy has landed
        __syncthreads();           // wait_prior is per-thread; expose the tile

        // Compute on buf[cur] while the copy into buf[nxt] is still in flight.
        float4 v = *reinterpret_cast<const float4*>(&buf[cur][off]);
        v.x = v.x * v.x + 1.0f;
        v.y = v.y * v.y + 1.0f;
        v.z = v.z * v.z + 1.0f;
        v.w = v.w * v.w + 1.0f;
        *reinterpret_cast<float4*>(&out[t * TILE + off]) = v;

        __syncthreads();  // buf[cur] may now be refilled on the next iteration
    }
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
- Source anchor: CUDA C++ Programming Guide §10.27 "Asynchronous Data Copies". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/gemm/collective/sm80_mma_multistage.hpp`.
