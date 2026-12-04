# multi_stage_software_pipeline

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: sm_80+ (with `cp.async` hardware asynchronous copies); sm_70 can emulate in software
- Bottleneck type: memory latency / insufficient compute-load overlap (loads and compute are serial; pipeline depth too shallow)

## Principle

In iterative algorithms such as tiled matrix multiplication, each iteration loads data from global
memory into shared memory and then computes. If loading and computing execute serially, the compute
units idle during the load and memory latency is fully exposed.

**Multi-stage software pipelining** maintains multiple in-flight data tiles so that the compute of
stage k overlaps in time with the loads of stages k+1, k+2, ... Each pipeline stage holds an
independent shared memory buffer, and data "flows" through the stages:

```
time →
Stage 0: [load tile0] [compute tile0] [store tile0]
Stage 1:           [load tile1] [compute tile1] [store tile1]
Stage 2:                     [load tile2] [compute tile2] [store tile2]
```

Typically 3-5 stages are used. More stages hide latency better but consume more shared memory
(each stage needs its own A/B tile buffer).

The `cp.async` instruction (sm_80+) is the ideal tool for multi-stage pipelining: the asynchronous
copy runs on dedicated hardware engines and does not occupy thread issue slots. Combined with
`commit_group` / `wait_group` (or the high-level `cuda::pipeline`), the pipeline progress can be
controlled precisely.

## Applicable Scenarios

- Iterative tiled algorithms (GEMM, convolution, attention, sparse matrix multiplication, etc.)
- Each iteration must load a tile from global memory into shared memory
- NCU shows a high "Memory Latency" stall share, or compute throughput below peak
- Regular (contiguous/aligned) access patterns suitable for asynchronous bulk copies
- A single stage or double buffering (2 stages) is no longer enough to hide memory latency

## Implementation Notes

1. Determine the number of pipeline stages (STAGES):
   - Usually 3-5; GEMM on A100/H100 commonly uses 3-4
   - Limited by shared memory capacity (one buffer per stage)
   - Too many stages add no benefit (the gain saturates once latency is fully hidden)
2. Allocate multi-stage shared memory buffers:
   - A tile: `sA[STAGES][BLOCK_M][BLOCK_K]`
   - B tile: `sB[STAGES][BLOCK_K][BLOCK_N]`
3. Pipeline fill (prologue): preload the first STAGES tiles
4. Main loop: each iteration does three things
   - Wait for the current tile to be ready (`__pipeline_wait_prior(STAGES - 1)` / `wait_group N`)
   - Compute with the current tile
   - Start the asynchronous load of the next tile (into `stage = (k + STAGES) % STAGES`),
     and `__pipeline_commit()` / `commit_group` to mark the end of a group
5. Pipeline drain (epilogue): the last STAGES-1 loaded-but-uncomputed tiles must still wait for
   their in-flight loads; committing an (empty) group every iteration keeps the group count
   constant so `wait_prior(STAGES - 1)` always blocks on the current tile
6. Prefer `cuda::pipeline` (`<cuda/pipeline>`) or the `__pipeline_*` builtins:
   - Type-safe and manages cp.async groups automatically
   - Supports producer-consumer patterns and barrier synchronization

## Code Example

```cuda
// Multi-stage asynchronous copy pipeline GEMM (sm_80+, using __pipeline_* builtins)
#include <cuda_pipeline.h>

#define BLOCK_M 128
#define BLOCK_N 128
#define BLOCK_K 32
#define STAGES 3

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

__global__ void multistage_pipelined_gemm(
    const half* __restrict__ A,
    const half* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
) {
    __shared__ half sA[STAGES][BLOCK_K][BLOCK_M];
    __shared__ half sB[STAGES][BLOCK_K][BLOCK_N];

    // === Prologue: preload the first STAGES tiles ===
    #pragma unroll
    for (int s = 0; s < STAGES && s * BLOCK_K < K; s++) {
        // Each thread issues its own aligned 16-byte chunks.
        cp_async_tile<half, BLOCK_K, BLOCK_M>(
            &sA[s][0][0], A + (s * BLOCK_K) * M + blockIdx.y * BLOCK_M, M);
        cp_async_tile<half, BLOCK_K, BLOCK_N>(
            &sB[s][0][0], B + (s * BLOCK_K) * N + blockIdx.x * BLOCK_N, N);
        __pipeline_commit();
    }

    int k_tiles = (K + BLOCK_K - 1) / BLOCK_K;

    // === Main loop: compute the current tile + preload the next tile ===
    for (int k = 0; k < k_tiles; k++) {
        // Wait until the current stage's data is ready
        // (groups earlier than the last STAGES-1 commits have completed)
        __pipeline_wait_prior(STAGES - 2);  // tile k is the oldest in flight
        __syncthreads();  // make the shared memory data visible to all threads in the block

        int cur_stage = k % STAGES;

        // Compute with sA[cur_stage] / sB[cur_stage]
        compute_block(sA[cur_stage], sB[cur_stage], ...);

        __syncthreads();

        // Start the asynchronous load of the next tile (into the next stage's buffer)
        int next_k = k + STAGES;
        if (next_k < k_tiles) {
            int next_stage = next_k % STAGES;
            cp_async_tile<half, BLOCK_K, BLOCK_M>(
                &sA[next_stage][0][0],
                A + (next_k * BLOCK_K) * M + blockIdx.y * BLOCK_M, M);
            cp_async_tile<half, BLOCK_K, BLOCK_N>(
                &sB[next_stage][0][0],
                B + (next_k * BLOCK_K) * N + blockIdx.x * BLOCK_N, N);
        }
        // Always commit: keeps exactly STAGES groups in flight, so the wait at the
        // top of the next iteration always blocks until the current tile is ready,
        // including in the drain phase (an empty group completes immediately)
        __pipeline_commit();
    }
}
```

## Caveats

- **Shared memory footprint**: each pipeline stage needs an independent shared memory buffer;
  larger STAGES directly lowers occupancy, so weigh the tradeoff
- **Pipeline depth choice**: too few stages cannot hide latency; too many waste shared memory.
  Rule of thumb: stages ≈ memory latency / per-step compute time, typically 3-5 is enough
- **Synchronization correctness**: each stage's buffer must be correctly synchronized between
  "write" and "read":
  - `wait_prior` guarantees the asynchronous copies completed
  - `__syncthreads()` guarantees visibility to all threads in the block
  - In the drain phase (no more tiles to prefetch), keep committing so the wait still
    covers the last in-flight tiles; do not skip the wait for them
- **Data alignment**: `cp.async` supports copy sizes of 4, 8, and 16 bytes and requires addresses
  aligned to the copy size. `memcpy_async` falls back to a synchronous (software) copy when the
  size/alignment requirements are not met, losing the hardware acceleration; 128-byte alignment of
  both addresses is recommended for best performance (PG §10.27.6.1)
- **Compilation requirements**: `-arch=sm_80` or higher; `cuda::pipeline` requires including `<cuda/pipeline>`
- Under TMA (Tensor Memory Accelerator, sm_90+), multi-stage pipelining works on the same
  principle but uses the `cp.async.bulk.tensor` instruction together with a tensor map describing
  the multidimensional tile
- Producer-consumer patterns (warp specialization) can be seen as a warp-level division-of-labor
  variant of pipelining; the latency-hiding idea is the same

## Runtime Pitfalls

- **Partial K/M/N tiles read out of bounds** — The pipeline issues full block-sized copies from `blockIdx`-derived offsets without checking matrix extents, so the last tile of a non-multiple dimension reads past the tensor and raises cudaErrorIllegalAddress (700). Fix/check: predicate the copy on the real extents or pad the allocations to the block multiples.
- **Skipped commit in the drain phase** — Committing only when a next tile exists reduces the in-flight group count, so `__pipeline_wait_prior(STAGES - 1)` no longer blocks for the final tiles and they are computed while still in flight. Fix/check: always call `__pipeline_commit()` once per iteration, even for an empty group.
- **Wait without block-wide visibility** — `__pipeline_wait_prior` orders only the issuing thread's copies; without a following `__syncthreads()`, other warps can start computing on a tile whose copies have not completed. Fix/check: keep the wait-then-`__syncthreads()` pair at the top of every main-loop iteration.
- **Whole-tile copy per thread** — Issuing `__pipeline_memcpy_async` with the full A and B tile sizes from every thread duplicates the copies and exceeds the per-instruction size limit, forcing a synchronous fallback that provides no overlap. Fix/check: split each tile into aligned chunks, assign one per thread, and verify LDGSTS in SASS.
- **Stage buffers exceed shared memory** — `STAGES` copies of both A and B tiles can pass the default static limit (compile error) or the default dynamic limit, failing at launch with cudaErrorInvalidValue (1). Fix/check: compute the exact footprint, reduce STAGES or tile size, or opt in with `cudaFuncAttributeMaxDynamicSharedMemorySize`.
- **cp.async alignment fallback** — An odd leading dimension or a row start that is not aligned to the copy size makes the bulk copy ineligible for `cp.async`, so `memcpy_async` silently uses a software copy and the overlap disappears. Fix/check: keep the K stride and tile offsets multiples of the copy size and inspect the generated SASS.

## References

- CUDA C++ Programming Guide §10.28 "Asynchronous Data Copies using cuda::pipeline"
  (`cuda::pipeline` API, single-stage and multi-stage pipeline examples)
- CUDA C++ Programming Guide §10.28.2 "Multi-Stage Asynchronous Data Copies using cuda::pipeline"
  (complete multi-stage pipeline example code and explanation)
- CUDA C++ Programming Guide §10.27 "Asynchronous Data Copies"
  (`memcpy_async` basics and the copy-and-compute pattern)
- PTX ISA: the `cp.async` instruction family, `cp.async.commit_group` / `cp.async.wait_group`
- CUTLASS: `include/cutlass/gemm/threadblock/mma_multistage.h`
  (reference implementation of a multi-stage pipelined GEMM)
