# multi_stage_software_pipeline

## Overview
- Target architecture: sm_80+ (with `cp.async` hardware asynchronous copies); sm_70 can emulate in software
- Applicable SM: all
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
// Four-stage GEMM pipeline built on libcu++ cuda::pipeline (sm_80+).
// Compile with: nvcc -arch=sm_80 (or higher)
#include <cuda/pipeline>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

constexpr int BM = 64, BN = 64, BK = 16, STAGES = 4, NT = 256;
constexpr int ROW_STRIDE = NT / BN;
constexpr int ROWS_PER_THREAD = BM / ROW_STRIDE;

// Per-thread 16-byte cp.async chunk of a [rows][cols] tile; cols and ld are
// multiples of 4 floats and the base pointers are 16-byte aligned.
__device__ __forceinline__ void pipe_copy_tile(
    float* dst, const float* src, int ld, int rows, int cols,
    cuda::pipeline<cuda::thread_scope_block>& pipe) {
    const int chunks_per_row = cols / 4;
    for (int i = threadIdx.x; i < rows * chunks_per_row; i += blockDim.x) {
        const int r = i / chunks_per_row;
        const int c = (i % chunks_per_row) * 4;
        cuda::memcpy_async(dst + r * cols + c, src + r * ld + c,
                           cuda::aligned_size_t<16>(16), pipe);
    }
}

__global__ void __launch_bounds__(NT) gemm_multistage_pipeline(
    const float* __restrict__ A, const float* __restrict__ B,
    float* __restrict__ C, int N, int K) {
    __shared__ __align__(16) float sA[STAGES][BM][BK];
    __shared__ __align__(16) float sB[STAGES][BK][BN];
    __shared__ cuda::pipeline_shared_state<cuda::thread_scope_block, STAGES> pstate;

    cg::thread_block block = cg::this_thread_block();
    cuda::pipeline<cuda::thread_scope_block> pipe =
        cuda::make_pipeline(block, &pstate);

    const int k_tiles = K / BK;  // M, N and K are assumed to be tile multiples

    // Prologue: fill STAGES-1 stages, one producer_commit per stage.
    for (int s = 0; s < STAGES - 1; ++s) {
        pipe.producer_acquire();
        if (s < k_tiles) {
            pipe_copy_tile(&sA[s][0][0], A + blockIdx.y * BM * K + s * BK, K, BM, BK, pipe);
            pipe_copy_tile(&sB[s][0][0], B + s * BK * N + blockIdx.x * BN, N, BK, BN, pipe);
        }
        pipe.producer_commit();
    }

    const int tx = threadIdx.x % BN;
    const int ty = threadIdx.x / BN;
    float acc[ROWS_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i) acc[i] = 0.0f;

    for (int k = 0; k < k_tiles; ++k) {
        // Stage in the next tile, one producer_commit per iteration; an empty
        // commit still completes its stage barrier during the drain phase.
        pipe.producer_acquire();
        const int next = k + STAGES - 1;
        if (next < k_tiles) {
            const int ns = next % STAGES;
            pipe_copy_tile(&sA[ns][0][0], A + blockIdx.y * BM * K + next * BK, K, BM, BK, pipe);
            pipe_copy_tile(&sB[ns][0][0], B + next * BK * N + blockIdx.x * BN, N, BK, BN, pipe);
        }
        pipe.producer_commit();

        pipe.consumer_wait();  // the oldest committed stage is ready
        block.sync();          // make the shared tile visible to the whole block

        const int cs = k % STAGES;
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float b = sB[cs][kk][tx];
            #pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; ++i)
                acc[i] += sA[cs][ty + ROW_STRIDE * i][kk] * b;
        }

        block.sync();             // all reads of stage cs are finished
        pipe.consumer_release();  // hand the stage back to the pipeline
    }

    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i)
        C[(blockIdx.y * BM + ty + ROW_STRIDE * i) * N + blockIdx.x * BN + tx] = acc[i];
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
