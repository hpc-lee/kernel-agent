# shared_memory_tiling

## Overview
- Target architecture: all
- Bottleneck type: memory bandwidth (data reused, repeated global reads)

## Principle

Global memory bandwidth is limited (A100 around 1.5-2 TB/s), while shared memory is a
high-speed on-chip storage on the SM, with bandwidth of several TB/s and very low latency
(about 10-20 cycles).

When the same data is read multiple times in a kernel (e.g., in matrix multiply the same row
of A is reused by many columns of B, or in convolution the same input tile is reused by many
output positions), reading from global memory every time wastes a lot of bandwidth.

The core idea of shared memory tiling:
1. Load the reusable data tile from global memory into shared memory **once**
2. All subsequent repeated accesses go through shared memory
3. When the tile is exhausted, load the next tile

This way each global byte is read once instead of N times (N = reuse count). Memory bandwidth
demand drops from O(reuse count x data size) to O(data size), directly reducing bandwidth
pressure by the reuse factor.

This is one of the highest-return optimizations for bandwidth-bound workloads with data reuse.

## Applicable Scenarios

- The same data is accessed multiple times in the kernel (temporal locality)
- Typical algorithms: matrix multiply (GEMM), convolution, stencil, LU decomposition, matrix transpose
- NCU shows DRAM read traffic far exceeding the algorithmically necessary amount
- Kernels with low arithmetic intensity but potential data reuse

## Implementation Notes

1. **Identify the reuse pattern**: analyze which data is read repeatedly and the reuse factor
2. **Choose the tile size**:
   - Must fit in shared memory capacity: 48 KB per block without an opt-in on most
     architectures; 163 KB per block max on sm_80/87 (A100-class, 164 KB per SM), 99 KB
     on sm_86/89, 227 KB per block on sm_90 (Hopper, 228 KB per SM). Allocations beyond
     48 KB per block must use dynamic shared memory plus a `cudaFuncSetAttribute` opt-in
     (see dynamic_smem_opt_in.md)
   - Larger tiles give higher reuse but use more smem, possibly lowering occupancy
   - Common 2D tiles: 32x32, 64x64, 128x128
3. **Tile load**:
   - Each thread loads several elements of the tile
   - Ensure global memory accesses are coalesced (consecutive and aligned) during the load
   - Use `__syncthreads()` to ensure all threads finish loading before use
4. **Compute phase**: read from shared memory for computation
5. **Boundary handling**: fill with 0 or skip when the tile exceeds the data range
6. **Double buffering / multi-stage pipelining**: overlap load and compute
   (see cp_async_pipelining / double_buffering) to further hide latency
7. **Bank conflict handling**: shared memory access must avoid bank conflicts; padding,
   swizzling, etc. can help

## Code Example

```cuda
// ========== Naive matrix multiply (no tiling, repeated global reads) ==========
__global__ void matmul_naive(float* C, const float* A, const float* B,
                             int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    if (row < M && col < N) {
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
            // A's same row is re-read K times; B's same column is re-read M times
        }
        C[row * N + col] = sum;
    }
}

// ========== Shared memory tiled matrix multiply ==========
#define TILE_SIZE 32

__global__ void matmul_tiled(float* C, const float* A, const float* B,
                             int M, int N, int K) {
    __shared__ float sA[TILE_SIZE][TILE_SIZE];
    __shared__ float sB[TILE_SIZE][TILE_SIZE];

    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;

    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;

    float sum = 0.0f;

    // Iterate over the K dimension tile by tile
    for (int t = 0; t < (K + TILE_SIZE - 1) / TILE_SIZE; t++) {
        // Load sA: A's (TILE_SIZE x TILE_SIZE) tile
        int a_row = by * TILE_SIZE + ty;
        int a_col = t * TILE_SIZE + tx;
        if (a_row < M && a_col < K)
            sA[ty][tx] = A[a_row * K + a_col];
        else
            sA[ty][tx] = 0.0f;

        // Load sB: B's (TILE_SIZE x TILE_SIZE) tile
        int b_row = t * TILE_SIZE + ty;
        int b_col = bx * TILE_SIZE + tx;
        if (b_row < K && b_col < N)
            sB[ty][tx] = B[b_row * N + b_col];
        else
            sB[ty][tx] = 0.0f;

        __syncthreads();  // wait for the whole tile to be loaded

        // Compute with the tile in shared memory
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += sA[ty][k] * sB[k][tx];
        }

        __syncthreads();  // after compute, load the next tile
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}
```

## Caveats

- **__syncthreads placement**: must be after all threads have written smem and before any
  thread reads; all threads must reach the same barrier (sync after divergence deadlocks)
- **Bank conflicts**: in the example above, the `sB[k][tx]` access is a column access and
  causes bank conflicts (threads with the same k access the same bank). Use padding or
  swizzling in practice
- **Tile size vs. occupancy trade-off**: larger tiles use more smem and reduce resident
  blocks. Use `cudaOccupancyMaxActiveBlocksPerMultiprocessor` to find the sweet spot
- **Bounds-check overhead**: tiles exceeding the data range need checks and padding, adding
  instructions. If the data size is a multiple of the tile size, bounds checks can be skipped
- **Multi-level tiling**: for larger reuse scenarios, combine register tiling + smem tiling
  + L2 tiling into a hierarchical storage structure
- **Combine with async copies**: on sm_80+, `cp.async` performs asynchronous global->shared
  copies, overlapping load latency with compute for further gains
- **Read-only data optimization**: read-only tile data can be loaded via texture/read-only
  cache to improve hit rates

## Runtime Pitfalls

- **Barrier inside a bounds check deadlocks** — placing `__syncthreads()` inside `if (row < M && col < N)` makes edge threads skip the barrier while the rest wait, hanging the kernel (cudaErrorLaunchTimeout (702) or an indefinite hang). Fix/check: keep barriers outside all data-dependent conditionals so every thread in the block reaches them.
- **Stale shared data on partial tiles** — when K is not a multiple of TILE_SIZE the last iteration loads only part of sA/sB; without an else zero-fill the remaining entries retain the previous tile's values and the result is wrong. Fix/check: zero-fill out-of-range elements on every iteration or guard the compute loop.
- **Bank conflicts on the column access** — `sB[k][tx]` with TILE_SIZE a multiple of 32 maps all warp lanes to the same bank, serializing shared loads and collapsing throughput while the kernel stays correct. Fix/check: pad the leading dimension or swizzle, and verify bank-conflict counters.
- **Tile growth breaks the launch** — increasing TILE_SIZE enlarges blockDim to TILE_SIZE x TILE_SIZE, so a 64x64 tile requests more threads than the device allows and the launch returns cudaErrorInvalidConfiguration (9); oversized static tiles also exceed the per-block smem limit at compile time, and dynamic ones fail with cudaErrorInvalidValue (1). Fix/check: decouple tile size from block size and clamp blockDim against the device limit.
- **Out-of-range reads on non-multiple dimensions** — removing the `a_col < K` / `b_row < K` guards lets the tile loader read past A or B, raising cudaErrorIllegalAddress (700) (sticky, poisoning the context). Fix/check: keep the guards or pad the allocations; run compute-sanitizer.

## References

- CUDA C++ Programming Guide §10.2.3 "__shared__"
- CUDA C++ Best Practices Guide §10.2.3 "Shared Memory"
- NVIDIA Developer Blog: "Shared Memory Tile Size Considerations"
- Programming Massively Parallel Processors, Chapter 5 "Performance Considerations"
- Source anchor: CUDA C++ Programming Guide §10.2.3 "__shared__". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/gemm/threadblock/mma_multistage.h`.
