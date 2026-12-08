# shared_memory_blocking

## Overview
- Target architecture: all (dynamic shared memory above 48 KB requires opt-in on all archs; TMA-based blocking is sm_90+)
- Applicable SM: all
- Bottleneck type: memory latency / memory bandwidth (repeated global-memory access to a reusable tile)

## Principle

Global memory latency is hundreds of cycles, while shared memory latency is tens of cycles and its bandwidth is supplied by the SM rather than DRAM. When a block of threads reads the same data element more than once, serving every read from global memory repeats both the latency and the DRAM traffic.

Shared-memory blocking (tiling) changes that reuse point:

- The block cooperatively loads one tile from global memory into shared memory with coalesced accesses.
- A barrier makes the tile visible to every thread.
- All repeated reads of that tile are served from shared memory; the global-memory latency is paid once per tile instead of once per use.
- For GEMM, the global traffic drops from O(N^3) to O(N^2 / TILE): each A tile and B tile is fetched once per output tile instead of once per output element.

The tile size is a resource tradeoff. Larger tiles increase reuse but consume shared memory and reduce the number of resident blocks; the optimal tile is the largest one that still leaves enough warps to hide the remaining latency. A GEMM mainloop builds on exactly this structure: shared-memory operand tiles are allocated for one k-block, and the sm_80+ multi-stage version extends the same tile into a pipeline. On sm_90+, TMA performs the global-to-shared tile copy asynchronously with an mbarrier completion.

## Applicable Scenarios

- The kernel reads each input element more than once (GEMM, convolution, stencil, reduction with reuse).
- NCU shows `long_scoreboard` stalls while Memory Throughput is below peak: the cost is latency, not DRAM saturation.
- The access pattern is regular enough to partition into tiles.
- The tile fits in shared memory without dropping occupancy below the latency-hiding threshold.
- Global loads are coalesced but repeated, so caching the tile on-chip removes redundant traffic.

## Implementation Notes

1. Choose the tile shape from the reuse pattern: GEMM uses `(BLK_M, BLK_K)` and `(BLK_N, BLK_K)`; stencils use a halo-inclusive tile.
2. Size the tile so `smem_per_block * blocks_per_sm` leaves enough warps; query occupancy after choosing the tile.
3. Load the tile cooperatively with coalesced accesses; each thread loads one or more consecutive elements along the contiguous dimension.
4. Insert the barrier after the load and before the tile is overwritten in the next iteration; a second barrier is required before reusing the buffer.
5. Handle boundaries with predicated loads or zero-padding; do not read past the global array.
6. For multi-stage pipelines, use distinct stage buffers and asynchronous copies instead of a full block barrier per tile.
7. For dynamic shared memory, call `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)` before launch.

## Code Example

```cuda
// Basic GEMM with shared memory blocking (C = A * B)
#define TILE_M 32
#define TILE_N 32
#define TILE_K 32

__global__ void gemm_shared(float* C, const float* A, const float* B,
                            int M, int N, int K) {
    int row = blockIdx.y * TILE_M + threadIdx.y;
    int col = blockIdx.x * TILE_N + threadIdx.x;

    __shared__ float sA[TILE_M][TILE_K];
    __shared__ float sB[TILE_K][TILE_N];

    float sum = 0.0f;

    for (int k = 0; k < K; k += TILE_K) {
        // Cooperatively load A's tile (TILE_M x TILE_K)
        if (row < M && k + threadIdx.x < K)
            sA[threadIdx.y][threadIdx.x] = A[row * K + k + threadIdx.x];
        else
            sA[threadIdx.y][threadIdx.x] = 0.0f;

        // Cooperatively load B's tile (TILE_K x TILE_N)
        if (k + threadIdx.y < K && col < N)
            sB[threadIdx.y][threadIdx.x] = B[(k + threadIdx.y) * N + col];
        else
            sB[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();   // wait for the tile load to finish

        // Compute on shared memory (low latency)
        #pragma unroll
        for (int i = 0; i < TILE_K; i++)
            sum += sA[threadIdx.y][i] * sB[i][threadIdx.x];

        __syncthreads();   // wait until all reads finish before overwriting shared next round
    }

    if (row < M && col < N)
        C[row * N + col] = sum;
}

// Launch: blockDim = (TILE_N, TILE_M)
dim3 block(TILE_N, TILE_M);
dim3 grid((N + TILE_N - 1) / TILE_N, (M + TILE_M - 1) / TILE_M);
gemm_shared<<<grid, block>>>(C, A, B, M, N, K);
```

## Caveats

- Static shared memory is capped at 48 KB per block; larger tiles need dynamic shared memory and the opt-in attribute.
- The tile must be large enough to amortize the load, but large enough tiles reduce occupancy; both limits matter.
- A missing barrier before overwriting the tile is a race, and a missing barrier after the load is also a race.
- Tiles that do not divide the matrix require predication; padding with zeros must not change the accumulation.
- Shared-memory bank conflicts can consume the bandwidth the tile was meant to save; pad or swizzle the row pitch when needed.
- TMA-based blocking changes the synchronization model: the mbarrier arrival must cover the whole tile, not one thread's slice.

## Runtime Pitfalls

- **Second barrier missing before the next tile load** — one warp starts overwriting `As`/`Bs` while another still reads the previous tile; the kernel runs to completion with wrong results. Keep the load -> sync -> compute -> sync sequence and test with a tile count greater than one.
- **Barrier reached by only part of the block** — a conditional `__syncthreads()` in a divergent branch deadlocks the block; the launch eventually fails with `cudaErrorLaunchTimeout (702)` or `cudaErrorLaunchFailure (719)`. Place the barrier outside divergent control flow.
- **Static tile above 48 KB** — `__shared__ float tile[128][128]` exceeds the static limit and fails to compile or to launch with `cudaErrorLaunchOutOfResources (701)`. Switch to extern dynamic shared memory and set `cudaFuncAttributeMaxDynamicSharedMemorySize`.
- **Boundary load reads past the matrix** — a tile whose origin is near the edge loads `A[row * K + k0 + threadIdx.x]` without the `row < M` / `k0 + threadIdx.x < K` guard, raising `cudaErrorIllegalAddress (700)`. Predicate every tile load and zero-fill the halo.
- **Dynamic shared memory size mismatch** — the launch's dynamic smem argument is smaller than the kernel's indexing assumes, so threads write past the allocation and corrupt other blocks' data or fault. Pass the exact tile bytes and query occupancy with the same size.

## References

- CUDA C++ Programming Guide §8.3 "Shared Memory" (latency, bandwidth, bank conflicts) and §10.5 "Occupancy"
- CUTLASS `include/cutlass/gemm/threadblock/mma_multistage.h` and `include/cutlass/gemm/threadblock/mma_base.h` (shared-memory operand tiles)
- CUTLASS `include/cutlass/gemm/collective/sm80_mma_multistage.hpp` (multi-stage shared-memory mainloop)
- CUTLASS `include/cute/arch/copy_sm90_tma.hpp` (asynchronous global-to-shared tile copy on sm_90+)
