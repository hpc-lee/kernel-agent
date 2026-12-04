# shared_memory_blocking

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: all (dynamic shared memory above 48 KB requires opt-in on all archs; TMA-based blocking is sm_90+)
- Bottleneck type: memory latency / memory bandwidth (repeated global-memory access to a reusable tile)

## Principle

Global memory latency is hundreds of cycles, while shared memory latency is tens of cycles and its bandwidth is supplied by the SM rather than DRAM. When a block of threads reads the same data element more than once, serving every read from global memory repeats both the latency and the DRAM traffic.

Shared-memory blocking (tiling) changes that reuse point:

- The block cooperatively loads one tile from global memory into shared memory with coalesced accesses.
- A barrier makes the tile visible to every thread.
- All repeated reads of that tile are served from shared memory; the global-memory latency is paid once per tile instead of once per use.
- For GEMM, the global traffic drops from O(N^3) to O(N^2 / TILE): each A tile and B tile is fetched once per output tile instead of once per output element.

The tile size is a resource tradeoff. Larger tiles increase reuse but consume shared memory and reduce the number of resident blocks; the optimal tile is the largest one that still leaves enough warps to hide the remaining latency. CUTLASS builds its GEMM mainloops on exactly this structure: `include/cutlass/gemm/threadblock/mma_multistage.h` and `include/cutlass/gemm/threadblock/mma_base.h` allocate shared-memory operand tiles, and the sm_80+ collective (`include/cutlass/gemm/collective/sm80_mma_multistage.hpp`) extends the same tile into a multi-stage pipeline. On sm_90+, TMA (`include/cute/arch/copy_sm90_tma.hpp`) performs the global-to-shared tile copy asynchronously with an mbarrier completion.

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
#define TILE 16

__global__ void gemm_tiled(const float* __restrict__ A,
                           const float* __restrict__ B,
                           float* __restrict__ C,
                           int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.f;

    for (int k0 = 0; k0 < K; k0 += TILE) {
        As[threadIdx.y][threadIdx.x] =
            (row < M && k0 + threadIdx.x < K) ? A[row * K + k0 + threadIdx.x] : 0.f;
        Bs[threadIdx.y][threadIdx.x] =
            (col < N && k0 + threadIdx.y < K) ? B[(k0 + threadIdx.y) * N + col] : 0.f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();   // protect the buffers before the next load
    }

    if (row < M && col < N) C[row * N + col] = acc;
}

// Launch: dim3 block(TILE, TILE); dim3 grid(ceil(N/TILE), ceil(M/TILE));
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
