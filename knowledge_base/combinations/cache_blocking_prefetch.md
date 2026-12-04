# cache_blocking_prefetch

## Overview
<!-- TODO: risk profile stats pending from user -->
- Members (in application order): cache_blocking_algorithms -> prefetching_strategies -> double_buffering
- Target architecture: all
- Bottleneck type: memory latency (repeated tile reads are not hidden by L1/L2)

## Principle
Cache blocking creates a tile that fits L1/L2; prefetching issues the next tile's loads while the current tile computes; double buffering holds two tile buffers so the load of tile k+1 overlaps the math of tile k. Size the three together: the tile must fit the target cache level, the prefetch distance must cover memory latency, and the double buffer must not drop occupancy.

CUTLASS realizes the stack in `include/cutlass/gemm/threadblock/mma_multistage.h` (shared-memory operand tiles) and `include/cutlass/transform/threadblock/predicated_tile_iterator.h` (tile iteration and prefetch distance).

## Applicable Scenarios
- stencil or GEMM-like loops whose reuse exceeds the L1 working set
- `long_scoreboard` stalls dominate while DRAM throughput stays below peak
- the tile working set fits in L2 but not in registers or shared memory
- a prefetch distance can cover the load latency

## Code Example
```cuda
#define TILE 256
#define HALO 2

// [cache_blocking_algorithms] each tile is reused from shared memory.
// [prefetching_strategies] the next tile is loaded before the current one is computed.
// [double_buffering] two shared buffers alternate so the load overlaps the compute.
__global__ void stencil_blocked(const float* __restrict__ in,
                                float* __restrict__ out,
                                int n, int tiles_per_block) {
    __shared__ float buf[2][TILE + 2 * HALO];
    const int tid = threadIdx.x;
    const int first = blockIdx.x * tiles_per_block;

    auto load = [&](int tile, int slot) {
        int base = (first + tile) * TILE;
        for (int r = 0; r < TILE + 2 * HALO; r += blockDim.x) {
            int j = r + tid;
            if (j < TILE + 2 * HALO) {
                int idx = base + j - HALO;
                buf[slot][j] = (idx >= 0 && idx < n) ? in[idx] : 0.f;
            }
        }
    };

    load(0, 0);
    __syncthreads();

    for (int tile = 0; tile < tiles_per_block; ++tile) {
        int slot = tile & 1;
        if (tile + 1 < tiles_per_block) load(tile + 1, slot ^ 1);
        int base = (first + tile) * TILE;
        if (base + tid < n) {
            float s = 0.f;
            #pragma unroll
            for (int k = -HALO; k <= HALO; ++k) s += buf[slot][tid + HALO + k];
            out[base + tid] = s;
        }
        __syncthreads();
    }
}
```

## References
- CUDA C Programming Guide: Device Memory Accesses, cache blocking; CUDA C Best Practices Guide: prefetching and loop unrolling.
- CUTLASS `include/cutlass/gemm/threadblock/mma_multistage.h` (shared-memory tile reuse)
- CUTLASS `include/cutlass/transform/threadblock/predicated_tile_iterator.h` (tile prefetch iterators)
- Member strategy docs: strategies/cache_blocking_algorithms.md, strategies/prefetching_strategies.md, strategies/double_buffering.md
