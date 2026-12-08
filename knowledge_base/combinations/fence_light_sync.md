# fence_light_sync

## Overview
- Members (in application order): reduce_synchronization_frequency -> warp_level_synchronization -> cooperative_groups
- Target architecture: all
- Applicable SM: all
- Bottleneck type: memory fence / synchronization (fences and block barriers serialize the hot loop)

## Principle
A fence or barrier is a scalability tax: `__syncthreads()` drains every warp in the block,
and a device-scope fence orders all memory operations for the issuing thread. A kernel that
fences per element pays that tax on every iteration even when only a small handoff needs
ordering.

`reduce_synchronization_frequency` changes the granularity first: accumulate a tile of
updates in registers or shared memory and publish the tile with one fence, instead of one
fence per update. It also removes fences that protect nothing: a `__threadfence()` is only
needed when another thread or the host must observe the write, and a `__syncthreads()` is
only needed when the data crosses warps.

`warp_level_synchronization` then narrows the remaining handoffs to the warp:
`__syncwarp()` and `__shfl_sync()` order and exchange values inside one warp without
involving the other warps, and a producer/consumer warp pair can use mbarrier phase waits
instead of a block-wide barrier. The rule is to synchronize at the smallest scope that
actually communicates: lane, warp, block, cluster, grid, in that order.

`cooperative_groups` expresses that scope explicitly: `cg::this_thread_block().sync()`,
`cg::tiled_partition<32>(block).sync()`, and `cg::this_grid().sync()` make the intended scope
visible in the code and let the compiler avoid a stronger barrier than necessary. A grid sync
is only available from a cooperative launch and is only appropriate when a real global phase
boundary exists; otherwise it is the most expensive option in the chain.

Measure with NCU's `stall_barrier` / `stall_membar` reasons and the
`smsp__warp_issue_stalled_barrier` counters; the goal is fewer stalls per unit of work, not
simply fewer barrier instructions.

## Applicable Scenarios
- NCU reports barrier or memory-fence stalls on the hot path
- the kernel uses `__syncthreads()` or `__threadfence()` inside a loop over elements or tiles
- producer/consumer work is partitioned by warp, but the handoff still uses a block barrier
- a grid-wide phase boundary is real (multi-kernel reduction, iterative solver) and the launch
  can use cooperative groups

## Code Example
```cuda
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

// Before: one fence and one block barrier per element.
__global__ void publish_each(float* out, float* flag, int n) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        out[i] = 1.0f;
        __threadfence();      // ordered per element
        __syncthreads();      // block-wide barrier per element
    }
    if (threadIdx.x == 0) flag[blockIdx.x] = 1.0f;
}

// After: batch the tile, fence once per thread, publish once per block.
__global__ void publish_tile(float* out, float* flag, int n) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        out[i] = 1.0f;

    // [reduce_synchronization_frequency] one fence and one barrier per tile.
    // Each thread fences its own stores; the barrier then makes the whole
    // block's stores visible before the flag is published.
    __threadfence();
    __syncthreads();

    // [cooperative_groups] the block scope is explicit.
    cg::thread_block block = cg::this_thread_block();
    if (block.thread_rank() == 0) flag[blockIdx.x] = 1.0f;
}

// Warp-local reduction: no block barrier at all. out has one slot per warp.
__global__ void warp_handoff(float* out, const float* in, int n) {
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = (i < n) ? in[i] : 0.0f;

    // [warp_level_synchronization] exchange within the warp only
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    if (lane == 0)
        out[blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5)] = v;
}
```

## References
- Member strategy docs: strategies/reduce_synchronization_frequency.md, strategies/warp_level_synchronization.md, strategies/cooperative_groups.md
- CUDA C++ Programming Guide §10.6 "Synchronization Functions" (`__syncthreads`, `__syncwarp`, `__threadfence`)
- CUDA C++ Programming Guide §10.22 "Warp Shuffle Functions"
- Cooperative Groups documentation: `thread_block`, `tiled_partition`, `grid_group`
