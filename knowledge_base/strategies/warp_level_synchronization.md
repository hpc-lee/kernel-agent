# warp_level_synchronization

## Overview
- Target architecture: sm_5.0+ for warp shuffle functions (Programming Guide §10.22); on Volta (sm_70) and later, Independent Thread Scheduling makes explicit `_sync` variants and `__syncwarp()` mandatory; Cooperative Groups requires CUDA 9+
- Applicable SM: all
- Bottleneck type: synchronization overhead (replacing block-level sync with warp-level sync)

## Principle

`__syncthreads()` synchronizes the whole block (hundreds to thousands of threads), and its cost grows with the block size. In many cases, however, data is actually shared only within a warp (32 threads), and no block-wide barrier is needed. Replacing block-level synchronization with warp-level synchronization can significantly cut synchronization overhead.

Warp-level synchronization options:
- **`__syncwarp(mask)`**: synchronizes the set of threads in the warp selected by the mask, guaranteeing memory ordering
- **Warp shuffle functions** (`__shfl_sync` / `__shfl_up_sync` / `__shfl_down_sync` / `__shfl_xor_sync`): exchange data directly between threads of a warp, without shared memory and barriers
- **Cooperative Groups** `cg::tiled_partition<32>(block)`: type-safe warp-group partitioning, combining with algorithms such as `cg::reduce`
- **Implicit warp-wide properties**: threads of one warp execute roughly in lockstep (absent divergence); shared memory writes by one thread are visible to the others after `__syncwarp()` (or even without it on pre-Volta hardware)

Warp-level synchronization costs only tens of cycles, far below the hundreds of cycles of a block-level barrier.

## Applicable Scenarios

- Data sharing/exchange is confined to a warp (e.g., warp-level reduction, scan)
- Code currently uses `__syncthreads()` although only intra-warp data dependencies exist
- Final intra-warp steps of reduction, sorting, transpose, and similar algorithms
- Algorithms whose tile size is exactly one warp or an integer multiple of a warp
- Scenarios where a small barrier + shuffle can replace shared memory + `__syncthreads()`

## Implementation Notes

1. Analyze the actual scope of each `__syncthreads()`: if data exchange only happens between threads of the same warp, downgrade it to warp-level synchronization
2. For simple intra-warp data exchange, prefer the `__shfl_sync` family (register exchange, no shared memory needed)
3. For shared memory + intra-warp synchronization, replace `__syncthreads()` with `__syncwarp(full_mask)`
4. Prefer Cooperative Groups' `cg::tiled_partition<W>(thread_block)` for structured warp-group programming
5. Mind Volta+ Independent Thread Scheduling: even threads of the same warp may not execute in lockstep; always use the explicit `_sync` variants
6. For intra-warp operations involving only part of the warp, pass the correct `mask` (bits of participating threads set to 1)

## Code Example

```cuda
// Scenario: intra-warp sum reduction
// Original: shared memory + __syncthreads (block-level sync is too expensive)
__device__ float reduce_block(float val) {
    __shared__ float s_sum[256];   // one slot per thread (blockDim.x <= 256)
    int tid = threadIdx.x;
    s_sum[tid] = val;
    __syncthreads();  // block-level sync, expensive
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    return s_sum[0];
}

// Optimized: shuffle-based reduction inside the warp (no smem, no __syncthreads)
__device__ float reduce_warp(float val) {
    // sum across the full warp (32 threads)
    unsigned full_mask = 0xffffffff;

    val += __shfl_down_sync(full_mask, val, 16);
    val += __shfl_down_sync(full_mask, val, 8);
    val += __shfl_down_sync(full_mask, val, 4);
    val += __shfl_down_sync(full_mask, val, 2);
    val += __shfl_down_sync(full_mask, val, 1);

    // the result is in lane 0; broadcast it if all lanes need it
    return val;  // only lane 0 holds the complete value after the reduction
    // to give every lane the result:
    // val = __shfl_sync(full_mask, val, 0);
}

// Modern alternative using Cooperative Groups
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

__device__ float reduce_warp_cg(float val) {
    auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    return cg::reduce(warp, val, cg::plus<float>());
}

// Scenario: synchronizing shared memory accesses within a warp
__global__ void warp_sync_example(float* data, int N) {
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    extern __shared__ float smem[];

    // threads of the same warp write to shared memory
    smem[lane_id + warp_id * 32] = data[tid];

    // only intra-warp synchronization is needed, not a block-wide barrier
    __syncwarp(0xffffffff);  // explicit sync (mandatory under Volta+ independent thread scheduling)

    // read data written by other threads of the same warp
    float val = smem[warp_id * 32 + (31 - lane_id)];
    data[tid] = val;
}
```

## Caveats

- Volta (sm_70) and later introduce Independent Thread Scheduling; warp threads no longer execute in lockstep, so the `_sync` shuffle variants and explicit `__syncwarp()` are required
- The mask of `__syncwarp(mask)` must be consistent: all participating threads must pass the same mask, otherwise behavior is undefined
- The `width` parameter of `__shfl_sync` must be a power of two (2, 4, 8, 16, 32)
- Warp-level synchronization only synchronizes threads within a warp; cross-warp data exchange still needs `__syncthreads()` or a higher-level synchronization
- All threads in the `mask` must execute the same `_sync` instruction, otherwise the code may hang or behave undefined
- Prefer Cooperative Groups (type-safe, expressive) and keep raw `__syncwarp` / `__shfl_sync` as low-level complements
- Legacy code that relies on "warps are inherently synchronized" can break on Volta+; convert it to explicit synchronization

## Runtime Pitfalls

- **Warp sync used for cross-warp data** — replacing `__syncthreads()` with `__syncwarp()` when a consumer warp reads shared memory written by another warp drops the real dependency, giving intermittent wrong results. Fix/check: confirm producer and consumer are in the same warp; keep a block barrier for cross-warp exchange.
- **Inconsistent `__syncwarp` mask** — threads arriving with different masks, or mask lanes that never reach the instruction, leave the barrier waiting and hang the kernel (watchdog may report cudaErrorLaunchTimeout (702)). Fix/check: pass the same mask from all participating lanes and keep the call on a convergent path.
- **Assuming lockstep on Volta+** — code that writes shared memory and reads a neighbor's value without `__syncwarp()` or `_sync` shuffles races under independent thread scheduling and returns stale data. Fix/check: add explicit warp-level synchronization or use the `_sync` intrinsics everywhere.
- **Divergent call site** — placing `__syncwarp()` inside a branch taken by only some lanes of the mask makes the remaining lanes wait forever. Fix/check: hoist the sync outside the divergent region or narrow the mask to the lanes that actually execute it.
- **Partition larger than the block** — `cg::tiled_partition<32>` on a block whose size is not a multiple of the tile size (or smaller than it) creates an invalid group and undefined behavior when its collectives run. Fix/check: use a block size that is a multiple of the partition size, or clamp the partition to the actual block size.

## References

- CUDA C++ Programming Guide §10.6 "Synchronization Functions" (__syncwarp)
- CUDA C++ Programming Guide §10.22 "Warp Shuffle Functions" (__shfl_sync family)
- CUDA C++ Programming Guide Chapter 11 "Cooperative Groups" (§11.5 "Group Partitioning", §11.5.1 "tiled_partition")
- CUDA C++ Programming Guide §20.6.2 "Independent Thread Scheduling"
- CUDA C++ Best Practices Guide §12.1.3 "Synchronization Instruction"
