# warp_level_primitives

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: sm_50+ (warp shuffle supported since sm_50; the `*_sync` variants must be used on sm_70+)
- Bottleneck type: warp divergence / shared memory latency / reduction performance

## Principle

Warp-level primitives are hardware-accelerated built-in functions that let threads of the same
warp exchange data, vote, and match directly, without shared memory or `__syncthreads()`.
CUDA C++ Programming Guide §10.19 (Warp Vote Functions) and §10.22 (Warp Shuffle Functions)
describe these functions in detail.

The main warp-level primitives are:

**Warp vote functions (§10.19)**:
- `__all_sync(mask, predicate)`: nonzero if the predicate is true for all threads in the warp
- `__any_sync(mask, predicate)`: nonzero if the predicate is true for any thread in the warp
- `__ballot_sync(mask, predicate)`: returns a 32-bit mask; bit N tells whether thread N's
  predicate is true
- `__activemask()`: returns the 32-bit mask of currently active threads

**Warp shuffle functions (§10.22)**:
- `__shfl_sync(mask, var, srcLane, width)`: copy a variable directly from the specified lane
- `__shfl_up_sync(mask, var, delta, width)`: copy from the thread with a lower lane ID
  (shift up)
- `__shfl_down_sync(mask, var, delta, width)`: copy from the thread with a higher lane ID
  (shift down)
- `__shfl_xor_sync(mask, var, laneMask, width)`: copy from the lane reached by XORing the lane
  mask (butterfly pattern)

Advantages of these primitives:
- **Zero-latency sharing**: threads within a warp exchange data directly, no shared memory
  read/write and no bank conflicts
- **No synchronization overhead**: no `__syncthreads()` needed, because threads of the same
  warp execute in lockstep
- **Warp-level reductions**: `__shfl_down_sync` is the standard way to implement efficient
  warp-level reductions (reduction, scan)
- **Divergence handling**: `__ballot_sync` plus mask arithmetic implements compact indexing
  within a warp for re-dispatching work after a branch

## Applicable Scenarios

- Operations that exchange data within a warp (reduction, scan, sort)
- Shared-memory-based warp communication suffers bank conflicts or high latency
- Work must be re-divided within a warp after a branch (one side has few threads, the other many)
- In-warp voting decisions (e.g., "did all threads go out of bounds")
- Warp-level matrix operations, warp-level histograms, etc.
- Code that currently uses shared memory + `__syncthreads()` for in-warp data exchange

## Implementation Notes

1. **Use the `_sync` variants**: sm_70+ requires the `_sync`-suffixed versions (Volta's
   independent thread scheduling demands explicit convergence). The legacy `__shfl`, `__ballot`,
   etc. have been deprecated since CUDA 9.0.

2. **Set the mask correctly**: mask is a 32-bit integer; each bit represents a participating
   lane. For a full warp use `0xffffffff`. All participating threads must pass the same mask,
   otherwise the behavior is undefined.

3. **Warp-level reduction**:

   ```cuda
   // Standard warp reduction (sum) with __shfl_down_sync
   unsigned int full_mask = 0xffffffff;
   float val = ...;  // per-thread local value
   #pragma unroll
   for (int offset = 16; offset > 0; offset >>= 1) {
       val += __shfl_down_sync(full_mask, val, offset);
   }
   // result is in lane 0
   ```

4. **Warp-level scan (prefix sum)**: implement a Kogge-Stone-style scan with `__shfl_up_sync`.

5. **Redistribution after a branch**: count the threads on one side with
   `__ballot_sync` + `__popc`, then redistribute data with `__shfl_*`.

6. **Supported data types**: int, unsigned, long, unsigned long, long long, unsigned long long,
   float, double; with the appropriate headers, also `__half`, `__half2`, `__nv_bfloat16`,
   `__nv_bfloat162`.

7. **The width parameter**: must be a power of 2 (1, 2, 4, 8, 16, 32). Below 32, the warp is
   split into sub-groups that operate independently.

## Code Example

```cuda
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

// Example: warp-level sum reduction
__device__ float warp_reduce_sum(float val) {
    unsigned int mask = 0xffffffff;
    // Butterfly reduction: 16->8->4->2->1
    val += __shfl_down_sync(mask, val, 16);
    val += __shfl_down_sync(mask, val, 8);
    val += __shfl_down_sync(mask, val, 4);
    val += __shfl_down_sync(mask, val, 2);
    val += __shfl_down_sync(mask, val, 1);
    return val;  // lane 0 holds the total; other lanes are undefined
}

// Example: warp-level exclusive prefix sum
__device__ int warp_scan_exclusive(int val) {
    unsigned int mask = 0xffffffff;
    int result = val;

    // Kogge-Stone-style up-shift scan
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        int n = __shfl_up_sync(mask, result, i);
        if (lane_id() >= i) result += n;
    }
    // The above is inclusive; convert to exclusive: shift up by one
    result = __shfl_up_sync(mask, result, 1);
    if (lane_id() == 0) result = 0;
    return result;
}

// Example: compact index within a warp using ballot
__device__ int compact_index_in_warp(bool predicate) {
    unsigned int mask = 0xffffffff;
    // Vote on the predicate; get the mask of satisfying lanes
    unsigned int ballot = __ballot_sync(mask, predicate);
    // Count the satisfying threads at or before this lane
    unsigned int lane_mask = (1u << (threadIdx.x % 32)) - 1;
    int count_before = __popc(ballot & lane_mask);
    // If this thread satisfies the predicate, its compact index is count_before
    return predicate ? count_before : -1;
}

// Example: block-level reduction (warp reduction + shared memory aggregation)
__global__ void block_reduce_sum(float* out, const float* in, int N) {
    __shared__ float s_warp_sum[32];  // at most 32 warps

    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < N; i += gridDim.x * blockDim.x) {
        sum += in[i];
    }

    // Warp-level reduction
    unsigned int mask = 0xffffffff;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(mask, sum, offset);
    }

    // Lane 0 of each warp writes to shared memory
    if (lane_id == 0) s_warp_sum[warp_id] = sum;
    __syncthreads();

    // The last warp reduces the per-warp results again
    int num_warps = blockDim.x / 32;
    sum = (tid < num_warps) ? s_warp_sum[tid] : 0.0f;
    if (warp_id == 0) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(mask, sum, offset);
        }
    }

    if (tid == 0) out[blockIdx.x] = sum;
}

// Example: warp-vote early exit
__global__ void early_exit_kernel(const float* data, int N, float threshold) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int mask = 0xffffffff;

    if (i < N) {
        float val = data[i];

        // Check whether the whole warp is below the threshold; if so, skip the
        // rest together
        bool above = val > threshold;
        bool any_above = __any_sync(mask, above);
        if (!any_above) return;  // the whole warp exits together, no divergence

        // Further computation... (may still diverge, but warps that are entirely
        // below the threshold were filtered out)
        if (above) {
            // handle values above the threshold
        }
    }
}
```

## Caveats

- **The `_sync` variants are mandatory**: the non-synchronizing versions were removed for
  sm_70+; make sure the target architecture is correct at compile time
- **The mask must be identical**: all participating threads must pass the same mask, and each
  thread's own bit must be set in the mask; otherwise the behavior is undefined
- **Inactive threads**: shuffling from an inactive thread yields undefined values; make sure
  all source lanes are active
- **Data type limits**: custom types are not supported; for structs, shuffle field by field or
  use a `memcpy` + `uint4` trick
- **Width limit**: must be a power of 2 in 1-32; other values are undefined behavior
- **Relation to cooperative groups**: new code is encouraged to use `cooperative_groups`
  (`cg::tiled_partition<32>(cg::this_thread_block())`), which wraps warp-level primitives and
  is more type-safe
- **Performance**: shuffle instructions have a latency of a few cycles, far less than a shared
  memory read/write (~20 cycles plus bank-conflict risk)

## Runtime Pitfalls

- **Full mask in a partial warp** — calling `__shfl_down_sync(0xffffffff, ...)` when earlier `if (i < N)` guards left lanes inactive is undefined; the kernel can hang or fold garbage into the reduction. Fix/check: build the mask from `__activemask()`/`__ballot_sync` and ensure every lane in it reaches the same instruction.
- **Shuffling from an inactive source lane** — with a `width` smaller than the warp, reading a lane that is not participating returns an undefined value and silently corrupts the scan or reduction. Fix/check: match `width` and mask to the active sub-group.
- **Using the lane-0 result everywhere** — after a `__shfl_down_sync` tree only lane 0 holds the total, so letting other lanes store or reuse the value yields wrong output. Fix/check: broadcast with `__shfl_sync(mask, val, 0)` before other lanes consume it.
- **Illegal shuffle width** — a non-power-of-two `width` is undefined in the shuffle implementation and produces a wrong lane mapping rather than a launch error. Fix/check: restrict `width` to a power of two no greater than the warp size.
- **Early returns across a `_sync` call** — a warp vote or shuffle placed while some lanes of the mask have already returned causes a hang or cudaErrorLaunchTimeout (702). Fix/check: restructure so all lanes named in the mask execute the primitive together.

## References

- CUDA C++ Programming Guide §10.19 "Warp Vote Functions" (`__all_sync`, `__any_sync`,
  `__ballot_sync`, `__activemask`)
- CUDA C++ Programming Guide §10.22 "Warp Shuffle Functions" (full description of the
  `__shfl_sync` family)
- CUDA C++ Programming Guide §10.22.2 "Description" (the four shuffle modes, the width
  parameter, supported data types)
- CUDA C++ Best Practices Guide §13.1 "Branching and Divergence" (branch divergence and warp
  behavior)
- CUDA C++ Programming Guide Chapter 11 "Cooperative Groups" (warp-level operations wrapped by
  cooperative_groups)
