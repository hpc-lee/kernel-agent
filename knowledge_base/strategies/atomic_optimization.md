# atomic_optimization

## Overview
- Target architecture: sm_70+ (aggregated atomics via `__match_any_sync` / `__ballot_sync`)
- Bottleneck type: parallelism / latency (high-contention atomics)
- Expected gain: medium-high (2x-10x for histogram / sparse-update workloads)

## Principle

Atomic operations are the basic mechanism for updating shared data in parallel, but under high concurrency
atomic contention severely hurts performance — atomics issued by multiple threads to the same address
are serialized by the hardware, creating a hot-spot bottleneck.

Warp-level atomic aggregation exploits cooperation among the threads of a warp to reduce the number of atomic instructions actually issued:

1. **`__match_any_sync` aggregation**: threads in a warp that atomically update the same address first use `__match_any_sync`
   to find their group; within each group a local reduction (sum, max, etc.) is performed first, and finally
   a single thread issues exactly one atomic, greatly reducing the contention probability

2. **`__ballot_sync` + shared memory aggregation**: data is first grouped by address into shared memory within the warp,
   and each warp issues only one atomic per distinct address

This warp-aggregation pattern is very effective for histograms, sparse matrix accumulation, particle simulation, and similar workloads.

## Applicable Scenarios

- Histograms, frequency statistics, and other workloads where many threads update a small number of bins
- Row-wise accumulation such as sparse matrix-vector multiplication (SpMV)
- Particle simulation writing forces / masses to a grid
- NCU shows high atomic throughput but low compute throughput, or severe atomic contention
- The current implementation issues one atomic per thread directly, with a high contention rate

## Implementation Notes

1. Use `__match_any_sync` to find the groups of threads in a warp that write the same address
2. Reduce within each group by gathering the members' values to the leader lane with `__shfl_sync`
   (the matched group is generally non-contiguous in lane space, so `__shfl_down_sync` over the group
   mask would read values from lanes outside the group)
3. Only a leader thread per group (e.g., the lowest lane) issues a single atomic operation
4. Broadcast the result back to all threads in the group with a shuffle (if the return value is needed)
5. Alternatively, stage the per-address accumulated values for the warp in shared memory, and have a single thread write them back

## Code Example

```cuda
// Aggregate atomicAdd within a warp using __match_any_sync
__device__ float warp_aggregated_atomic_add(float* addr, float val) {
    unsigned int full_mask = 0xffffffff;
    unsigned int lane = threadIdx.x % 32;

    // Find all threads in the warp that write the same address
    unsigned int same_addr_mask = __match_any_sync(full_mask, (unsigned long long)addr);

    // The lowest set lane of the group is the leader
    unsigned int leader = __ffs(same_addr_mask) - 1;

    // Reduce within the group: the leader sums one value per group member.
    // Note: the group is generally not a contiguous range of lanes, and
    // __shfl_sync must be executed by all lanes named in the mask, so the
    // shuffle is issued by the whole group and only the leader accumulates.
    float result = 0.0f;
    for (int src = 0; src < 32; src++) {
        if ((same_addr_mask >> src) & 1) {  // warp-uniform condition
            float v = __shfl_sync(same_addr_mask, val, src);
            if (lane == leader) {
                result += v;
            }
        }
    }

    // Only the leader issues the single atomic
    if (lane == leader) {
        result = atomicAdd(addr, result);
    }
    // Broadcast the result back to all threads in the group
    result = __shfl_sync(same_addr_mask, result, leader);

    return result;
}

// Histogram example: warp-aggregated atomics
__global__ void histogram_kernel(int* hist, const float* data, int N, float min_val, float bin_width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    for (int i = idx; i < N; i += stride) {
        int bin = (int)((data[i] - min_val) / bin_width);
        if (bin >= 0 && bin < NUM_BINS) {
            // Aggregated atomic with much less contention
            warp_aggregated_atomic_add(&hist[bin], 1.0f);
        }
    }
}
```

## Caveats

- `__match_any_sync` requires sm_70+ (Volta and newer)
- The address must be passed as the comparison value to `__match_any_sync` (as a pointer value, uint64)
- Distinct addresses within the same warp still each get their own atomic, but the same address is hit only once
- For cross-warp contention, add block-level shared memory aggregation to reduce it further
- `__match_any_sync` returns a mask; use `__ffs()` etc. to find the leader
- Aggregation itself has overhead; if the contention rate is already low (e.g., sparse random access), aggregation may actually be slower

## References

- CUDA C++ Programming Guide §10.20 "Warp Match Functions" (`__match_any_sync`, `__match_all_sync`)
- CUDA C++ Programming Guide §10.22 "Warp Shuffle Functions"
- PTX ISA: `vote.ballot.b32`, `match.any.sync` instructions
- NVIDIA Developer Blog: "Optimizing Histogram Calculations on the GPU"
