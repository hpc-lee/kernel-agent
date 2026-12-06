# atomic_optimization

## Overview
- Target architecture: sm_70+ (aggregated atomics via `__match_any_sync` / `__ballot_sync`)
- Bottleneck type: parallelism / latency (high-contention atomics)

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
// Aggregate atomicAdd within a warp using __match_any_sync.
__device__ float warp_aggregated_atomic_add(float* addr, float val) {
    const unsigned full = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    const unsigned peers = __match_any_sync(full, (unsigned long long)addr);
    const int leader = __ffs(peers) - 1;

    // Every lane executes every shuffle (full mask); each thread sums only
    // the lanes that share its address.
    float sum = 0.0f;
    for (int src = 0; src < 32; ++src) {
        const float v = __shfl_sync(full, val, src);
        if ((peers >> src) & 1u) sum += v;
    }

    // One atomic per peer group, issued by the lowest lane.
    float old = 0.0f;
    if (lane == leader) old = atomicAdd(addr, sum);
    return __shfl_sync(full, old, leader);
}

// Histogram example: warp-aggregated atomics (float bins).
#define NUM_BINS 256
__global__ void histogram_kernel(float* hist, const float* data, int N,
                                 float min_val, float bin_width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    for (int i = idx; i < N; i += stride) {
        int bin = (int)((data[i] - min_val) / bin_width);
        // Keep every lane in the warp-wide collective. Out-of-range lanes
        // contribute a zero increment to bin 0 instead of skipping the
        // match/shuffle, which would make the full-mask intrinsics undefined.
        float* addr = &hist[0];
        float add = 0.0f;
        if (bin >= 0 && bin < NUM_BINS) {
            addr = &hist[bin];
            add = 1.0f;
        }
        warp_aggregated_atomic_add(addr, add);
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

## Runtime Pitfalls

- **Aggregation under divergence** — calling the warp-aggregated helper from a grid-stride loop where lanes exit at different iterations makes __match_any_sync/__shfl_sync name inactive lanes (full 0xffffffff mask), giving undefined results or a hang. Fix/check: keep the whole warp converged with neutral values for out-of-range lanes, or use a consistent __activemask() mask.
- **Return-value semantics broken** — if the caller consumes atomicAdd's old value (ticket/index allocation), aggregation gives every lane the leader's old value instead of distinct ones, silently duplicating indices. Fix/check: aggregate only accumulation-only atomics; leave return-value atomics per-thread.
- **Pointer compared at 32 bits** — truncating the address before __match_any_sync lets distinct allocations match, so updates for different bins are summed into one address and lost. Fix/check: compare the full 64-bit pointer value and test with buffers allocated at different bases.
- **Group reduction mixes other lanes** — a __shfl_down_sync or whole-warp reduction inside the matched group pulls in values from lanes outside the group, so some addresses receive wrong sums. Fix/check: shuffle with the exact same_addr_mask and let only the group leader accumulate.
- **Aggregation slower than plain atomics** — when matches are almost always single-lane, the match plus per-lane shuffle loop costs more than the atomic it replaces. Fix/check: bypass aggregation when the mask has one bit (__popc(mask) == 1) and benchmark low-contention inputs.
- **float atomicAdd nondeterminism** — hardware-order float atomics change low bits between runs, so exact-equality output checks fail intermittently. Fix/check: use integer/fixed-point accumulation when determinism is required, or compare with a tolerance.

## References

- CUDA C++ Programming Guide §10.20 "Warp Match Functions" (`__match_any_sync`, `__match_all_sync`)
- CUDA C++ Programming Guide §10.22 "Warp Shuffle Functions"
- PTX ISA: `vote.ballot.b32`, `match.any.sync` instructions
- NVIDIA Developer Blog: "Optimizing Histogram Calculations on the GPU"
- Source anchor: CUDA C++ Programming Guide §10.20 "Warp Match Functions" and §10.22 "Warp Shuffle Functions".
