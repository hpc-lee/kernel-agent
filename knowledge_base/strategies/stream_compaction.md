# stream_compaction

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: all
- Bottleneck type: warp branch divergence / compute efficiency

## Principle

Stream compaction removes elements that do not satisfy a condition from a data sequence,
packing the surviving elements contiguously into an output array. It is one of the
fundamental fixes for warp divergence: instead of letting some threads in a warp do useful
work while others idle (divergence), first pack all valid data contiguously so every thread
does useful work.

Stream compaction is built on a two-stage algorithm: **prefix sum (scan) + scatter**:

1. **Marking stage**: compute a 0/1 flag per element (1 = keep, 0 = discard)
2. **Prefix sum stage**: run an exclusive scan over the flag array to obtain each kept
   element's target position in the output array
3. **Scatter stage**: kept elements are written to their scan-determined positions in the
   output array

In CUDA, stream compaction is usually implemented with Thrust's `thrust::copy_if` or CUB's
`cub::DeviceSelect::If`, both of which are already highly optimized.

The benefits of stream compaction:
- Eliminates branch divergence in downstream kernels (all threads process valid data)
- Reduces the total data volume processed downstream (only valid elements)
- Improves memory access efficiency of downstream kernels (compacted data has a more
  regular access pattern)

The cost is the compaction itself (about 2-3 passes over global memory). Compaction pays
off only when the downstream computation is large enough.

## Applicable Scenarios

- The data contains many invalid/empty/out-of-range elements, and downstream kernels need
  many conditional checks to handle them
- Severe warp divergence caused by data validity checks
- A high fraction of data is filtered out (clear gains when > 30% is discarded)
- Downstream computation is complex (its cost exceeds the compaction overhead)
- Collision detection, particle simulation, graph traversal, sparse data processing — domains
  with naturally many invalid elements

## Implementation Notes

1. **Choose the right library function**:
   - General use: `thrust::copy_if` (simple and easy)
   - Highest performance: `cub::DeviceSelect::If` (reusable temp storage, usually faster)
   - With index output: zip `thrust::copy_if` with `thrust::sequence`, or
     `cub::DeviceSelect::If` + an index array

2. **Two-stage strategy**:
   - Stage 1: generate a flag array marking whether each element is kept
   - Stage 2: compact + process based on the flags

3. **Reduce data movement**:
   - If only indices are needed (not the data itself), compact the index array
   - For large structs, consider compacting indices and accessing indirectly (weigh
     indirect-access cost against data-movement cost)

4. **Combine with bucketing**: with multiple categories, use stream compaction to produce one
   compact array per category, then process each separately.

5. **Place compaction early in the pipeline**:
   - Compact as early as possible (before data enters complex computation)
   - If filtering happens in multiple stages, consider merging into one compaction

6. **Temp storage management**: CUB APIs require externally provided temp storage
   (`d_temp_storage`). For repeated calls, pre-allocate once and reuse to avoid repeated
   malloc/free.

## Code Example

```cuda
#include <thrust/device_vector.h>
#include <thrust/copy.h>
#include <thrust/sequence.h>

// Example 1: simple stream compaction with thrust::copy_if
struct is_positive {
    __host__ __device__
    bool operator()(float x) { return x > 0.0f; }
};

void compact_positive_thrust(const float* d_in, int N,
                             float* d_out, int* d_out_count) {
    // Compact the positive numbers with thrust::copy_if
    // Note: thrust allocates temp storage automatically and computes the output count
    thrust::device_ptr<const float> in_ptr = thrust::device_pointer_cast(d_in);
    thrust::device_ptr<float> out_ptr = thrust::device_pointer_cast(d_out);

    auto end = thrust::copy_if(in_ptr, in_ptr + N, out_ptr, is_positive());
    int count = end - out_ptr;
    *d_out_count = count;
}

// Example 2: stream compaction with indices (preserve original positions)
void compact_with_indices(const float* d_in, int N,
                          float* d_out_vals, int* d_out_indices,
                          int* d_out_count) {
    // Generate the index sequence [0, 1, 2, ..., N-1]
    thrust::device_vector<int> indices(N);
    thrust::sequence(indices.begin(), indices.end());

    // Pack (value, index) together for compaction
    // Simplified here to compact values and indices separately; zip_iterator
    // works in practice
    thrust::device_ptr<const float> in_vals = thrust::device_pointer_cast(d_in);
    thrust::device_ptr<float> out_vals = thrust::device_pointer_cast(d_out_vals);
    thrust::device_ptr<int> out_idx = thrust::device_pointer_cast(d_out_indices);

    // Generate the flag array
    thrust::device_vector<int> flags(N);
    thrust::transform(in_vals, in_vals + N, flags.begin(),
        [] __device__ (float x) { return x > 0.0f ? 1 : 0; });

    // Compact values and indices with copy_if (using the same predicate)
    auto val_end = thrust::copy_if(in_vals, in_vals + N, out_vals, is_positive());
    int count = val_end - out_vals;
    *d_out_count = count;

    // Compact the corresponding indices with the same predicate
    thrust::copy_if(indices.begin(), indices.end(), out_idx,
        [=] __host__ __device__ (int i) { return d_in[i] > 0.0f; });
    // Note: the lambda above captures the raw pointer; executing the predicate
    // on the host would be problematic. In practice, generate the flag array
    // first, then use the flags for copy_if.
}

// Example 3: hand-written warp-level compaction (ballot + prefix sum + shuffle)
__device__ int warp_compact_indices(bool predicate, int warp_lane) {
    unsigned int mask = 0xffffffff;
    // Vote: which lanes satisfy the condition
    unsigned int ballot = __ballot_sync(mask, predicate);
    // Count the satisfying lanes before the current lane (compact index)
    unsigned int lane_mask = (1u << warp_lane) - 1;
    int compact_idx = __popc(ballot & lane_mask);
    // The total is in lane 0
    return compact_idx;  // the return value is meaningless for false-predicate threads
}

__global__ void warp_compact_demo(float* out, const float* in, int N,
                                  int* out_count) {
    // Simplified example: warp-level compaction using shared memory to gather results
    // Real block-level compaction needs extra handling
    __shared__ int s_warp_offset;  // base offset of this warp

    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp_id = tid / 32;
    unsigned int mask = 0xffffffff;

    float val = 0.0f;
    bool keep = false;
    if (tid < N) {
        val = in[tid];
        keep = val > 0.0f;  // keep condition
    }

    // Compute the compact index within the warp
    int local_idx = warp_compact_indices(keep, lane);
    int warp_count = __popc(__ballot_sync(mask, keep));

    // Write output (simplified: assume the output space is large enough)
    // In practice, block/grid-level offsets are needed (via atomicAdd or prefix sums)
    if (keep) {
        // base_offset here needs a global prefix sum
        // int write_pos = base_offset + local_idx;
        // out[write_pos] = val;
    }
}

// Example 4: CUB DeviceSelect::If usage (pseudo-code showing the API structure)
// #include <cub/cub.cuh>
// void cub_compact(const float* d_in, float* d_out, int* d_out_count, int N) {
//     void* d_temp_storage = nullptr;
//     size_t temp_storage_bytes = 0;
//     // First call: compute the required temp storage size
//     cub::DeviceSelect::If(d_temp_storage, temp_storage_bytes,
//                           d_in, d_out, d_out_count, N,
//                           [] __device__ (float x) { return x > 0.0f; });
//     // Allocate temp storage
//     cudaMalloc(&d_temp_storage, temp_storage_bytes);
//     // Second call: actually perform the compaction
//     cub::DeviceSelect::If(d_temp_storage, temp_storage_bytes,
//                           d_in, d_out, d_out_count, N,
//                           [] __device__ (float x) { return x > 0.0f; });
//     cudaFree(d_temp_storage);
// }
```

## Caveats

- Stream compaction itself costs about 2-3x global memory traffic; if the downstream
  computation is trivial or the filtered fraction is low, it may not pay off
- Compaction loses original positions; if original indices are needed, save them separately
  (typically by compacting an index array)
- Multiple compactions can be merged into one (with a stricter predicate), reducing memory
  traffic
- Thrust's `copy_if` is implemented internally with prefix sums and performs well on large
  data; but every call has temp-storage allocation overhead
- CUB is usually slightly faster than Thrust and supports temp storage reuse — suitable for
  repeated calls in a pipeline
- Warp-level compaction (with `__ballot_sync` + `__shfl_*`) suits small-scale, low-latency
  scenarios but needs manual block/grid-level aggregation
- Stream compaction is a building block for **bucketing** and **work redistribution**, often
  combined with other optimizations
- If compaction greatly reduces the element count, downstream grid/block configurations also
  need dynamic adjustment

## Runtime Pitfalls

- **Output overflow when all elements survive** — sizing d_out from an expected keep count rather than N lets `copy_if` write up to N elements and overrun the buffer into cudaErrorIllegalAddress (700). Fix/check: allocate N elements (or run a count pass first) and shrink only after the exact count is known.
- **Temp storage too small or misaligned** — the first CUB call with null storage only queries the size; passing a smaller or unaligned `d_temp_storage` to the real call returns cudaErrorInvalidValue (1) or corrupts memory. Fix/check: allocate exactly `temp_storage_bytes` with `cudaMalloc`, reuse it across calls, and check every CUB return code.
- **Count written through a host dereference of a device pointer** — the example's `*d_out_count = count` dereferences device memory on the host (fault) and is also unsynchronized with the copy_if. Fix/check: `cudaMemcpyAsync` the count back on the same stream and read it only after a sync.
- **Ballot with lanes that already exited** — an early return for `tid >= N` before `__ballot_sync(0xffffffff, keep)` leaves the mask naming inactive lanes, so compact indices are undefined and writes land at wrong offsets. Fix/check: set keep=false for out-of-range lanes and keep all lanes in the ballot.
- **Per-warp offsets collide** — writing at the warp-local compact index without a block/grid prefix makes every warp start at zero, so survivors overwrite each other and only one warp's data remains. Fix/check: add a warp-exclusive prefix (scan or atomicAdd of warp_count) before scattering.
- **Downstream launch still sized for the old count** — after compaction reduces the element count, launching downstream with the original N processes uninitialized tail entries, producing wrong results or spurious NaNs. Fix/check: keep the count on device and launch downstream from it, or use a grid-stride kernel that reads the count.

## References

- Thrust Documentation: `thrust::copy_if` (high-level API for stream compaction)
- CUB Documentation: `cub::DeviceSelect::If`, `cub::DeviceScan` (high-performance compaction primitives)
- CUDA C++ Programming Guide §10.19 "Warp Vote Functions" (`__ballot_sync`, the basis of
  warp-level compaction)
- CUDA C++ Programming Guide §10.22 "Warp Shuffle Functions" (`__shfl_*`, the basis of
  warp-level scan)
- CUDA C++ Best Practices Guide §13 "Control Flow" (branch divergence and control-flow optimization)
