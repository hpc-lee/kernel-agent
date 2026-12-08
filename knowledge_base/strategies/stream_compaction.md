# stream_compaction

## Overview
- Target architecture: all
- Applicable SM: all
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

In CUDA, stream compaction is built from a warp ballot for marking, a prefix sum for offsets, and a scatter; warp intrinsics implement it directly for small and medium batches (see the Code Example).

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

1. **Choose the implementation scope**:
   - Warp/block level: `__ballot_sync` + `__popc` + a warp-aggregated atomicAdd (small to
     medium batches, lowest latency)
   - Grid level: a two-pass scan (block counts -> block offsets -> scatter) for large arrays
   - With index output: compact an index array instead of the payload, then gather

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

6. **Temp storage management**: a multi-pass implementation needs a scratch buffer for the
   per-block counts and offsets. For repeated calls, pre-allocate once and reuse to avoid
   repeated malloc/free.

## Code Example

```cuda
#include <cuda_runtime.h>

// Stream compaction with a warp-level marking + exclusive-scan + scatter.
// Keeps the positive elements of `in` (n items) and packs them densely into
// out. `d_count` must be zeroed before the launch; out must hold n elements.
// Launch with a block size that is a multiple of 32 (e.g. 256).
__global__ void compact_positive(const float* __restrict__ in,
                                 float* __restrict__ out,
                                 int* __restrict__ d_count,
                                 int n)
{
    const int tid  = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const unsigned full = 0xffffffffu;

    // Tail lanes stay in the ballot with keep = false (no early return).
    const bool keep = (tid < n) && (in[tid] > 0.0f);

    // Marking + exclusive prefix sum inside the warp: `rank` is the number of
    // keepers in lower lanes, i.e. the keeper's slot within the warp.
    const unsigned ballot = __ballot_sync(full, keep);
    const int rank  = __popc(ballot & ((1u << lane) - 1));
    const int count = __popc(ballot);

    // One atomicAdd per warp reserves a contiguous, collision-free range.
    int base = 0;
    if (lane == 0 && count > 0) base = atomicAdd(d_count, count);
    base = __shfl_sync(full, base, 0);

    // Scatter: every keeper writes at its warp base + intra-warp rank.
    if (keep) out[base + rank] = in[tid];
}

// Host side:
//   cudaMemsetAsync(d_count, 0, sizeof(int), stream);
//   compact_positive<<<(n + 255) / 256, 256, 0, stream>>>(in, out, d_count, n);
//   cudaMemcpyAsync(&h_count, d_count, sizeof(int), cudaMemcpyDeviceToHost,
//                   stream);  // read the count back on the stream
//
// The result is dense but the order across warps/blocks is not stable; use
// a stable multi-pass scan + scatter when order across blocks matters.
```

## Caveats

- Stream compaction itself costs about 2-3x global memory traffic; if the downstream
  computation is trivial or the filtered fraction is low, it may not pay off
- Compaction loses original positions; if original indices are needed, save them separately
  (typically by compacting an index array)
- Multiple compactions can be merged into one (with a stricter predicate), reducing memory
  traffic
- A warp-level `__ballot_sync` implementation performs well on small and medium data; each
  launch has no temp-storage allocation, but grid-level aggregation needs a second pass
- A multi-block scan + scatter is usually faster for large arrays and supports temp-storage
  reuse — suitable for repeated calls in a pipeline
- Warp-level compaction (with `__ballot_sync` + `__shfl_*`) suits small-scale, low-latency
  scenarios but needs manual block/grid-level aggregation
- Stream compaction is a building block for **bucketing** and **work redistribution**, often
  combined with other optimizations
- If compaction greatly reduces the element count, downstream grid/block configurations also
  need dynamic adjustment

## Runtime Pitfalls

- **Output overflow when all elements survive** — sizing d_out from an expected keep count rather than N lets the scatter write up to N elements and overrun the buffer into cudaErrorIllegalAddress (700). Fix/check: allocate N elements (or run a count pass first) and shrink only after the exact count is known.
- **Temp storage too small or misaligned** — a two-pass compaction sizes its scratch buffer from the count pass; passing a smaller or unaligned scratch pointer to the scatter call returns cudaErrorInvalidValue (1) or corrupts memory. Fix/check: allocate exactly the queried byte count with `cudaMalloc`, reuse it across calls, and check every launch.
- **Count written through a host dereference of a device pointer** — the example's `*d_out_count = count` dereferences device memory on the host (fault) and is also unsynchronized with the scatter kernel. Fix/check: `cudaMemcpyAsync` the count back on the same stream and read it only after a sync.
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
- Source anchor: CUB documentation: `cub::DeviceSelect::If` and `cub::DeviceScan`. CUTLASS/CuTe implements the corresponding structure in `cub/device/device_select.cuh`.
