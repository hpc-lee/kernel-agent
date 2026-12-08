# cache_aware_algorithms

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: memory latency / cache efficiency

## Principle

The GPU memory hierarchy (register → shared memory → L1 → L2 → DRAM) has increasing latency and
decreasing bandwidth at each level. The more times data is reused in the caches, the better the overall
performance. **Cache-aware algorithms** are not a single technique but a family of algorithm-restructuring
ideas: **reorganize the computation and the data-access order so that data is reused as much as possible
before it is evicted from the cache**, thereby raising L1/L2 hit rates and reducing actual DRAM traffic
and latency.

Common cache-aware optimization techniques:
- **Loop interchange**: change the nesting order of loops so that the stride-1 loop is innermost,
  making accesses contiguous and improving cache-line utilization
- **Tiling / blocking**: cut a large problem into small tiles that fit in the cache (see
  shared_memory_blocking, which is itself a form of tiling)
- **Loop fusion / fission**: merge operations on the same data to reduce data moving in and out of the cache
- **Traversal-direction optimization**: choose row-major or column-major traversal based on the data layout

What these techniques have in common: they do not change the algorithm's result, only the order of
operations, thereby improving temporal/spatial locality.

## Applicable Scenarios

- NCU shows low L1/L2 hit rates (low `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`
  relative to `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`)
- But the code theoretically contains data reuse (the same data is accessed multiple times)
- Deeply nested loops whose order was written arbitrarily, without considering the memory layout
- Multiple kernels process the same data in sequence, and the intermediate data keeps moving in and out of DRAM
- Access patterns with large strides (e.g., column-major traversal of a row-major matrix)

## Implementation Notes

1. **Analyze the access pattern**: first figure out the access pattern of each loop level — which arrays are
   accessed, with what stride, and what the reuse relations are. Drawing a loop-array access matrix helps.
2. **Loop interchange / thread-to-data mapping**:
   - Principle: make the warp's per-iteration access contiguous (stride 1), i.e., coalesced and
     cache-line-friendly
   - For a row-major (C-style) 2D array `A[i * M + j]`, the `j` dimension is contiguous in memory: map
     consecutive threads to consecutive `j` values and iterate over `i` per thread
   - If the original code maps threads to the strided dimension (or has the strided index innermost),
     swapping the roles of `i` and `j` can greatly improve performance
3. **Tiling**:
   - For large matrix operations, choose a tile size such that one tile fits entirely in L2 or shared memory
   - Too small a tile means high launch overhead; too large a tile does not fit in the cache
   - See shared_memory_blocking for details
4. **Loop fusion**:
   - When two loops access the same array and have no dependencies, fuse them into one loop so the data
     is loaded only once
   - But note: register pressure may rise after fusion, so a trade-off is needed
5. **Loop fission / distribution**:
   - When one loop does so many different operations that the data no longer fits in the cache, split it
     into several smaller loops, each concentrating on one class of data; this can actually improve the
     cache hit rate of each loop
6. **Data layout transformation**: if the algorithm's access pattern is inherently hard to make contiguous,
   consider transposing/rearranging the data once (SoA ↔ AoS conversion) so that subsequent dense accesses
   become contiguous

## Code Example

```cuda
// Example 1: loop interchange -- align the thread mapping with the memory layout
// Bad: each thread is assigned a row and walks along the columns.
// Consecutive threads in a warp access addresses M elements apart (stride M) -> not coalesced.
__global__ void bad_traversal(float* A, int N, int M) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    for (int j = 0; j < M; j++) {
        A[row * M + j] += 1.0f;  // consecutive threads are M floats apart
    }
}

// Good: each thread is assigned a column and walks along the rows.
// Consecutive threads in a warp access consecutive addresses -> fully coalesced.
__global__ void good_traversal(float* A, int N, int M) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = 0; i < N; i++) {
        A[i * M + col] += 1.0f;  // contiguous access across threads, cache-friendly
    }
}

// Example 2: loop fusion -- fuse two independent operations so data is loaded once
// Bad: the two loops read B separately
__global__ void two_loops(float* A, float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        A[idx] = B[idx] * 2.0f;  // first read of B
    }
    // If there is a barrier or a write-back in between, B may be evicted from the cache
    __syncthreads();
    if (idx < N) {
        C[idx] = B[idx] + 1.0f;  // second read of B (may be re-read from DRAM)
    }
}

// Good: fused into one loop, B is loaded only once
__global__ void fused_loop(float* A, float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float b = B[idx];  // loaded only once
        A[idx] = b * 2.0f;
        C[idx] = b + 1.0f;
    }
}

// Example 3: 2D tiled matrix transpose (cache-aware tiling)
#define TILE 32
__global__ void transpose_tiled(float* out, const float* in, int N) {
    __shared__ float tile[TILE][TILE + 1];  // +1 to avoid bank conflicts
    int bx = blockIdx.x * TILE;
    int by = blockIdx.y * TILE;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Read input row-wise (contiguous), write to shared memory
    for (int i = 0; i < TILE; i += blockDim.y) {
        if (bx + tx < N && by + ty + i < N)
            tile[ty + i][tx] = in[(by + ty + i) * N + bx + tx];
    }
    __syncthreads();

    // Read shared column-wise (transposed), write output row-wise (contiguous)
    for (int i = 0; i < TILE; i += blockDim.y) {
        if (by + tx < N && bx + ty + i < N)
            out[(bx + ty + i) * N + by + tx] = tile[tx][ty + i];
    }
}
```

## Caveats

- **Check dependencies**: loop interchange, fusion, and fission must not change data dependencies. Before
  transforming, use dependence analysis to confirm no race conditions or incorrect results are introduced.
- **Tile size needs tuning**: L1/L2/shared sizes differ across architectures, so the optimal tile size
  differs too. Usually start from 16/32/64 and find the sweet spot with a performance model or profiling.
- **Shared memory is a software-managed cache**: shared memory blocking is a special case of cache-aware
  algorithms (a software-controlled cache). L1/L2 are managed automatically by hardware; at the algorithm
  level you can only influence hit rates through access order.
- **L1 behavior varies by architecture**: from Kepler to Pascal, L1 was mainly used for local memory;
  after Volta, L1 is partitioned with shared memory and global loads also go through L1. Design algorithms
  with the target architecture in mind.
- **Register blocking is also cache-aware**: register blocking reuses data in registers (the fastest cache);
  it is the same idea applied at a different level of the hierarchy.

## Runtime Pitfalls

- **Interchange without dependence analysis** — swapping loops when a loop-carried dependency exists changes which iteration sees the updated value, producing wrong or run-dependent results. Fix/check: run dependence analysis and diff against the original kernel on random inputs.
- **Fusion across a barrier** — merging loops that were separated by __syncthreads removes the cross-thread visibility point, so a thread reads a value another thread has not written yet. Fix/check: keep the barrier or fuse only loops with no cross-thread dependency, and run racecheck.
- **Grid sized from the wrong dimension** — mapping threads to the strided dimension but launching with the other extent lets the last rows index past the allocation (cudaErrorIllegalAddress (700)) or corrupt adjacent rows. Fix/check: size the launch from the strided extent and predicate col < M.
- **Tile read before all writers finish** — load and store use different boundary predicates, so edge cells were never written and the transposed output contains garbage. Fix/check: use identical bounds for the shared write and shared read, and zero-fill skipped cells.
- **Layout change applied on one side only** — converting AoS to SoA in the kernel while the host or a later kernel still assumes the old layout silently permutes results. Fix/check: change all producers/consumers together and validate with index-encoded data.
- **Tile exceeds the cache/smem budget** — growing the tile past shared-memory or L2 capacity drops occupancy or fails the launch with cudaErrorInvalidValue (1) (dynamic smem over the default limit). Fix/check: bound the tile by the per-block smem limit and measure hit rate per candidate.

## References

- "Computer Architecture: A Quantitative Approach", Chapter 2 "Memory Hierarchy Design"
- CUDA C++ Best Practices Guide §10 "Memory Optimizations"
- "Programming Massively Parallel Processors", Chapter 5 "Memory Architecture and Data Locality"
- Classic loop-optimization literature: Wolf & Lam, "A Data Locality Optimizing Algorithm" (PLDI'91)
- Source anchor: CUDA C++ Best Practices Guide §10 "Memory Optimizations". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/gemm/threadblock/mma_multistage.h`.
