# temporal_locality_optimization

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: memory bandwidth / cache efficiency (low L1/L2 cache hit rate)

## Principle

**Temporal locality** is the property that the same data is accessed multiple times within a short
time window. Caches work by exploiting temporal locality: recently accessed data is kept in the
fast cache so that subsequent accesses hit the cache instead of going to slow main memory.

The core idea of temporal-locality optimization is: **reorganize the computation order or the
data layout so that the same data is reused as many times as possible before it is evicted
from the cache**.

Relationship with cache blocking:
- Cache blocking is one **concrete means** of exploiting temporal locality (improving reuse
  through tiling)
- Temporal locality optimization is the broader concept, including:
  1. **Loop interchange / loop fusion**: changing loop order to make accesses more compact
  2. **Computation reordering**: grouping operations that touch the same data together
  3. **Data reuse analysis**: identifying and maximizing the number of reuses of cached data
  4. **Avoiding redundant loads**: caching frequently used values in registers / shared memory
  5. **Write combining**: merging multiple writes to the same address

On a GPU, temporal locality involves three cache levels:
- **Registers** (fastest, thread-private, up to ~255 32-bit registers / thread)
- **Shared memory / L1** (~16-128 KB / SM, shared within a block)
- **L2 cache** (~40-80 MB, shared across SMs)

## Applicable Scenarios

- The kernel reads the same data multiple times, but the current implementation reloads it from
  global memory on every use
- Nested loops whose data access pattern has exploitable temporal locality
- Multiple kernels process the same dataset consecutively, but each reloads it from global memory
- NCU shows a low L2 hit rate (< 50%) and the kernel is memory-bandwidth-bound
- Common in: multi-layer convolutions, nested-loop computations, multi-step iterative algorithms,
  reduction-style operations

## Implementation Notes

1. **Analyze the access pattern and identify temporal locality**:
   - Use NCU / nvprof to inspect cache hit rates
   - Statically analyze which arrays are accessed multiple times inside loops
2. **Loop transformations**:
   - **Loop interchange**: move the loop with reuse into the innermost position
   - **Loop fusion / jamming**: merge multiple loops that touch the same data
   - **Loop fission / distribution**: split a large loop into smaller loops so each loop's
     working set fits in the cache
3. **Data caching strategy**:
   - Frequently used read-only data -> registers or `__shared__`
   - Block-shared data -> shared memory
   - Data shared across blocks -> relies on L2 cache; tune the access granularity
4. **Write optimization**:
   - Combine multiple writes to the same address (accumulate in registers first, write back once)
   - Exploit write caching behavior (write-through / write-back)
5. **Thread block scheduling locality**:
   - Let thread blocks on the same SM process spatially adjacent data to raise the L2 hit rate
   - Use hints such as `cudaMemAdvise` to influence the caching policy

## Code Example

```cuda
// Example 1: loop fusion -- merge two independent loops to improve temporal
// locality for array A
// Bad: two separate loops, A is loaded twice
__global__ void two_loops_bad(float* out1, float* out2, const float* A,
                              const float* B, const float* C, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        // First loop: read A and B
        out1[tid] = A[tid] * B[tid];
    }
}
__global__ void two_loops_bad_2(float* out1, float* out2, const float* A,
                                const float* C, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        // Second loop: reads A again (if A was evicted from L2, it is read from DRAM again)
        out2[tid] = A[tid] + C[tid];
    }
}

// Good: fuse into one kernel; A is read once and reused directly from registers
__global__ void fused_loop_good(float* out1, float* out2, const float* A,
                                 const float* B, const float* C, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        float a = A[tid];   // loaded once, reused at register level
        out1[tid] = a * B[tid];
        out2[tid] = a + C[tid];
    }
}

// Example 2: register caching -- preload a value used repeatedly in a loop into registers
// Bad: the scalar is re-read on every loop iteration (the compiler may optimize this,
// but not necessarily for complex indexing)
__global__ void no_temp_locality(float* out, const float* data,
                                 const float* weights, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
        sum += data[tid * N + i] * weights[i];  // weights[i] is re-read every iteration
    }
    out[tid] = sum;
}

// Good: load a block of weights into shared memory once and reuse it
#define TILE 256
__global__ void with_temp_locality(float* out, const float* data,
                                   const float* weights, int N) {
    __shared__ float sW[TILE];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int tx = threadIdx.x;

    float sum = 0.0f;
    for (int k = 0; k < N; k += TILE) {
        // Load one tile of weights into shared memory (each tile loaded only once)
        if (tx < TILE && k + tx < N) {
            sW[tx] = weights[k + tx];
        }
        __syncthreads();

        // Reuse weights within shared memory
        int limit = min(TILE, N - k);
        for (int i = 0; i < limit; i++) {
            sum += data[tid * N + k + i] * sW[i];  // sW[i] read from shared, much faster
        }
        __syncthreads();
    }
    out[tid] = sum;
}
```

## Caveats

- Temporal-locality optimization only pays off when the **actual number of data reuses is large
  enough** to amortize the cache-loading overhead
- **Loop fusion** may increase register pressure and cause register spilling, which can actually
  hurt performance
- **Loop interchange** can break spatial locality -- weigh temporal locality against spatial
  locality
- L1 cache policy differs by architecture on GPUs:
  - On sm_70+, L1 caches global accesses by default (the carveout is configurable)
  - The L1 caching policy can be adjusted with options such as `-Xptxas -dlcm=cg`
- Cross-kernel temporal locality (multiple kernels processing the same data) relies on L2;
  if the dataset is too large (> L2 capacity), the effect is limited
- Do not introduce redundant computation for the sake of locality -- **trading compute for
  memory is only worthwhile when memory is the actual bottleneck**

## Runtime Pitfalls

- **Fusion raises register pressure** — merging loops keeps both loops' values live at once, so ptxas spills and the fused kernel is slower than the original pair. Fix/check: watch spill bytes and stack frame, and keep the loops separate when they grow.
- **Fusion across different trip counts** — fusing loops of different lengths without per-section guards reads past the shorter array (cudaErrorIllegalAddress (700)) or leaves the longer array's tail unprocessed. Fix/check: iterate to the max length and mask each section.
- **Interchange destroys coalescing** — reordering loops so the innermost index is the outer array dimension makes adjacent threads access stride-N addresses, multiplying memory transactions; the kernel stays correct but bandwidth collapses. Fix/check: inspect sectors-per-request after the interchange and transpose the tile instead.
- **Divergent loop containing a barrier** — the shared-weight tiling pattern puts `__syncthreads()` inside the k loop; if the loop bound becomes data-dependent per thread, some threads exit early and the block hangs. Fix/check: keep the tiled loop trip count uniform across the block and guard only the loads.
- **cudaMemAdvise on non-managed memory** — applying the locality hint to a pointer from `cudaMalloc` returns cudaErrorInvalidValue (1) because the API only accepts managed memory. Fix/check: use `cudaStreamSetAttribute` with an access-policy window or `__ldg` hints for device allocations.
- **Weight tile smaller than the block** — staging weights with `sW[tx]` when blockDim exceeds TILE writes past the shared array and corrupts adjacent shared state; both tx and k + tx must be guarded. Fix/check: size the shared array to blockDim or bounds-check both indices.

## References

- CUDA C++ Best Practices Guide: "Memory Optimizations"
- "Computer Architecture: A Quantitative Approach" (Hennessy & Patterson) -- the classic on
  caches and locality
- NVIDIA Developer Blog: "Optimizing Matrix Multiplication on GPUs"
- Polyhedral compilation models (for automatic loop transformations, e.g., PPCG, Tiramisu)
- Source anchor: CUDA C++ Best Practices Guide "Memory Optimizations".
