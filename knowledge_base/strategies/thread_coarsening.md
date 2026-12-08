# thread_coarsening

## Overview
- Target architecture: all
- Bottleneck type: parallelism / synchronization overhead / occupancy

## Principle

Thread coarsening reduces the number of active threads and lets each thread process more data or
larger compute units, thereby lowering thread scheduling overhead, reducing the number of
synchronizations, and improving register utilization per thread.

When the algorithm creates too many tiny threads (e.g., each thread does very little work before
synchronizing), the thread launch/management and synchronization overhead dominates. After
coarsening, each thread handles a contiguous run of data elements, warps execute more efficiently,
the number of shared memory synchronizations drops, and the compiler can more easily unroll loops
and expose instruction-level parallelism.

Coarsening differs from a naive per-thread workload increase: it is usually paired with an
algorithm-level restructuring (e.g., merging a group of consecutive iterations into one thread)
with the core goal of reducing dependencies and synchronization points.

## Applicable Scenarios

- Very little work per thread (a few instructions); kernel launch and synchronization overhead
  dominates
- Many small loops or fine-grained synchronization causes poor warp scheduling efficiency
- Dense shared memory usage where each thread touches few locations; coarsening can reduce bank
  conflicts
- Algorithms with natural data reuse: convolution, stencil, neighborhood operations

## Implementation Notes

1. Pick a coarsening factor C (elements/iterations per thread), typically 2, 4, 8, 16
2. Adjust the index computation: `int base = (blockIdx.x * blockDim.x + threadIdx.x) * C;`
3. Process the C elements with unrolled code to hide instruction latency via ILP
4. If the algorithm uses shared memory, reorganize its layout to match the coarsened access
   pattern
5. For algorithms that synchronize, reduce the number of syncs (from N to N/C)
6. Handle the boundary: process the tail elements when the data size is not divisible by C

**Variant — grid-stride coarsening.** When the problem is too small to fill the grid (or you
want the launch shape independent of N), coarsen with a grid-stride loop instead of
contiguous chunks: each thread processes multiple elements striding across the grid.

```cuda
int idx = blockIdx.x * blockDim.x + threadIdx.x;
int stride = gridDim.x * blockDim.x;
#pragma unroll
for (int i = idx; i < N; i += stride) { out[i] = a[i] + b[i]; }
```

For vectorization-friendly elementwise ops, load/store with vector types (`float4`/`int4`)
inside the stride loop to raise bandwidth utilization (requires 16-byte alignment). This
variant prefers ILP through unrolling over reduced synchronization; the contiguous variant
prefers fewer sync points and register/data reuse. Both raise work per thread — pick by
whether the kernel synchronizes (contiguous) or streams (grid-stride).

## Code Example

```cuda
// Original: each thread handles 1 element
__global__ void stencil_original(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i > 0 && i < N-1) {
        out[i] = (in[i-1] + in[i] + in[i+1]) / 3.0f;
    }
}

// Coarsened: each thread handles COARSEN elements
template<int COARSEN>
__global__ void stencil_coarsened(float* out, const float* in, int N) {
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * COARSEN + 1;

    #pragma unroll
    for (int k = 0; k < COARSEN; k++) {
        int i = base + k;
        if (i < N - 1) {
            out[i] = (in[i-1] + in[i] + in[i+1]) / 3.0f;
        }
    }
}

// Shrink the grid at launch time
void launch_stencil(float* out, const float* in, int N) {
    const int COARSEN = 8;
    const int BLOCK = 256;
    int GRID = (N / COARSEN + BLOCK - 1) / BLOCK;
    stencil_coarsened<COARSEN><<<GRID, BLOCK>>>(out, in, N);
}
```

## Caveats

- An overly large coarsening factor can leave the grid too small to fill all SMs
- Ensure accesses stay coalesced after coarsening (consecutive threads still access consecutive
  memory)
- Shared memory capacity can become a limit (each thread processing more elements may need more
  shared memory)
- For irregular access patterns, coarsening may worsen bank conflicts; validate with tests
- The optimal factor depends on the kernel's register and shared memory usage

## Runtime Pitfalls

- **Coalescing lost by the blocked index** — `base = tid*C` plus an unrolled k makes adjacent threads touch addresses C elements apart, so each warp load spans many more memory sectors and bandwidth drops; the kernel stays correct but slows. Fix/check: use the interleaved form `i + k*blockDim` (or vectorized per-thread loads) and check sectors per request.
- **Grid formula drops the remainder** — `GRID = (N/COARSEN + BLOCK - 1)/BLOCK` truncates, so when N is not divisible by COARSEN the final elements are never processed and the output tail stays stale. Fix/check: use `(N + C*BLOCK - 1)/(C*BLOCK)` and add an in-kernel `i < N` guard.
- **Halo reads before the tile is loaded** — coarsened stencil threads read `in[i-1]`/`in[i+1]` across run boundaries; if shared memory holds only each thread's C elements, boundary reads hit uninitialized or other-block data and the edges are wrong. Fix/check: load C+2 elements per thread (or halo from global) and barrier before compute.
- **Grid too small to fill the device** — a large coarsening factor on a modest N leaves fewer blocks than SMs, so most of the GPU idles and the kernel is slower than the uncoarsened version. Fix/check: cap C so grid_size stays at or above the SM count, or use a grid-stride loop with a fixed grid.
- **Register or shared growth per thread** — keeping C elements live plus unrolled code raises registers and per-block shared usage; past the limit ptxas spills or the launch fails with cudaErrorLaunchOutOfResources (701). Fix/check: check spill bytes and smem per block for each C and stage one tile instead of C private copies.
- **Bank conflicts from stride C** — if each thread's C elements are stored contiguously in shared memory, warp accesses at step k stride by C and collide in the same bank, serializing shared loads. Fix/check: store transposed or interleaved and measure bank-conflict counters.

## References

- CUDA C++ Programming Guide §5.2 "Thread Hierarchy"
- CUDA C++ Best Practices Guide §11.3 "Thread and Block Heuristics"
- CUDA C++ Best Practices Guide §9 "Performance Metrics" (occupancy and its relation to
  performance)
