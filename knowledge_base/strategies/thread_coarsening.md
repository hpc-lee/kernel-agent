# thread_coarsening

## Overview
- Target architecture: all
- Bottleneck type: parallelism / synchronization overhead / occupancy
- Expected gain: medium (10%-50%, depending on the original granularity)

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

## References

- CUDA C++ Programming Guide §5.2 "Thread Hierarchy"
- CUDA C++ Best Practices Guide §11.3 "Thread and Block Heuristics"
- CUDA C++ Best Practices Guide §9 "Performance Metrics" (occupancy and its relation to
  performance)
