# work_per_thread_increase

## Overview
- Target architecture: all
- Bottleneck type: parallelism / insufficient compute throughput
- Expected gain: medium (usually 10%-40%, more in extreme cases)

## Principle

CUDA GPU performance relies on massive thread-level parallelism to hide instruction and memory
latency. When each thread handles too few data elements, the thread count is limited, the GPU is
hard to keep occupied (low occupancy), and the SM scheduler cannot find enough executable warps
to hide latency.

Increasing the work per thread (each thread processes multiple data elements) lets the same input
size run with a larger grid/block configuration, raising the number of active warps so the SM
scheduler has more candidate warps to switch between -- hiding memory and arithmetic latency
better. At the same time, multi-element processing per thread makes it easier for the compiler to
exploit instruction-level parallelism (ILP) and loop unrolling, raising per-thread arithmetic
throughput.

## Applicable Scenarios

- The kernel's threads each process exactly 1 output element (the typical
  `idx = blockIdx.x*blockDim.x + threadIdx.x; out[idx] = ...`)
- NCU shows Achieved Occupancy far below Theoretical Occupancy, or low SM utilization
- Fine-grained compute tasks where thread launch overhead dominates
- The grid size cannot cover all SMs (e.g., N is tiny, far smaller than SM count x block size)

## Implementation Notes

1. Choose the elements per thread (usually 4, 8, 16, depending on register pressure and problem
   size)
2. Use a grid-stride loop:
   `for (int i = idx; i < N; i += gridDim.x * blockDim.x)`,
   so each thread processes multiple elements striding across the grid
3. For vectorization-friendly operations (e.g., element-wise arithmetic), use vector types
   (`float4` / `int4`) to load/store multiple elements at once and raise memory bandwidth
   utilization
4. Combine with loop unrolling (`#pragma unroll`) to expose more independent instructions and
   strengthen ILP
5. Adjust dynamically: use more work per thread for large N, fall back to 1 element for small N

## Code Example

```cuda
// ELEMS_PER_THREAD elements per thread with a grid-stride loop
template<int ELEMS_PER_THREAD>
__global__ void vector_add(float* out, const float* a, const float* b, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    #pragma unroll
    for (int i = idx; i < N; i += stride) {
        out[i] = a[i] + b[i];
    }
}

// Or vectorized with float4
__global__ void vector_add_float4(float* out, const float* a, const float* b, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    float4* out4 = reinterpret_cast<float4*>(out);
    const float4* a4 = reinterpret_cast<const float4*>(a);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    int N4 = N / 4;

    for (int i = idx; i < N4; i += stride) {
        float4 av = a4[i];
        float4 bv = b4[i];
        out4[i] = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
    }
    // handle the tail
    for (int i = N4 * 4 + idx % 4; i < N; i += stride) {
        out[i] = a[i] + b[i];
    }
}
```

## Caveats

- Too much work per thread increases register pressure and can lower occupancy -- trade off
- The grid-stride loop stays correct even when the grid is smaller than the data size, but
  watch the bounds checks
- Vectorization requires memory alignment (16-byte alignment is best for float4)
- For kernels with branches, more work per thread can worsen warp divergence
- The optimal value must be measured on the specific architecture and kernel resource usage

## References

- CUDA C++ Programming Guide §5.2 "Thread Hierarchy" (grid/block dimension design)
- CUDA C++ Best Practices Guide §11.3 "Thread and Block Heuristics" (thread and block
  heuristics)
- CUDA C++ Programming Guide §8.2 "Maximize Utilization" (maximizing GPU utilization)
