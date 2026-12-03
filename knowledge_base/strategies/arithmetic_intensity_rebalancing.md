# arithmetic_intensity_rebalancing

## Overview
- Target architecture: all
- Bottleneck type: mixed (changing the direction of arithmetic intensity)
- Expected gain: high (algorithm-level improvements typically 2x-10x or more)

## Principle

When a kernel is in a mixed compute-and-memory bottleneck, low-level optimizations alone (e.g., vectorization, prefetching) have limited effect.
The way out is to **change the arithmetic intensity of the algorithm itself**:

- **Increase arithmetic intensity** (push from memory-bound toward compute-bound):
  - Increase data reuse (larger tiles, replace loads with more recomputation)
  - Use compute-intensive algorithms instead of memory-intensive ones (e.g., FFT instead of direct convolution, Strassen matrix multiplication)
  - Recompute instead of store (e.g., recomputing forward activations in backpropagation instead of saving them)

- **Decrease arithmetic intensity** (push from compute-bound toward memory-bound):
  - Preprocessing + lookup table (LUT) instead of repeated computation
  - Lower precision (FP16 / BF16 / INT8)
  - Sparsification (skip zero-value computation)

The goal is to push the kernel to the saturation point of the hardware performance roofline — whether saturated on memory bandwidth
or on compute throughput, both are better than the unsaturated state of a mixed bottleneck.

## Applicable Scenarios

- The kernel saturates neither memory bandwidth nor compute units
- NCU shows moderate SM utilization, with neither memory nor compute at peak
- The algorithm level has room for optimization (e.g., replaceable with a more efficient algorithm)
- Precision/numeric range permits adjustment (e.g., lower precision or approximate algorithms are acceptable)

## Implementation Notes

1. **Roofline analysis**: first determine the kernel's position in the roofline model
   - Measure the actual arithmetic intensity (FLOPs / Byte)
   - Compare against the hardware's memory bandwidth and compute peak
2. **If memory-bound**:
   - Increase tile size to increase data reuse
   - Use recomputation to reduce global memory reads/writes
   - Consider changing the algorithm (e.g., direct convolution -> FFT / Winograd convolution)
3. **If compute-bound**:
   - Replace repeated computation with a lookup table
   - Reduce data precision (FP32 -> FP16/BF16 -> INT8)
   - Exploit Tensor Cores (WMMA / MMA)
4. **Validate correctness**: algorithm changes can affect numerical precision or result correctness
5. **Optimize incrementally**: validate on a sub-module first, then apply globally

## Code Example

```cuda
// Example: push a memory-bound element-wise pipeline toward the compute-efficient
// region via fusion + lookup table
// Before: multiple kernels executed sequentially, intermediate results written to global memory
// After: fused into a single kernel, intermediate results kept in registers

// Original (3 kernels, 2 intermediate write-backs)
__global__ void step1(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = sin(in[i]) * 2.0f;
}
__global__ void step2(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = exp(in[i]) + 1.0f;
}
__global__ void step3(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = log(in[i]);
}

// Fused (1 kernel, intermediate results kept in registers)
__global__ void fused_pipeline(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float x = in[i];
        x = sin(x) * 2.0f;      // step1 (in registers)
        x = exp(x) + 1.0f;      // step2 (in registers)
        x = log(x);             // step3 (in registers)
        out[i] = x;             // single write-back
    }
}

// Another direction: lookup table instead of expensive computation (lower arithmetic intensity)
__device__ float fast_sin(float x) {
    // Use LUT + linear interpolation instead of sin()
    // ... lookup table implementation
}
```

## Caveats

- Algorithmic optimization may introduce precision loss or numerical stability problems; validate
- The recompute-vs-store tradeoff depends on the specific hardware parameters (bandwidth vs. compute speed ratio)
- Lookup tables may increase shared memory / constant memory usage
- Sparsification / low precision may require a wholesale algorithm restructure with substantial changes
- Algorithmic gains usually far exceed low-level optimizations; prioritize them
- Some algorithmic optimizations can significantly increase code complexity; weigh maintainability

## References

- CUDA C++ Best Practices Guide §19.1 "Overall Performance Optimization Strategies"
- CUDA C++ Programming Guide §8.1 "Overall Performance Optimization Strategies" (arithmetic intensity and performance)
- Roofline Model: "Roofline: An Insightful Visual Performance Model for Multicore Architectures"
- CUDA C++ Programming Guide §10.7 "Mathematical Functions" (performance comparison of math functions)
