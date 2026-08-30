# kernel_fusion

## Overview
- Target architecture: all
- Bottleneck type: API overhead / memory bandwidth (redundant reads/writes across kernels)
- Expected gain: medium-high (2x-5x when there are many small kernels)

## Principle

When a program consists of many short kernels, the per-launch overhead of each kernel (about 1-5 us) plus the global memory reads/writes of intermediate results become the performance bottleneck. Kernel fusion merges multiple consecutive kernels into one, eliminating launch overhead and intermediate data movement.

Compared with the `hybrid_bound.fused_operations` strategy, this one targets the **API-overhead-dominated** scenario — the kernels themselves are very short, and launch overhead is a large fraction of total time. After fusion the total instruction count is unchanged, but the number of launches drops and device utilization improves significantly.

Typical fusion patterns:
- Consecutive element-wise operations (scale -> bias -> activation)
- Reduction + downstream element-wise operations (e.g. LayerNorm)
- Multiple processing steps over the same data stream (preprocessing -> compute -> postprocessing)

## Applicable Scenarios

- Many short kernels (each < 100 us) executed in sequence
- NCU shows low GPU utilization with large gaps between kernel launches
- Intermediate results are transient and not consumed externally
- Consecutive kernels share the same work distribution (e.g. all element-wise, one element per thread)
- Using CUDA Graphs still leaves many kernel nodes, with large graph traversal overhead

## Implementation Notes

1. Identify fusable kernel sequences:
   - The computation order is linear (the previous kernel's output is the next kernel's input)
   - Work distribution is similar (same grid/block dimensions)
   - Intermediate results need not be preserved
2. Merge the compute logic of multiple kernels into a single kernel function
3. Keep intermediate results in registers; do not write them to global memory
4. If there are data dependencies (e.g. compute the sum first, then normalize), use shared memory + warp reduction inside the same kernel
5. Use `__syncthreads()` appropriately to keep block-level data consistent
6. Control fusion depth: fusing too many operations can increase register pressure

## Code Example

```cuda
// Original: 3 kernels, 3 launches + 2 intermediate write-back/read-back rounds
__global__ void mul_scale(float* out, const float* in, float s, int N) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < N) out[i] = in[i] * s;
}
__global__ void add_bias(float* out, const float* in, float b, int N) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < N) out[i] = in[i] + b;
}
__global__ void apply_relu(float* out, const float* in, int N) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < N) out[i] = max(in[i], 0.0f);
}

// Host-side invocation
void original_pipeline(float* out, const float* in, int N) {
    float* tmp1, * tmp2;
    cudaMalloc(&tmp1, N * sizeof(float));
    cudaMalloc(&tmp2, N * sizeof(float));

    mul_scale<<<(N+255)/256, 256>>>(tmp1, in, 2.0f, N);
    add_bias<<<(N+255)/256, 256>>>(tmp2, tmp1, 1.0f, N);
    apply_relu<<<(N+255)/256, 256>>>(out, tmp2, N);

    cudaFree(tmp1);
    cudaFree(tmp2);
}

// Fused: 1 kernel
__global__ void fused_scale_bias_relu(float* out, const float* in,
                                       float scale, float bias, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float x = in[i];          // read global once
        x = x * scale + bias;     // all compute in registers
        x = max(x, 0.0f);
        out[i] = x;               // write global once
    }
}

// Host side: single launch
void fused_pipeline(float* out, const float* in, int N) {
    fused_scale_bias_relu<<<(N+255)/256, 256>>>(out, in, 2.0f, 1.0f, N);
}
```

## Caveats

- The fused kernel is larger, compile time grows, and register usage may increase
- If the fused kernels have different grid/block configurations, they must be unified, which can cost performance
- Overly deep fusion can spill registers to local memory and hurt performance instead
- Debugging becomes harder (single-step debugging must locate issues inside a big kernel)
- For sequences with complex data dependencies, fusion may not be straightforward
- Complementary to CUDA Graphs: fusion reduces the number of nodes, while graphs reduce the launch overhead of the remaining nodes

## References

- CUDA C++ Best Practices Guide §10.1 "Data Transfer Between Host and Device" (minimize data transfers)
- CUDA C++ Best Practices Guide §10.1.2 "Asynchronous and Overlapping Transfers with Computation"
- CUDA C++ Programming Guide §6.2.8 "Asynchronous Concurrent Execution"
- CUTLASS: Epilogue fusion (GEMM + bias + activation)
