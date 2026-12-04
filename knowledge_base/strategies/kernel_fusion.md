# kernel_fusion

## Overview
- Target architecture: all
- Bottleneck type: API overhead / memory bandwidth (redundant reads/writes across kernels)

## Principle

When a program consists of many short kernels, the per-launch overhead of each kernel (about 1-5 us) plus the global memory reads/writes of intermediate results become the performance bottleneck. Kernel fusion merges multiple consecutive kernels into one, eliminating launch overhead and intermediate data movement.

Compared with the `hybrid_bound.fused_operations` strategy, this one targets the **API-overhead-dominated** scenario — the kernels themselves are very short, and launch overhead is a large fraction of total time. After fusion the total instruction count is unchanged, but the number of launches drops and device utilization improves significantly.

Typical fusion patterns:
- Consecutive element-wise operations (scale -> bias -> activation)
- Reduction + downstream element-wise operations (e.g. LayerNorm)
- Multiple processing steps over the same data stream (preprocessing -> compute -> postprocessing)

Source anchor: CUDA C++ Best Practices Guide §10.1 "Data Transfer Between Host and Device". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/epilogue/threadblock/epilogue_with_visitor.h`.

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

## Runtime Pitfalls

- **Merged kernels have different work distributions** — the code keeps the smaller stage's grid while a later stage needs a larger range, so elements beyond that range are never processed and the output is silently incomplete. Fix/check: launch the union grid with a per-stage guard, or verify that all fused stages share identical geometry.
- **Cross-block dependency fused behind `__syncthreads()`** — `__syncthreads()` orders only one block, so a stage that needs a neighbor block's result reads stale data at tile edges; the kernel runs cleanly and produces wrong boundary values. Fix/check: fuse only block-local dependencies, or use a cooperative launch with a grid-wide barrier.
- **Intermediate written to a buffer another stage still reads** — reusing an input buffer for the intermediate aliases the data, so the later stage consumes overwritten values with no error. Fix/check: use distinct buffers marked `__restrict__`, or prove the stages do not overlap within an iteration.
- **Fused kernel spills registers** — the larger body pushes live values past the register file, and the resulting local-memory traffic can make the fused version slower than the original sequence. Fix/check: compare `-Xptxas=-v` local bytes and NCU local-memory throughput before and after fusion, and split the epilogue when spilling is significant.
- **Stage bounds check dropped in the fused body** — a stage that originally had a smaller range indexes past its data when executed under the larger grid, raising `cudaErrorIllegalAddress` (700). Fix/check: keep every stage's own index guard in the fused kernel.
- **Shared-memory size not updated for the fused body** — the merged kernel uses more shared memory than either original while the launch still passes the old dynamic byte count, so the kernel overruns its region or fails with `cudaErrorInvalidValue` (1). Fix/check: compute the fused footprint and pass it, with the opt-in set when it exceeds the static limit.

## References

- CUDA C++ Best Practices Guide §10.1 "Data Transfer Between Host and Device" (minimize data transfers)
- CUDA C++ Best Practices Guide §10.1.2 "Asynchronous and Overlapping Transfers with Computation"
- CUDA C++ Programming Guide §6.2.8 "Asynchronous Concurrent Execution"
- CUTLASS: Epilogue fusion (GEMM + bias + activation)
