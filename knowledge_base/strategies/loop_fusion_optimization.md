# loop_fusion_optimization

## Overview
- Target architecture: all
- Bottleneck type: memory bandwidth / global memory access count
- Expected gain: medium (typically 20%-80%, depending on the memory traffic reduction from fusion)

## Principle

Loop fusion merges multiple loops that traverse the same data into a single loop, so the data is loaded only once and all computation steps are completed in that one pass, reducing global memory read/write traffic.

On GPUs, memory bandwidth is often the bottleneck. Multiple independent kernels or loops each read the data once and write results once; the memory traffic is the sum over all N passes. After fusion:
- Data loaded from global memory into registers / shared memory is used for all computation steps in a single pass
- Intermediate results are passed directly through registers or shared memory, never written back to global memory
- Only the final result is written back once

The CUDA C++ Best Practices Guide stresses the importance of reducing global memory accesses - every kernel launch introduces global memory read/write overhead; if multiple steps can be done inside a single kernel, that traffic is saved.

The opposite of loop fusion is loop distribution / fission, which is sometimes necessary too (e.g., to reduce register pressure or increase parallelism), but in most bandwidth-bound scenarios fusion wins.

## Applicable Scenarios

- Multiple consecutive kernels or loops process the same data set, each step reading and writing global memory
- Intermediate results only flow between adjacent steps and do not need to be globally visible
- Each step is relatively small, and the whole chain is memory-bandwidth-bound
- NCU shows DRAM traffic far larger than the amount of computation (low arithmetic intensity)
- Multiple independent element-wise operations can be merged into a single kernel

## Implementation Notes

1. **Identify fusible loops/kernels**: look for step chains whose input/output forms a pipeline and whose intermediate results are not consumed externally. Typical patterns:
   - Multiple element-wise operations (A→B→C→D) can be merged into one kernel
   - Normalization + activation + quantization can be done in one kernel
   - Data reshuffling + scaling + type conversion can be merged

2. **Merge kernels**: put the computation logic of multiple kernels into one kernel, keeping intermediate variables in registers instead of writing them to memory.

3. **Choose an appropriate thread mapping**: the fused kernel must still keep good memory access patterns (coalescing) and simple index computation.

4. **Handle the shared memory case**: if the original kernels used shared memory for tiling, coordinate the per-step shared memory usage after fusion to avoid conflicts.

5. **Consider register pressure**: fusion increases the number of live intermediate variables per thread, raising register pressure. If register pressure gets so high that occupancy drops, consider partial fusion or no fusion.

6. **Qualify pointers with `__restrict__`**: helps the compiler's alias analysis and improves optimization of the fused code.

## Code Example

```cuda
// Example: fuse three element-wise kernels into one
// Before: three kernels, each step reads and writes global memory
__global__ void scale_kernel(float* out, const float* in, float s, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = in[i] * s;  // read in, write out (= intermediate1)
}
__global__ void bias_kernel(float* out, const float* in, float b, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = in[i] + b;  // read intermediate1, write intermediate2
}
__global__ void relu_kernel(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = fmaxf(in[i], 0.0f);  // read intermediate2, write out
}
// Total memory traffic: read 3N + write 3N = 6N floats

// After: fused into one kernel
__global__ void fused_scale_bias_relu(float* out, const float* in,
                                       float s, float b, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float x = in[i];        // read from global only once
        x = x * s + b;          // everything computed in registers
        x = fmaxf(x, 0.0f);
        out[i] = x;             // write to global only once
    }
}
// Total memory traffic: read N + write N = 2N floats (2/3 reduction)

// Example: fused reduction + normalization (two steps merged into one kernel)
// Before: reduction kernel → compute mean → normalization kernel (data read twice)
// After: one kernel does the block-level reduction in shared memory, then normalizes directly
__global__ void fused_reduce_normalize(float* out, const float* in, int N) {
    // One slot per warp (blockDim.x / 32); this example assumes blockDim.x == 256,
    // so 8 warps write the 8 slots without a data race
    __shared__ float block_sum[8];

    int tid = threadIdx.x;
    float sum = 0.0f;
    float vals[8];  // cache local values in registers

    // Step 1: load data into registers while accumulating
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int idx = blockIdx.x * 256 * 8 + tid + i * 256;
        if (idx < N) {
            vals[i] = in[idx];
            sum += vals[i];
        }
    }

    // In-block reduction to compute the mean (warp shuffle)
    unsigned int mask = 0xffffffff;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(mask, sum, offset);
    }
    if (tid % 32 == 0) block_sum[tid / 32] = sum;  // lane 0 of each warp stores its warp sum
    __syncthreads();
    if (tid < 32) {
        sum = (tid < blockDim.x / 32) ? block_sum[tid] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(mask, sum, offset);
        }
    }
    __syncthreads();
    if (tid == 0) block_sum[0] = sum / (blockDim.x * 8);
    __syncthreads();
    float mean = block_sum[0];

    // Step 2: normalize (data is already in register vals; no re-read from global)
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int idx = blockIdx.x * 256 * 8 + tid + i * 256;
        if (idx < N) {
            out[idx] = vals[i] - mean;
        }
    }
}
```

## Caveats

- Fusion increases kernel complexity, which may reduce readability and maintainability
- Register pressure may rise significantly, reducing occupancy or even causing register spilling; monitor it with `-Xptxas=-v`
- If the fused kernel has too many instructions, instruction cache (I-cache) pressure may increase
- Some steps may want different block sizes or grid configurations; fusion forces a single configuration, which may not be optimal for each step
- Fusing several compute-intensive steps can shift the kernel from bandwidth-bound to compute-bound, shrinking the benefit
- If an intermediate result is needed elsewhere or must be debugged via checkpoints, fusion is not possible
- Conflicting shared memory usage must be handled carefully; use `__syncthreads()` to coordinate when necessary

## References

- CUDA C++ Best Practices Guide §10 "Memory Optimizations" (general strategies for reducing global memory access)
- CUDA C++ Best Practices Guide §12 "Instruction Optimization" (instruction-level efficiency and loop optimizations)
- CUDA C++ Programming Guide §8.3.2 "Device Memory Accesses" (memory performance and coalescing)
- CUDA C++ Best Practices Guide §10.2.7.1 "Register Pressure" (register pressure and optimization tradeoffs)
