# fused_operations

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: mixed (redundant memory reads/writes between multi-step operations)

## Principle

Kernel fusion merges several consecutive computation steps into a single kernel, avoiding writing intermediate results to global memory and reading them back. The typical pattern is:

```
kernel_A → global mem → kernel_B → global mem → kernel_C
```
fused into:
```
fused_kernel { step A → step B → step C } → global mem
```

Benefits of fusion:
- Reduces global memory traffic (intermediate results stay in registers / shared memory)
- Eliminates multiple kernel launch overheads
- Increases per-thread arithmetic intensity, making better use of the compute units

Common fusion scenarios:
- Fusing multiple element-wise operations
- Fusing normalization + activation (e.g. LayerNorm + ReLU)
- GEMM / convolution + bias + activation (epilogue fusion)
- Fusing a reduction with a downstream operation

Launcher-side note: when the sequence is many short kernels and launch overhead dominates, the same fusion also reduces launch count and graph-node count. The fusion body still lives in the kernel; host code can only capture the already-fused sequence. Pair it with CUDA Graphs and stream-ordered allocation rather than trying to merge kernels from the launcher.

## Applicable Scenarios

- Multiple small consecutive kernels whose intermediate results are transient and need not be preserved
- Each individual kernel is memory-bound; fusing raises arithmetic intensity
- The current pipeline contains multiple element-wise transforms, normalizations, activations, etc.
- NCU shows many short kernels and low device utilization

## Implementation Notes

1. Identify fusable operation sequences:
   - Inputs and outputs have one-to-one or many-to-one mappings (element-wise, reduction, etc.)
   - Intermediate results are not consumed externally
2. Merge the compute logic of the operations into a single kernel
3. Store intermediate values in local variables (registers) instead of writing them back to global memory
4. For operations with data dependencies (e.g. normalization needs mean/variance first), complete the reduction + normalization inside the same kernel
5. Plan shared memory usage carefully to avoid resource conflicts
6. Control fusion depth: fusing too many operations can increase register pressure and lower occupancy

## Code Example

```cuda
// Example 1: element-wise fusion
// Original: 3 kernels
__global__ void scale_kernel(float* out, const float* in, float s, int N) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < N) out[i] = in[i] * s;
}
__global__ void bias_kernel(float* out, const float* in, float b, int N) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < N) out[i] = in[i] + b;
}
__global__ void relu_kernel(float* out, const float* in, int N) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < N) out[i] = max(in[i], 0.0f);
}

// Fused: 1 kernel
__global__ void fused_scale_bias_relu(float* out, const float* in,
                                       float scale, float bias, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float x = in[i];          // read once
        x = x * scale + bias;     // scale + bias (in registers)
        x = max(x, 0.0f);         // ReLU (in registers)
        out[i] = x;               // write once
    }
}

// Example 2: LayerNorm fusion (reduction + element-wise)
// Launch this single-row example with gridDim.x == 1 and blockDim.x == BLOCK_SIZE.
template<int BLOCK_SIZE>
__global__ void fused_layernorm(float* out, const float* in,
                                 const float* gamma, const float* beta,
                                 int N, float eps) {
    __shared__ float s_sum[32];
    __shared__ float s_sum_sq[32];

    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    float sum = 0.0f, sum_sq = 0.0f;
    // Grid-stride computation of sum and sum_sq
    for (int i = tid; i < N; i += BLOCK_SIZE) {
        float x = in[i];
        sum += x;
        sum_sq += x * x;
    }

    // Warp reduction of sum
    for (int d = 16; d > 0; d >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, d);
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, d);
    }
    if (lane_id == 0) {
        s_sum[warp_id] = sum;
        s_sum_sq[warp_id] = sum_sq;
    }
    __syncthreads();

    // Warp 0 performs the final reduction
    int num_warps = BLOCK_SIZE / 32;
    if (warp_id == 0) {
        sum = (lane_id < num_warps) ? s_sum[lane_id] : 0.0f;
        sum_sq = (lane_id < num_warps) ? s_sum_sq[lane_id] : 0.0f;
        for (int d = 16; d > 0; d >>= 1) {
            sum += __shfl_down_sync(0xffffffff, sum, d);
            sum_sq += __shfl_down_sync(0xffffffff, sum_sq, d);
        }
        if (lane_id == 0) {
            s_sum[0] = sum / N;
            s_sum_sq[0] = sum_sq / N;
        }
    }
    __syncthreads();

    // All threads normalize (inside the same kernel; no write-back and re-read)
    float mean = s_sum[0];
    float var = s_sum_sq[0] - mean * mean;
    float inv_std = rsqrt(var + eps);

    for (int i = tid; i < N; i += BLOCK_SIZE) {
        float x = in[i];
        float normed = (x - mean) * inv_std * gamma[i] + beta[i];
        out[i] = normed;
    }
}
```

## Caveats

- Fusion can increase a single kernel's register usage and lower occupancy
- The fused kernel is more complex and harder to debug
- If operations have complex data dependencies, fusion may not pay off
- Fusion is not always beneficial: if each kernel is already compute-bound, the gain is limited
- Control the fusion granularity: overly deep fusion can spill registers to local memory
- Pairing with CUDA Graphs: launching a large fused kernel through a graph further reduces launch overhead

## Runtime Pitfalls

- **Fused normalization has no row or batch offset** — the kernel reduces over elements starting at index 0 and applies scale and bias at the same indices, so calling it per row without a row base normalizes every row with the first row's statistics; rows beyond the first are silently wrong. Fix/check: pass a row pointer or base offset, or launch one block per row, and validate each row against a reference.
- **Full-mask shuffle in a partial warp** — `__shfl_down_sync(0xffffffff, ...)` executed by a block whose last warp has inactive lanes reads values from inactive threads, corrupting the reduction and potentially hanging. Fix/check: pad the block to a warp multiple or use the active mask gathered with `__ballot_sync`.
- **Missing barrier between warp partials and the final reduction** — warp 0 reads the shared partial sums before the other warps wrote them, so the mean and variance come out as garbage with no CUDA error. Fix/check: place `__syncthreads()` after the per-warp writes and again after warp 0 publishes the result.
- **Fusion across a boundary the block cannot see** — merging a stage whose consumer needs neighboring blocks' results leaves tile-edge values stale, producing wrong output only at block boundaries. Fix/check: verify the dependency is block-local; otherwise keep the stages separate or use a cooperative grid synchronization.
- **Register pressure turns the fused kernel into a spill** — combining several stages pushes live values past the register budget, so global traffic is traded for local-memory traffic and the kernel runs slower than the unfused chain. Fix/check: check `-Xptxas=-v` local memory and NCU local load/store counts, and split the fusion when spilling appears.
- **Original launch geometry reused for the merged kernel** — the fused kernel needs the union of the stages' index ranges; launching with the smaller stage's grid leaves the tail of the larger range unprocessed. Fix/check: size the grid for the largest stage and bounds-check each stage independently.

## References

- CUDA C++ Best Practices Guide §10.1 "Data Transfer Between Host and Device" (minimize data transfers)
- CUDA C++ Best Practices Guide §10.1.2 "Asynchronous and Overlapping Transfers with Computation"
- CUDA C++ Programming Guide §10.6 "Synchronization Functions"
- CUTLASS: epilogue fusion patterns (GEMM + bias + activation)
- Source anchor: CUDA C++ Best Practices Guide §10.1 "Data Transfer Between Host and Device". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/epilogue/threadblock/epilogue_with_visitor.h`.
