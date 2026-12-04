# contiguous_tensor_reduction

## Overview
<!-- TODO: risk profile stats pending from user -->
- Members (in application order): vectorized_memory_access -> memory_coalescing_optimization -> block_reduction_pattern -> instruction_reordering -> grid_size_optimization
- Target architecture: all
- Bottleneck type: insufficient parallelism / reduction (per-thread work is serialized and the grid is underfilled)

## Principle
`vectorized_memory_access` and `memory_coalescing_optimization` shape the load phase: the reduced (inner) rank is the contiguous rank, so each thread issues `AlignedArray` vector loads (VectorLength=4 for 16-byte float4) and consecutive threads cover consecutive vectors, giving one fully coalesced 128-byte transaction per warp per load. `instruction_reordering` structures the accumulation: CUTLASS's `tensor_reduce_affine_contiguous.h` issues `kBatchSize=4` loads per loop iteration before reducing any of them, and the per-thread accumulator is a VectorLength-wide fragment reduced to a scalar at the end, so 4 independent FMA chains (ILP) replace one serial chain. `block_reduction_pattern` is the CTA-level merge: each thread stores its scalar into a shared-memory workspace at `frag_ptr[thread_j]`, then a halving loop (`thread_count /= 2` per round, two `__syncthreads()` per round, stride = thread_count) reduces the block; this is the classic tree in shared memory. `grid_size_optimization` covers the outer (output) index space: output elements are mapped by `idx_linear = blockIdx.y * blockDim.y + threadIdx.y` with a grid-stride loop (`idx_linear += gridDim.y * blockDim.y`), and when `gridDim.z > 1` the CTA reduction result is redirected to a device workspace instead of the destination, so a second grid pass (or second kernel) combines the per-CTA partials — the grid acts as a third reduction level when parallelism demands it.

## Applicable Scenarios
- a contiguous tensor reduction over a long row-major axis
- NCU shows low SM utilization together with long dependency stalls
- vector loads are possible but the reduction chain is serial
- the number of output elements is large enough to fill the grid

## Code Example
```cuda
// Contiguous tensor reduction (e.g. sum over the contiguous K rank, NC layout).
// References: CUTLASS reduction/kernel/tensor_reduce_affine_contiguous.h

#define VEC 4            // vectorized_memory_access: float4 (16-byte) loads
#define BATCH 4          // instruction_reordering: 4 independent loads in flight

__global__ void reduce_contiguous(const float* src, float* dst,
                                  int inner_count, int outer_count) {
    __shared__ float sdata[1024];    // block_reduction_pattern: CTA workspace

    // grid_size_optimization: output element per (blockIdx.y, threadIdx.y),
    // grid-stride over the outer index space
    int64_t idx_linear = blockIdx.y * blockDim.y + threadIdx.y;

    while (idx_linear < outer_count) {
        // Loads are over the contiguous inner rank, vectorized and coalesced:
        // linear_idx strides by (blockDim.z*gridDim.z*blockDim.x)*VEC per step
        int64_t linear_idx = (threadIdx.x + blockDim.x * threadIdx.z) * VEC;

        float4 acc = {0, 0, 0, 0};
        bool not_done = true;
        while (not_done) {
            float4 frag[BATCH];          // vectorized_memory_access: float4 loads
            bool guard[BATCH];
            #pragma unroll
            for (int b = 0; b < BATCH; b++) {
                if (linear_idx < inner_count) {
                    frag[b] = reinterpret_cast<const float4*>(
                        src + idx_linear * inner_count)[linear_idx / VEC];
                    guard[b] = true;
                } else { guard[b] = false; not_done = false; }
                linear_idx += (blockDim.z * gridDim.z * blockDim.x) * VEC;
            }
            #pragma unroll
            for (int b = 0; b < BATCH; b++)   // instruction_reordering: batched reduce
                if (guard[b]) { acc.x += frag[b].x; acc.y += frag[b].y;
                                acc.z += frag[b].z; acc.w += frag[b].w; }
        }
        float reduced = acc.x + acc.y + acc.z + acc.w;   // vector -> scalar

        // block_reduction_pattern: halving tree in shared memory
        int thread_j = threadIdx.x + blockDim.x * threadIdx.z;
        int thread_count = blockDim.x * blockDim.z;
        sdata[thread_j] = reduced;
        while (thread_count > 1) {
            thread_count /= 2;
            __syncthreads();
            if (thread_j < thread_count) sdata[thread_j] += sdata[thread_j + thread_count];
            __syncthreads();
        }
        if (thread_j == 0) dst[idx_linear] = sdata[0];
        idx_linear += gridDim.y * blockDim.y;   // grid-stride over outputs
    }
}
```

## References
- CUTLASS reference: `include/cutlass/reduction/kernel/tensor_reduce_affine_contiguous.h` (AlignedArray vector loads with VectorLength, kBatchSize=4 batched load-then-reduce loop, per-thread VectorLength accumulator reduced to scalar, shared workspace with thread_count-halving reduce, idx_linear = blockIdx.y*blockDim.y+threadIdx.y outer mapping, gridDim.z>1 workspace redirect)
- Member strategy docs: strategies/vectorized_memory_access.md, strategies/memory_coalescing_optimization.md, strategies/block_reduction_pattern.md, strategies/instruction_reordering.md, strategies/grid_size_optimization.md
