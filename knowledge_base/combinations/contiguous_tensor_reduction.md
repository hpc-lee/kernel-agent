# contiguous_tensor_reduction

## Overview
- Members (in application order): vectorized_memory_access -> memory_coalescing_optimization -> block_reduction_pattern -> instruction_reordering -> grid_size_optimization
- Target architecture: all
- Bottleneck type: memory bandwidth / LSU throughput / insufficient parallelism (vectorized coalesced loads and a block reduction raise throughput and fill the grid)

## Principle
`vectorized_memory_access` and `memory_coalescing_optimization` shape the load phase: the reduced (inner) rank is the contiguous rank, so each thread issues 16-byte vector loads (float4) and consecutive threads cover consecutive vectors, giving one fully coalesced 128-byte transaction per warp per load. `instruction_reordering` structures the accumulation: issue four vector loads per loop iteration before reducing any of them, and keep the per-thread accumulator as a vector-wide fragment reduced to a scalar at the end, so four independent FMA chains (ILP) replace one serial chain. `block_reduction_pattern` is the CTA-level merge: each thread stores its scalar into a shared-memory workspace, then a halving loop (`thread_count /= 2` per round, two `__syncthreads()` per round, stride = thread_count) reduces the block; this is the classic tree in shared memory. `grid_size_optimization` covers the outer (output) index space: output elements are mapped with a grid-stride loop over the outer grid dimension, and when the grid has a third dimension the CTA reduction result is redirected to a device workspace instead of the destination, so a second grid pass (or second kernel) combines the per-CTA partials — the grid acts as a third reduction level when parallelism demands it.

Three latent traps keep reproducing under this combination; fix them before adapting it:
1. **Row-base alignment**: the float4 base `src + idx_linear * inner_count` is 16-byte-aligned
   only if `inner_count % VEC == 0` (and `src` itself is 16-byte-aligned — true for a torch
   tensor's storage start, not guaranteed after a slice). With fp32 feature dims that are odd
   multiples (e.g. inner rank = 1000), row `i>0` starts at a 4-byte-odd offset and the
   `float4*` reinterpret traps at run time. Guard: only take the vector path when
   `(reinterpret_cast<uintptr_t>(row_base) & 15) == 0`, otherwise fall back to scalar loads.
2. **Boundary guard must be `linear_idx + VEC <= inner_count`**, not `linear_idx < inner_count`:
   a partial vector at the row end reads into the NEXT row (silent wrong-sum) and, on the last
   row, past the allocation. Standard fix: `vec_count = inner_count / VEC` per row,
   vector-reduce only full vectors, then a short scalar loop for the `inner_count % VEC` tail.
3. **The shared-workspace halving loop requires `blockDim.x * blockDim.z` to be a power of
   two**: with a non-power-of-two count the `thread_count /= 2` tree drops elements (e.g.
   count = 3 folds index 1 but never index 2). Either launch such that the reduction group is
   a power of two, or pre-fold to the largest power of two <= count before the halving tree.
Structural caveats: with `seg_len = ceil(inner_count / group_threads)` the LAST segment is
shorter and may be empty, so loop over the tail's own clamped count rather than `seg_len`; a
`gridDim.z > 1` workspace must be sized `outer_count * gridDim.z`; and `atomicAdd` must target
`dst[idx_linear]`, never a raw `threadIdx`-derived index, which writes outside `dst`.

## Applicable Scenarios
- a contiguous tensor reduction over a long row-major axis
- NCU shows low SM utilization together with long dependency stalls
- vector loads are possible but the reduction chain is serial
- the number of output elements is large enough to fill the grid

## Code Example
```cuda
// Contiguous tensor reduction (e.g. sum over the contiguous K rank, NC layout).
// Reference: a contiguous tensor-reduction kernel with a block workspace.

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
