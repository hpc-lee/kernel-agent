# gemm_softmax_fusion

## Overview
- Members (in application order): fused_operations -> warp_reduction_pattern -> warp_level_primitives -> fast_math_optimization
- Target architecture: all
- Applicable SM: all
- Bottleneck type: hybrid (GEMM epilogue and softmax are separate kernels; the intermediate round-trip limits both sides)

## Principle
`fused_operations` is the structural step: GEMM and the row-wise softmax become a single kernel launch, eliminating the intermediate global write/read of the GEMM result. It carries the GEMM accumulator fragments from registers directly into the softmax epilogue, so the row max/sum passes read registers and shared memory instead of round-tripping through global memory. `warp_reduction_pattern` performs the per-row max and sum reductions with five `__shfl_down_sync` rounds each, and `warp_level_primitives` supplies the machinery itself — the `_sync`-suffixed shuffles with the full `0xffffffff` mask, which need no `__syncthreads()`. `fast_math_optimization` supplies `__expf` and the fast reciprocal for the normalization divide. The handoff chain in the epilogue: reduce the row max, subtract it, apply `__expf`, reduce the row sum, multiply by the reciprocal, and write both the normalized output and the softmax output from the same registers; rows split across threadblocks are reconciled by a small final-reduction kernel, which is the only separate launch left.

## Applicable Scenarios
- a GEMM is followed immediately by a row-wise softmax
- the intermediate matrix is written and read only once
- a softmax row fits in registers/shared memory or can be reduced in the epilogue
- the tolerance permits fused fast-exp approximations

## Code Example

```cuda
// GEMM + row softmax fused into one launch (epilogue fusion pattern).
// Mainloop: standard register-tiled MMA accumulating C into registers.

__device__ float warp_reduce_max(float v) {   // warp_reduction_pattern / warp_level_primitives
    unsigned m = 0xffffffff;   // full mask: all 32 lanes participate
    v = fmaxf(v, __shfl_down_sync(m, v, 16));
    v = fmaxf(v, __shfl_down_sync(m, v, 8));
    v = fmaxf(v, __shfl_down_sync(m, v, 4));
    v = fmaxf(v, __shfl_down_sync(m, v, 2));
    v = fmaxf(v, __shfl_down_sync(m, v, 1));
    return v;   // row max in lane 0
}

__device__ float warp_reduce_sum(float v) {
    unsigned m = 0xffffffff;
    v += __shfl_down_sync(m, v, 16);
    v += __shfl_down_sync(m, v, 8);
    v += __shfl_down_sync(m, v, 4);
    v += __shfl_down_sync(m, v, 2);
    v += __shfl_down_sync(m, v, 1);
    return v;   // row sum in lane 0
}

__global__ void gemm_softmax_fused(const float* A, const float* B,
                                   float* out, float* soft_out, int M, int N, int K) {
    float acc[TILE_M / 32][TILE_N / 32] = {0};   // fused_operations: keep GEMM result in registers

    // ... mainloop: load tiles, mma_compute(acc, ...) (omitted for brevity) ...

    // === Epilogue: softmax fused onto the GEMM accumulator (no global round trip) ===
    // Each thread owns acc elements of one output row; reduce max and sum within the row.
    float x = acc[threadIdx.x / 32][threadIdx.x % 32];   // this lane's element
    float row_max = warp_reduce_max(x);                  // max over the row's lanes
    row_max = __shfl_sync(0xffffffff, row_max, 0);       // broadcast lane 0's result

    float e = __expf(x - row_max);                       // fast_math_optimization: __expf
    float row_sum = warp_reduce_sum(e);
    row_sum = __shfl_sync(0xffffffff, row_sum, 0);

    float inv_sum = __fdividef(1.0f, row_sum);           // fast reciprocal instead of x / y
    out[gidx] = e * inv_sum;                             // normalized output
    soft_out[gidx] = e * inv_sum;                        // softmax output IS the normalized
                                                         // value — `e` alone is the
                                                         // UN-normalized exponential (rows
                                                         // would not sum to 1)
}

// Host side: single launch — kernel_fusion removed the separate softmax kernel and
// the intermediate global buffer.
```

## References
- CUTLASS: examples/35_gemm_softmax/gemm_with_softmax.h, examples/35_gemm_softmax/gemm_with_epilogue_visitor.h, include/cutlass/epilogue/threadblock/epilogue_visitor_with_softmax.h (EpilogueVisitorSoftmax: warp-reduced max/sum, fast_exp, partial-row final reduction)
- Member strategy docs: strategies/fused_operations.md, strategies/warp_reduction_pattern.md, strategies/warp_level_primitives.md, strategies/fast_math_optimization.md
