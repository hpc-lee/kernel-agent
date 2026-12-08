# instruction_reordering

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: dependency latency / critical path (compute and reduction kernels)

## Principle

A GPU executes instructions from many warps, but within one warp a chain of dependent arithmetic operations still takes one instruction latency per link. When the chain is long and the independent work available is small, execution units idle even though the instruction count is non-trivial: the kernel is latency-bound on the critical path, not throughput-bound.

Instruction reordering shortens the critical path by exposing independent operations:

- **Reassociation into trees**: `((((a+b)+c)+d)+...)` has depth N; pairwise `(a+b)+(c+d)+...` has depth log2(N). The number of adds is unchanged, but more of them can issue in parallel.
- **Multiple accumulators**: split one dependent accumulator into K independent accumulators, then combine them at the end; the critical path becomes `N/K + log2(K)`.
- **Estrin's scheme**: evaluate a polynomial as `(c0+c1x) + x^2(c2+c3x) + x^4(...)` instead of Horner's serial chain, trading temporaries for a shorter chain.
- **Instruction scheduling**: interleave independent loads, FMAs, and address arithmetic so the compiler and the hardware scheduler can fill stall slots.

The transformation is legal only when the operation is associative. Floating-point addition and multiplication are not associative, so reordering changes rounding; the result must still pass the harness tolerance. Grouping several accumulators in one tensor-op warp and keeping fixed-size accumulator arrays lets the compiler unroll them into independent chains.

## Applicable Scenarios

- NCU shows long dependency stalls (`stall_wait`, `stall_short_scoreboard`) while compute pipes are underutilized.
- The hot loop is a serial reduction, dot product, scan, polynomial, or a chain of dependent FMAs.
- The operation is associative within tolerance, or the order can be changed without violating the numerical contract.
- Enough registers are available to hold the extra accumulators or temporaries.
- The compiler is not already reassociating because strict FP semantics are in effect.

## Implementation Notes

1. Locate the critical path: follow the chain of dependent instructions in the hot loop, not just the instruction count.
2. Choose the structure: pairwise tree for a reduction, K independent accumulators for a dot product, Estrin for a polynomial.
3. Unroll by a factor that matches the number of independent chains and the register budget; `#pragma unroll` alone does not create independence.
4. Handle the remainder elements with a scalar path; do not read past the array end.
5. Keep the final combine deterministic (fixed tree shape) so results are reproducible across runs.
6. If the compiler reassociates unexpectedly, use `__fmaf_rn`, `__fadd_rn`, and avoid `--use_fast_math` when strict ordering is required.
7. Re-profile: more live temporaries can raise register pressure and spill, which may negate the latency win.

## Code Example

```cuda
// Scenario: Reduction (sum)
// Original: sequential accumulation (serial chain) -- per-thread accumulation
float sum_sequential(float* data, int N) {
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
        sum += data[i];   // every step depends on the previous one
    }
    return sum;
}

// Optimized: tree reassociation (tree reduction) -- multiple accumulators
float sum_tree(float* data, int N) {
    // 8 independent accumulators (8-way parallel accumulation)
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f,
                    0.0f, 0.0f, 0.0f, 0.0f};

    int i = 0;
    #pragma unroll 8
    for (; i + 7 < N; i += 8) {
        acc[0] += data[i + 0];
        acc[1] += data[i + 1];
        acc[2] += data[i + 2];
        acc[3] += data[i + 3];
        acc[4] += data[i + 4];
        acc[5] += data[i + 5];
        acc[6] += data[i + 6];
        acc[7] += data[i + 7];
    }

    // handle the tail
    for (; i < N; i++) acc[0] += data[i];

    // Tree merge: 8 -> 4 -> 2 -> 1
    // Critical path: log2(8) = 3 steps (instead of a serial chain plus the merge)
    // Note: the loop body has 8 independent additions, issuable in parallel
    // Merge phase:
    acc[0] += acc[4]; acc[1] += acc[5];
    acc[2] += acc[6]; acc[3] += acc[7];
    // 4 -> 2
    acc[0] += acc[2]; acc[1] += acc[3];
    // 2 -> 1
    acc[0] += acc[1];

    return acc[0];
}

// Scenario: polynomial evaluation
// Original: Horner's rule (serial) -- p(x) = a0 + x*(a1 + x*(a2 + x*a3))
float poly_horner(float x, float* coeff, int degree) {
    float result = coeff[degree];
    for (int i = degree - 1; i >= 0; i--) {
        result = result * x + coeff[i];   // every step depends on the previous FMA
    }
    return result;
}

// Optimized: Estrin's scheme (tree-parallel evaluation, suited to large degrees)
// Core idea: split the polynomial into left and right halves, evaluate in
// parallel, then combine. E.g., degree=7: p(x) = L(x) + x^4 * R(x)
float poly_estrin(float x, float* coeff, int degree) {
    // (simplified) compute x^2, x^4, x^8... as tree nodes
    float x2 = x * x;
    float x4 = x2 * x2;
    // ...
    // merge level by level
    // (a real implementation is more involved and pays off for large degrees)
    return 0.0f;   // illustration only
}

// Scenario: block-level tree reduction (reduce to a single value)
__shared__ float s_sum[512];

__device__ float block_reduce_tree(float val) {
    int tid = threadIdx.x;
    s_sum[tid] = val;
    __syncthreads();

    // Tree reduction: halve each round
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];   // s/2 independent additions per round
        }
        __syncthreads();
    }

    // Critical path: log2(512) = 9 steps x (FMA latency + __syncthreads),
    // instead of 512 sequential steps
    return s_sum[0];
}
```

## Caveats

- Floating-point reassociation changes rounding; a numerically correct kernel can still fail the harness tolerance.
- Multiple accumulators consume registers; on a register-limited kernel the extra pressure can spill and lose more than the latency win.
- Tree reductions need a complete set of operands; remainders need a separate path.
- Warp-shuffle reduction requires every lane in the mask to participate; divergence makes the result undefined.
- The compiler may already reassociate under `--use_fast_math`; verify the generated SASS/PTX before duplicating work.
- Non-associative operations (subtraction, division, min/max with NaN) cannot be reordered without changing semantics.

## Runtime Pitfalls

- **Unrolled tail reads past the array** — the vectorized body consumes `i + 3` before checking `i + 3 < n`, producing `cudaErrorIllegalAddress (700)`. Keep a scalar remainder loop and test with `n` not divisible by the unroll factor.
- **Incomplete shuffle mask** — `__shfl_down_sync(mask, ...)` with a mask that excludes active lanes returns undefined values or hangs the warp; the tested result is wrong or the kernel times out with `cudaErrorLaunchTimeout (702)`. Use `0xffffffff` only when the full warp is active, otherwise build the mask from `__activemask()` and keep all lanes in the reduction.
- **Reassociated sum fails tolerance** — the kernel runs without a CUDA error but the output differs from the reference. Compare against the reference at the harness tolerance and keep the original order when the margin is thin.
- **Extra temporaries spill to local memory** — more live accumulators push `ptxas` over the register budget; the kernel still runs but gains vanish or regress. Check `ptxas -v` for `lmem` and consider `__launch_bounds__`.
- **Compiler folds the reassociation back** — strict FP flags or a dependency the source did not expose leave the critical path unchanged. Inspect PTX/SASS for the expected independent FMA chains before concluding the technique was applied.

## References

- CUDA C++ Programming Guide §5.4.1 "Arithmetic Instructions" and §5.4.4 "Mathematical Functions"
- CUDA C++ Best Practices Guide: instruction-level parallelism and loop unrolling
- CUTLASS `include/cutlass/array.h` (fixed-size arrays and unrolled operations), `include/cutlass/gemm/warp/mma_tensor_op.h` (multiple accumulator fragments)
- PTX ISA: `fma.rn`, `shfl.sync`, and instruction scheduling constraints
