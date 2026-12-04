# instruction_reordering

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: all
- Bottleneck type: dependency latency / critical path (compute and reduction kernels)

## Principle

A GPU executes instructions from many warps, but within one warp a chain of dependent arithmetic operations still takes one instruction latency per link. When the chain is long and the independent work available is small, execution units idle even though the instruction count is non-trivial: the kernel is latency-bound on the critical path, not throughput-bound.

Instruction reordering shortens the critical path by exposing independent operations:

- **Reassociation into trees**: `((((a+b)+c)+d)+...)` has depth N; pairwise `(a+b)+(c+d)+...` has depth log2(N). The number of adds is unchanged, but more of them can issue in parallel.
- **Multiple accumulators**: split one dependent accumulator into K independent accumulators, then combine them at the end; the critical path becomes `N/K + log2(K)`.
- **Estrin's scheme**: evaluate a polynomial as `(c0+c1x) + x^2(c2+c3x) + x^4(...)` instead of Horner's serial chain, trading temporaries for a shorter chain.
- **Instruction scheduling**: interleave independent loads, FMAs, and address arithmetic so the compiler and the hardware scheduler can fill stall slots.

The transformation is legal only when the operation is associative. Floating-point addition and multiplication are not associative, so reordering changes rounding; the result must still pass the harness tolerance. CUTLASS exposes multiple-accumulator fragments in its tensor-op warps (`include/cutlass/gemm/warp/mma_tensor_op.h`) and fixed-size array helpers in `include/cutlass/array.h`, which the compiler can unroll into independent chains.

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
// Estrin evaluation of p(x) = c0 + c1*x + ... + c7*x^7.
// Critical path: 3 dependent FMAs instead of 7 (Horner).
__device__ __forceinline__ float poly_estrin(const float c[8], float x) {
    float x2 = x * x;
    float x4 = x2 * x2;

    float p01 = fmaf(c[1], x, c[0]);
    float p23 = fmaf(c[3], x, c[2]);
    float p45 = fmaf(c[5], x, c[4]);
    float p67 = fmaf(c[7], x, c[6]);

    float p03 = fmaf(p23, x2, p01);
    float p47 = fmaf(p67, x2, p45);
    return fmaf(p47, x4, p03);
}

// Four independent accumulators shorten the dot-product chain.
__device__ __forceinline__ float dot4(const float* a, const float* b, int n) {
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 = fmaf(a[i + 0], b[i + 0], s0);
        s1 = fmaf(a[i + 1], b[i + 1], s1);
        s2 = fmaf(a[i + 2], b[i + 2], s2);
        s3 = fmaf(a[i + 3], b[i + 3], s3);
    }
    for (; i < n; ++i) s0 = fmaf(a[i], b[i], s0);
    return (s0 + s1) + (s2 + s3);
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
