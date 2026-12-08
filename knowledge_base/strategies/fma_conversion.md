# fma_conversion

## Overview
- Target architecture: all (FMA instructions supported since Fermi, sm_20)
- Applicable SM: all
- Bottleneck type: compute throughput / instruction count (separate mul + add instructions)

## Principle

Fused Multiply-Add (FMA) is a compound operation that computes `a * b + c` (multiply plus add) in a single instruction, without rounding the intermediate product `a * b` (only one rounding error). Compared with separate multiply and add instructions, FMA has three advantages:

1. **Half the instructions**: one instruction does the multiply and the add, reducing issue and scheduling overhead
2. **Double the throughput per instruction**: an FMA unit performs one "multiply + add" per cycle, i.e., 2 FP operations per cycle (counted as 2 FLOPs)
3. **Better accuracy**: the intermediate result is rounded only once instead of twice (multiply then add)

The CUDA compiler automatically merges `a * b + c` code into FMA instructions (FFMA in SASS). Certain coding styles block the merge:
- Using `__fmul()` / `__fadd()` intrinsics, which are never merged (per Programming Guide Chapter 17)
- Explicitly computing and storing intermediate results in steps (may be optimized away, but not guaranteed)
- Compiling with strict-precision mode (`--fmad=false`)

To actively guide the compiler toward FMA: use the natural `a * b + c` form, use the standard `fma()`/`fmaf()` functions, or emit the FMA instruction via inline PTX.

## Applicable Scenarios

- Compute-intensive kernels with many `a*b+c` multiply-add operations
- FMA is currently underused (NCU shows a low share of FMA instructions and many separate FP MUL/ADD instructions)
- Multiply-accumulate-heavy algorithms: GEMM, convolution, dot products, polynomial evaluation
- Hand-written inner loops where automatic compiler fusion may be insufficient

## Implementation Notes

1. Keep the default compiler setting `--fmad=true` (FMA fusion enabled); do not disable it manually
2. Write natural `a * b + c` expressions and let the compiler fuse them
3. Refactor stepwise computations that could be fused into a single multiply-add:
   - `tmp = a * b; result = tmp + c;` -> `result = a * b + c;`
4. Use the standard `fma()` / `fmaf()` functions (from `<cmath>` / the CUDA Math API) to request FMA explicitly:
   - `float fmaf(float x, float y, float z);` (IEEE-compatible, full precision)
5. Inline PTX when full control is needed:
   - `asm volatile("fma.rn.f32 %0, %1, %2, %3;" : "=f"(out) : "f"(a), "f"(b), "f"(c));`
6. Inspect the PTX output (`nvcc --ptx`) to confirm FMA instructions (`fma.rn.f32`, etc.) are generated
7. If two roundings are genuinely required (precision reasons), use `__fmul` + `__fadd` to block fusion

## Code Example

```cuda
// Scenario: multiply-add in a dot-product loop
// Original: separate multiply and add (the compiler may fuse these, but the
//           unnatural form does not guarantee it)
float dot_naive(const float* a, const float* b, int N) {
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
        float prod = a[i] * b[i];  // separate multiply
        sum = sum + prod;          // separate add
    }
    return sum;
}

// Optimized: natural form, the compiler fuses into FMA automatically
float dot_fma(const float* a, const float* b, int N) {
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
        sum = sum + a[i] * b[i];  // a*b+sum -> FFMA
        // or equivalently:
        // sum += a[i] * b[i];    // fused into FMA as well
    }
    return sum;
}

// Explicit fmaf() call (guaranteed FMA even in strict IEEE mode)
#include <cmath>
float dot_explicit_fma(const float* a, const float* b, int N) {
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
        sum = fmaf(a[i], b[i], sum);  // explicit FMA, IEEE-compatible, one rounding
    }
    return sum;
}

// Scenario: GEMM inner loop
// Core: acc[i][j] += A[i][k] * B[k][j]  -- naturally an FMA
// The compiler emits FFMA for this automatically
__device__ void gemm_inner(float acc[8][8],
                           const float A_tile[8][4],
                           const float B_tile[4][8],
                           int k_start, int k_end) {
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                acc[i][j] += A_tile[i][k] * B_tile[k][j];
                // compiler generates FMA: fma.rn.f32 acc[i][j], A[i][k], B[k][j], acc[i][j]
            }
        }
    }
}

// Inline PTX for full control (advanced)
__device__ __forceinline__ float fma_ptx(float a, float b, float c) {
    float result;
    asm volatile(
        "fma.rn.f32 %0, %1, %2, %3;"
        : "=f"(result)
        : "f"(a), "f"(b), "f"(c)
    );
    return result;
}
```

## Caveats

- FMA precision differs slightly from "multiply then add" (the FMA intermediate result is not rounded); in most cases FMA is more accurate, but code that depends on a specific rounding behavior must be checked
- Compiling with `--fmad=false` disables FMA fusion; use it only when debugging precision issues
- `__fmul()` and `__fadd()` are the explicit separate-instruction versions that are never fused into FMA; use them only when rounding control is needed
- Integer arithmetic has an analogous fused multiply-add (IMAD), also applicable to `a * b + c`
- Tensor Core MMA/WMMA instructions are higher-dimensional fused matrix multiply-adds and are far more efficient than FMA (see tensor_core_utilization)
- Do not rewrite correct code just to force FMA: the compiler handles most cases automatically; optimize manually only after confirming FMA was not generated
- Inspect the actual SASS with `cuobjdump -sass` or NCU to confirm the FMA share

## Runtime Pitfalls

- **`__fmul`/`__fadd` used to control rounding** — the pair keeps two roundings, so results differ from the fused reference and the kernel loses the throughput benefit, with no error. Fix/check: use `fmaf` or `fma.rn` when a single rounding is wanted, and reserve the separate intrinsics for code that truly needs two roundings.
- **Strict-precision build flag left enabled** — compiling with `--fmad=false` suppresses FFMA generation, so the compute-bound kernel runs slower and results change when the flag is removed. Fix/check: verify FFMA presence in SASS with `cuobjdump -sass` and keep the flag out of release builds.
- **Fusion blocked by an intermediate store** — passing the product through a `volatile` variable, a function call, or a global write prevents fusion, leaving separate multiply and add instructions and lower throughput. Fix/check: inspect SASS for FFMA in the hot loop and rewrite the expression as a single `a * b + c`.
- **Bitwise golden values compared against an FMA build** — FMA rounds once instead of twice, so low bits differ from multiply-then-add and exact-equality tests fail even though both results are correct; ill-conditioned reductions can amplify the difference. Fix/check: compare with an absolute or relative tolerance and document the expected rounding.
- **Integer multiply-add rewritten through `fmaf`** — converting index arithmetic to float to force an FMA loses exactness beyond the float integer range, producing wrong addresses or skipped elements, possibly faulting with `cudaErrorIllegalAddress` (700). Fix/check: keep index math in integer types and apply `fmaf` only to floating-point data.

## References

- CUDA C++ Programming Guide Chapter 17 "Mathematical Functions" (fmaf(), and the __fmul_* / __fadd_* intrinsics that are never merged into FMADs)
- CUDA C++ Programming Guide §20.3 "Floating-Point Standard" (floating-point behavior per compute capability)
- CUDA C++ Best Practices Guide §7.3 "Numerical Accuracy and Precision" and §12.1.10 "Precision-related Compiler Flags"
- PTX ISA: `fma` / `fmul` / `fadd` instructions
- CUDA Math API: `fmaf()` / `fma()`
- Source anchor: CUDA C++ Programming Guide Chapter 17 "Mathematical Functions".
