# fast_math_optimization

## Overview
- Target architecture: all (all architectures provide fast math instructions, but the exact instruction set varies by architecture)
- Applicable SM: all
- Bottleneck type: compute throughput (dense use of slow instructions such as special functions, division, and square root)

## Principle

The CUDA math library provides two families of functions: full-precision versions (e.g. `sinf(x)`, `expf(x)`) and fast approximate versions (e.g. `__sinf(x)`, `__expf(x)`). The full-precision versions compile to function calls composed of many instructions and provide near-IEEE-754 accuracy; the fast versions map directly to fewer hardware instructions (sometimes a single one), with slightly lower accuracy but much higher throughput.

For example, on A100 (sm_80) the FP32 `__sinf`/`__cosf`/`__expf` intrinsics map to a single SFU (MUFU) instruction with a throughput of 16 per SM per cycle, whereas the full-precision `sinf`/`cosf`/`expf` have much lower throughput (for `sinf`/`cosf` the slow-path argument reduction for large arguments is roughly an order of magnitude slower than the fast path). Division and square root also have fast variants: `__fdividef(x,y)` is faster than `x/y`, and `rsqrtf(x)` is faster than `1.0f/sqrtf(x)`.

The compiler flag `-use_fast_math` forces every `functionName()` call to be replaced with its `__functionName()` equivalent, and also enables flush-to-zero (FTZ) plus approximate division and square root; it is an aggressive performance tool.

## Applicable Scenarios

- Kernels that make heavy use of transcendental functions (sin/cos/exp/log/pow/sqrt, etc.)
- Numerical accuracy requirements are relaxed (e.g. activation functions in machine learning, graphics, signal processing)
- NCU shows high special-function-unit utilization beyond the FMA pipe (e.g. `smsp__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active` / the `special_fu_utilization` metric), or a high share of special-function instructions
- Currently using full-precision functions while approximate accuracy is acceptable for the application
- Kernels with many division or square-root operations

## Implementation Notes

1. Evaluate accuracy requirements: confirm that the application can tolerate fast-math accuracy loss (typically 1-4 ulp; some extreme input values may be worse)
2. Choose the optimization granularity:
   - Global: compile with `-use_fast_math`, which applies to the whole translation unit
   - Local: manually replace hot functions with the `__`-prefixed versions (`__sinf`, `__expf`, `__fdividef`, etc.)
3. Common fast math function mappings:
   - `sinf(x)` → `__sinf(x)`
   - `cosf(x)` → `__cosf(x)`
   - `expf(x)` → `__expf(x)`
   - `logf(x)` → `__logf(x)`
   - `powf(x, y)` → `__powf(x, y)`
   - `x / y` (FP32) → `__fdividef(x, y)`
   - `1.0f / sqrtf(x)` → `rsqrtf(x)` (call it explicitly; the compiler converts `1.0f/sqrtf(x)` to `rsqrtf()` only when this does not violate IEEE-754 semantics)
4. Compiler flag equivalence (`-use_fast_math` is equivalent to enabling all of the following):
   - `-ftz=true` (flush to zero; denormalized numbers are flushed to 0)
   - `-prec-div=false` (approximate division)
   - `-prec-sqrt=false` (approximate square root)
   - `-fmad=true` (FMA fusion, enabled by default)
5. Validate step by step: first replace the 1-2 hottest functions, test accuracy and performance, then expand gradually

## Code Example

```cuda
// Approach 1: manually replace hot functions (recommended, keeps accuracy under control)
__device__ void softmax_fast(float* input, float* output, int n) {
    // Find max for numerical stability
    float max_val = input[0];
    for (int i = 1; i < n; i++) {
        max_val = fmaxf(max_val, input[i]);
    }

    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        // __expf maps to a single MUFU.EX2-based sequence (1-2 SASS instructions);
        // expf adds range-reduction + fixup (~6 extra FFMA). The "order of
        // magnitude" gap appears only when expf needs the slow-path argument
        // reduction (large |x|), which also touches local memory.
        float e = __expf(input[i] - max_val);
        output[i] = e;
        sum += e;
    }

    // __fdividef for fast division
    float inv_sum = __fdividef(1.0f, sum);
    for (int i = 0; i < n; i++) {
        output[i] *= inv_sum;
    }
}

// Approach 2: call rsqrtf explicitly (the compiler converts 1/sqrt(x) to rsqrtf only
// when IEEE-754 semantics are not violated, e.g. with -prec-sqrt=false)
__device__ float rsqrt_example(float x) {
    // Writing 1.0f / sqrtf(x) directly is not guaranteed to be optimized into rsqrtf()
    // An explicit rsqrtf() call is more reliable
    return rsqrtf(x);
}

// Approach 3: enable globally at compile time (on the nvcc command line)
//   nvcc -use_fast_math kernel.cu -o kernel
// is equivalent to:
//   nvcc -ftz=true -prec-div=false -prec-sqrt=false -fmad=true kernel.cu -o kernel
```

## Caveats

- **Accuracy loss**: fast math functions are less accurate than the standard functions; evaluate carefully in error-sensitive contexts (e.g. numerical solvers, high-precision simulation)
- `__fdividef(x, y)` differs from the `/` operator for |y| in (2^126, 2^128): it delivers 0 where `/` returns the correct result, and it returns NaN (a result of multiplying infinity by zero) instead of Inf when x is infinity; make sure the inputs avoid this range
- `-use_fast_math` is a global option affecting every function call in the translation unit, including third-party library code; precision-sensitive code should be placed in a separate translation unit
- In flush-to-zero (FTZ) mode, denormalized numbers are flushed to 0, so computations with very small magnitudes may underflow sooner, which can affect convergence in some iterative algorithms
- Double precision (FP64) has no `__`-prefixed fast functions, but the PTX instructions `rcp.approx.ftz.f64` and `rsqrt.approx.ftz.f64` are available
- Keep fast-math and full-precision code in separate translation units: `-use_fast_math` is applied per translation unit, so mixing both styles in the same unit makes the resulting precision inconsistent and hard to reason about

## Runtime Pitfalls

- **`-use_fast_math` applied to a whole translation unit** — precision-sensitive code compiled in the same unit silently picks up approximate division, square root, and flush-to-zero, so tolerance tests fail with no CUDA error. Fix/check: move fast-math kernels into their own translation unit and keep a reference build without the flag.
- **`__fdividef` at the edge of its exponent range** — for denominators near the overflow boundary the intrinsic returns zero where `/` returns a finite result, and infinity divided by infinity produces NaN; the error is silent. Fix/check: keep full-precision division on that path or clamp the denominator before the intrinsic.
- **Flush-to-zero underflow in an iterative solver** — very small residuals or gradients become zero, so the iteration stalls or converges to a different answer with no error. Fix/check: isolate the sensitive code in a unit compiled without `-use_fast_math` and compare convergence against the strict build.
- **Large arguments into `__sinf`/`__cosf`** — the approximate argument reduction loses validity outside its intended range, so outputs drift far from `sinf` for large inputs with no indication. Fix/check: range-reduce the argument first or keep the full-precision function for unbounded inputs.
- **Double-precision code switched to single-precision intrinsics** — there is no fast double variant, so a mechanical replacement computes in float and the result loses precision, with no error or warning. Fix/check: keep double paths on the full-precision functions and use the explicit PTX approximate instructions only where double accuracy is acceptable.
- **Fast-math flag inherited by third-party code** — library sources compiled in the same translation unit also become approximate, changing their results outside the tested kernel. Fix/check: compile third-party and precision-critical sources separately and link the resulting objects.

## References

- CUDA C++ Programming Guide §17.2 "Intrinsic Functions" (Tables 21 and 22 list the fast intrinsic functions such as `__sinf`, `__cosf`, `__expf`, `__fdividef`)
- CUDA C++ Programming Guide §17.2 (Table 20: Functions Affected by -use_fast_math)
- CUDA C++ Best Practices Guide §12.1 "Arithmetic Instructions" (instruction throughput optimization, including fast-math advice; see also §12.1.10 "Precision-related Compiler Flags")
- CUDA C++ Best Practices Guide §12.1.4 "Division Modulo Operations" (division optimization; `__fdividef` and reciprocal approximation are discussed in §12.1.1)
- CUDA C++ Best Practices Guide §12.1.6 "Reciprocal Square Root" (call `rsqrtf()` explicitly; the compiler converts `1.0f/sqrtf(x)` only when IEEE-754 semantics allow)
- Source anchor: CUDA C++ Programming Guide §17.2 "Intrinsic Functions".
