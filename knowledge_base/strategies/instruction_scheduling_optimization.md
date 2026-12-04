# instruction_scheduling_optimization

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: all
- Bottleneck type: compute throughput / instruction mix (unbalanced ALU/SFU/FMA utilization)

## Principle

An SM contains several kinds of functional units: integer arithmetic units (ALU/INT), floating-point arithmetic units (FP32/FP64), special function units (SFU, handling transcendental functions such as sin/cos/exp/log), and multiply-add units (FMA/MMA). Different instructions execute on different pipelines; if the instruction mix is heavily biased toward one class, the other units sit idle and overall throughput stays below peak.

CUDA Best Practices Guide §12 discusses the performance characteristics of the various instruction classes. Key points:

- **Replacing transcendental functions**: full-precision functions such as `sinf(x)`, `cosf(x)`, `expf(x)`, and `powf(x,y)` are expensive, and for large arguments they take the slow path, which is an order of magnitude slower. They can be replaced with the fast intrinsics `__sinf`, `__cosf`, `__expf`, etc., which trade a little accuracy for much higher throughput. `powf(a, b)` can be rewritten as `exp2f(b * log2f(a))`, or expanded into multiplications when b is a small integer.
- **Reducing int/float conversions**: conversion instructions (e.g. `__int2float_rn`, `__float2int_rn`) take extra execution cycles. In code that mixes integer and floating-point work, conversions can be a significant share of the instruction count.
- **Balancing across functional units**: if the code is all FP32 FMA, the ALU and SFU sit idle; if it is all transcendental functions, the FMA units sit idle. Instruction reordering, loop unrolling, and higher ILP (instruction-level parallelism) let different pipelines execute more instructions in parallel.
- **Exploiting FMA**: the `a * b + c` pattern is fused by the compiler into an FMA (Fused Multiply-Add), completing multiply and add in a single instruction with twice the throughput of separate mul+add. Make sure common patterns in the code trigger FMA generation.

## Applicable Scenarios

- NCU shows very high SFU utilization but low FP32/INT utilization (transcendental-bound)
- Code uses many full-precision `sinf`, `cosf`, `expf`, `powf`, `logf`
- Many int/float conversions (e.g. array index arithmetic mixed with floating-point math)
- The instruction mix is heavily biased toward a single class; some functional units run below 30% utilization
- Compute-intensive kernels with IPC below expectations

## Implementation Notes

1. **Analyze the instruction mix**: use the Compute Workload Analysis section of Nsight Compute to see the share of each instruction class, or the `sm__inst_executed_pipe_*` / `smsp__inst_executed_pipe_*` metrics for per-pipeline utilization.
2. **Speed up transcendental functions**:

   ```cuda
   // Before (full precision, slow path)
   float y = sinf(x) + cosf(x) + expf(x);
   // After (fast intrinsics; e.g. __sinf has a maximum absolute error of 2^-21.41 in [-pi, pi])
   float y = __sinf(x) + __cosf(x) + __expf(x);
   ```

   Note the accuracy and domain restrictions of the fast functions; see the CUDA Math API documentation.

3. **powf optimization**:
   - `powf(x, 2)` -> `x * x`
   - `powf(x, 0.5f)` -> `sqrtf(x)` (or `rsqrtf(x)` when the reciprocal `1/sqrt(x)` is what is actually needed)
   - general `powf(a, b)` -> `exp2f(b * log2f(a))` (if a > 0)
   - integer exponents -> expand into multiplications or use exponentiation by squaring

4. **Reduce type conversions**:
   - Keep intermediate variables in a consistent precision; avoid converting repeatedly between int and float
   - Use `int` for loop counters and convert once instead of every iteration
   - Use float constants (with an `f` suffix) to avoid implicit double-precision conversions

5. **Promote FMA generation**:
   - Write `a * b + c` forms; the compiler usually fuses them into FMA
   - Avoid inserting extra operations between the multiply and the add (e.g. casts)
   - Use `fmaf(a, b, c)` to request FMA explicitly

6. **Instruction-level parallelism (ILP)**: unroll loops to increase the number of independent instructions, giving the scheduler more instructions to dispatch to different pipelines.

## Code Example

```cuda
// Example: fast transcendental replacement + powf rewriting
__global__ void fast_math_kernel(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float x = in[i];

        // Before: full-precision functions + powf
        // float s = sinf(x);
        // float e = expf(powf(x, 1.5f));

        // After: fast intrinsics + algebraic rewriting
        float s = __sinf(x);                          // fast sine
        float e = __expf(x * sqrtf(x));               // pow(x, 1.5) = x * sqrt(x)
        out[i] = s + e;
    }
}

// Example: promote FMA + reduce conversions
__global__ void fma_kernel(float* out, const float* a, const float* b,
                            float c, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Do the int->float conversion once, outside the loop (if needed)
    float fi = (float)i;

    if (i < N) {
        // The compiler fuses this into an FMA: out[i] = a[i] * b[i] + c
        out[i] = a[i] * b[i] + c;

        // Explicit FMA (equivalent to a[i]*b[i]+c, but guarantees one instruction)
        // out[i] = fmaf(a[i], b[i], c);
    }
}

// Example: ILP boost - several independent operations keep every pipeline busy
__global__ void ilp_kernel(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x * 4 + threadIdx.x;
    int stride = gridDim.x * blockDim.x * 4;

    for (; i < N; i += stride) {
        // 4 independent multiply-add-transcendental chains
        // let the scheduler interleave FP and SFU instructions
        float x0 = in[i] * 2.0f + 1.0f;
        float x1 = in[i + blockDim.x] * 2.0f + 1.0f;
        float x2 = in[i + 2 * blockDim.x] * 2.0f + 1.0f;
        float x3 = in[i + 3 * blockDim.x] * 2.0f + 1.0f;

        float y0 = __expf(x0);
        float y1 = __expf(x1);
        float y2 = __expf(x2);
        float y3 = __expf(x3);

        out[i] = y0;
        out[i + blockDim.x] = y1;
        out[i + 2 * blockDim.x] = y2;
        out[i + 3 * blockDim.x] = y3;
    }
}
```

## Caveats

- Fast math functions (`__sinf`, `__cosf`, etc.) are less accurate than the standard functions; make sure the error is within the application's tolerance
- When rewriting `powf` into `exp(log)` form, watch the domain for zero and negative arguments
- The global `-use_fast_math` flag replaces all standard math functions with their fast versions and can affect precision throughout the program; prefer function-level manual replacement
- FMA rounds differently than separate mul+add (FMA rounds only once), so numerical results may differ slightly
- More ILP means more registers (more independent variables live simultaneously), which can lower occupancy; weigh the trade-off
- The number and throughput of SFU/FMA units differ across architectures; confirm the target architecture's specifications before optimizing

## Runtime Pitfalls

- **`powf` rewritten as `exp2f(b * log2f(a))` for non-positive `a`** — `log2f` returns NaN for negative input and minus infinity at zero, so the result is silently NaN or zero where `powf` was defined, including negative bases with integer exponents. Fix/check: guard `a > 0` and route the remaining cases to `powf`.
- **Fast intrinsic used on unbounded arguments** — replacing `sinf`/`cosf` with `__sinf`/`__cosf` loses accuracy for large inputs because the fast argument reduction is only valid over a limited range, and the error is silent. Fix/check: range-reduce the input before the intrinsic or keep the full-precision function for unbounded data.
- **Integer indices kept in float** — computing addresses in `float` stops being exact beyond the float integer range, so the wrong element is read or written and the kernel can raise `cudaErrorIllegalAddress` (700). Fix/check: keep indices in `int` or `size_t` and convert only the data values.
- **Multi-way ILP body without per-lane bounds** — the loop condition checks only the base index while the body touches `i + 3 * blockDim`, so the final group runs past `N` and raises `cudaErrorIllegalAddress` (700). Fix/check: guard each lane or restructure the loop so the group base is fully in range.
- **FMA promotion changes the reference result** — replacing separate multiply and add with `fmaf` rounds once, so output bits differ from the previous version; exact-match tests fail and ill-conditioned sums can drift. Fix/check: compare against the old kernel with a tolerance and document the rounding change.
- **ILP unrolling raises register pressure** — holding several independent input and output values per iteration pushes registers into local memory, and the kernel slows down instead of speeding up. Fix/check: check `-Xptxas=-v` and NCU local-memory traffic, and reduce the interleaving until spilling disappears.

## References

- CUDA C++ Best Practices Guide §12 "Instruction Optimization" (performance of arithmetic, control-flow, and synchronization instructions)
- CUDA C++ Best Practices Guide §12.1.1 "Throughput of Native Arithmetic Instructions" (fast/slow paths of sin/cos, integer arithmetic, half precision)
- CUDA Math API documentation: Standard vs. Fast Math Functions
- CUDA C++ Programming Guide §17 "Mathematical Functions" (accuracy and performance comparison tables)
