# mathematical_transformation

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: all
- Bottleneck type: compute throughput / instruction count

## Principle

Mathematical transformation rewrites expensive mathematical expressions into cheaper equivalent forms using algebraic identities, factorization, constant precomputation, etc., reducing the instruction count or using faster instruction types.

CUDA C++ Best Practices Guide §12.1 discusses the performance characteristics of arithmetic instructions. On top of that, common mathematical transformations include:

- **Factorization**: extract common factors to reduce the number of multiplications, e.g., `a*x + b*x + c*x` → `(a+b+c)*x`, from 3 multiplies + 2 adds to 1 multiply + 1 add.
- **Precomputation of constants**: compute constant expressions that recur in the kernel once, either on the host or at the kernel entry, instead of recomputing them per thread per loop iteration, e.g., `1.0f / sqrtf(N)`, `2.0f * M_PI / W`.
- **Algebraic identities**: rewrite expressions with mathematical identities, e.g., `x*x - y*y` → `(x-y)*(x+y)` (one fewer multiply); `exp(a+b)` → `exp(a)*exp(b)` (sometimes allows moving one factor out of the loop).
- **Strength reduction**: replace expensive operations with cheaper ones, e.g., multiply instead of divide (`x / 2.0f` → `x * 0.5f`), shift instead of multiply/divide by powers of two (`n * 8` → `n << 3`).
- **Avoiding the slow path**: `sinf(x)` / `cosf(x)` take the slow path when |x| is large, which is an order of magnitude slower than the fast path. Avoid the slow path via argument reduction (e.g., `fmod(x, 2*PI)` or limiting the range at data generation time).

These transformations usually work together with compiler optimizations, but they must be done manually in cases the compiler cannot recognize (across function boundaries, involving memory operations, or with floating-point precision considerations).

## Applicable Scenarios

- Compute-bound kernels with a high share of arithmetic instructions
- Repeated constant computation (expressions inside a loop that are independent of the loop variable)
- Heavy use of expensive operations such as division and transcendental functions
- Trigonometric function arguments spanning a very large range (may hit the slow path)
- Polynomial evaluation (e.g., Horner's rule)

## Implementation Notes

1. **Identify expensive expressions**:
   - Look for division (`/`), square root (`sqrt`), transcendental functions (`sin`, `cos`, `exp`, `log`, `pow`)
   - Look for constant computations that are loop-invariant
   - Look for common factors that can be factored out

2. **Factorization**:

   ```cuda
   // Before: 3 multiplies + 2 adds
   float y = a * x + b * x + c * x;
   // After: 1 multiply + 2 adds
   float y = (a + b + c) * x;
   ```

3. **Precompute constants**: move all expressions that depend only on parameters and constants out of the kernel (pass them in as arguments) or out of the loop (compute once).

   ```cuda
   // Before: recomputed every iteration inside the loop
   for (int i = 0; i < N; i++) {
       out[i] = in[i] * 2.0f * M_PI / W;
   }
   // After: precomputed
   const float scale = 2.0f * (float)M_PI / W;
   for (int i = 0; i < N; i++) {
       out[i] = in[i] * scale;
   }
   ```

4. **Division by a constant → multiply by its reciprocal**: dividing by a constant can be replaced by multiplying by the reciprocal (the compiler usually does this automatically, but not when the divisor is not constant).

5. **Trigonometric argument reduction**: if x spans a large range but only a periodic result is needed, reduce the argument manually so that |x| < 105615.0f (the single-precision fast-path threshold).

6. **Horner's form for polynomials**: `a*x^3 + b*x^2 + c*x + d` → `((a*x + b)*x + c)*x + d`, reducing the number of multiplications.

7. **Verify numerical correctness**: mathematical transformations can change floating-point rounding order, producing small result differences. Confirm with error analysis or comparison tests.

## Code Example

```cuda
// Example: Horner's rule for polynomial evaluation
__device__ float poly_eval(float x, float a, float b, float c, float d) {
    // Before: a*x*x*x + b*x*x + c*x + d (6 multiplies + 3 adds)
    // return a*x*x*x + b*x*x + c*x + d;

    // After: Horner's form (3 multiplies + 3 adds)
    return ((a * x + b) * x + c) * x + d;
}

// Example: division → multiplication + constant precomputation
__global__ void normalize_transform(float* out, const float* in,
                                     float mean, float var, float eps, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Precompute: inv_std = 1 / sqrt(var + eps), computed once per thread
    const float inv_std = rsqrtf(var + eps);

    if (i < N) {
        // Before: one subtraction + one division per iteration (slow)
        // out[i] = (in[i] - mean) / sqrtf(var + eps);

        // After: subtraction + multiplication (fast); rsqrt moved out of the loop
        out[i] = (in[i] - mean) * inv_std;
    }
}

// Example: avoiding the trigonometric slow path
__global__ void fast_sin_kernel(float* out, const float* x, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float xi = x[i];

        // Before: xi may be large, taking the slow path with an order of magnitude
        // lower throughput
        // out[i] = sinf(xi);

        // After: reduce manually to [0, 2π) to stay on the fast path
        const float two_pi = 2.0f * 3.141592653589793f;
        xi = fmodf(xi, two_pi);
        if (xi < 0.0f) xi += two_pi;
        out[i] = sinf(xi);  // |xi| < 2π << 105615, stays on the fast path
    }
}

// Example: algebraic identity - difference of squares
__device__ float diff_of_squares(float x, float y) {
    // Before: 2 multiplies + 1 subtraction
    // return x*x - y*y;

    // After: 1 multiply + 1 addition + 1 subtraction
    // Note: floating-point results may differ slightly
    return (x - y) * (x + y);
}
```

## Caveats

- Floating-point arithmetic does not obey the strict associative and distributive laws (`(a+b)+c ≠ a+(b+c)`); transformed results may differ slightly
- Horner's form has fewer multiplies but a stronger dependency chain, which can reduce ILP (instruction-level parallelism); weigh the tradeoff
- Precomputing constants adds argument-passing overhead; negligible for 1-2 constants, but many constants mean parameter memory accesses to consider
- Manually reduced trigonometric arguments may not have the same precision as the built-in reduction; evaluate the error
- At -O2/-O3 the compiler already performs many math transformations; check SASS or use `-Xptxas=-v` to confirm what the compiler did before optimizing manually
- Some transformations (e.g., division → multiplication) are done automatically by the compiler under `--use_fast_math`
- `powf(x, n)` with a small integer n expands to multiplications and is much faster than the generic `powf`, though precision may differ slightly

## Runtime Pitfalls

- **Negative-integer shift strength reduction** — Rewriting `n / 8` as `n >> 3` rounds toward negative infinity instead of zero, so signed indices or sums differ for negative inputs with no error. Fix/check: apply shifts only to operands known non-negative (unsigned types), otherwise keep division.
- **Floating-point reassociation mismatch** — Forms such as `(a+b+c)*x` or `(x-y)*(x+y)` round differently from the original, so outputs drift from the reference and fail exact comparison. Fix/check: validate against a tolerance and document the acceptable error, or keep the original form where bitwise equality is required.
- **Precision loss from manual trigonometric reduction** — `fmodf(x, 2*PI)` before `sinf` loses accuracy for large arguments and can differ from the library's own reduction by many ulps, while `fmodf` cost may exceed the slow path it was meant to avoid. Fix/check: use `sinpif` or double-precision reduction for wide ranges and validate over the full input range.
- **Hoisting a non-invariant expression** — Moving `1/sqrt(var+eps)` or a similar expression out of the loop is wrong when an operand changes per iteration, so every iteration after the first uses a stale constant. Fix/check: confirm the hoisted operands are loop-invariant and test with inputs that vary each iteration.
- **NaN/Inf from reciprocal or rsqrt of zero** — Replacing division with `rsqrtf(var + eps)` or multiplication by a reciprocal yields Inf/NaN when the denominator is zero or negative, and the NaN propagates to the entire output tensor. Fix/check: clamp the denominator with an epsilon floor and scan outputs for NaN during validation.

## References

- CUDA C++ Best Practices Guide §12.1 "Arithmetic Instructions" (arithmetic instruction performance and optimization advice)
- CUDA C++ Best Practices Guide §12.1 "Arithmetic Instructions" (the "Sine and Cosine" discussion: fast/slow path of trigonometric functions)
- CUDA C++ Best Practices Guide §12.1.4 "Division Modulo Operations" (division and modulo optimization)
- CUDA C++ Programming Guide Appendix 17 "Mathematical Functions" (mathematical function precision and performance)
