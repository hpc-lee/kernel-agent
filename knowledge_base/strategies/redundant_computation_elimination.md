# redundant_computation_elimination

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: compute throughput / instruction count

## Principle

Redundant computation elimination reduces the total instruction count by avoiding repeated
execution of identical or equivalent operations. The CUDA Best Practices Guide points out that
dead code, duplicated common subexpressions, and loop invariants waste instruction slots and
registers and lower effective throughput. Three main techniques:

- **Memoization**: cache computed results in registers, shared memory, or L1/local memory and
  reuse them later. Typical cases: function return values called multiple times within a
  kernel, intermediate results reused repeatedly.
- **Common Subexpression Elimination (CSE)**: identify repeated expressions, compute them
  once, store in a temporary variable, and reuse. The compiler (nvcc) usually performs partial
  CSE, but complex cases (across functions, with side effects, or involving memory accesses)
  may not be handled automatically and need manual work.
- **Loop Invariant Code Motion (LICM)**: move computations whose values do not change from
  inside a loop to outside it, avoiding recomputation every iteration. For example,
  `blockDim.x * gridDim.x`, `1.0f / sqrt(N)` and other expressions that are constant across
  the kernel or thread.

These optimizations reduce instruction count and often also reduce register pressure (because
repeated computations need extra temporary registers), which can indirectly improve occupancy.

## Applicable Scenarios

- Kernel IPC (instructions per cycle) is high but compute efficiency is low; NCU shows many
  arithmetic instructions but few effective results
- Loop bodies contain computations unrelated to the loop variable (e.g., `2 * M_PI * factor`
  recomputed inside a loop)
- The same expression appears repeatedly in multiple code locations (especially address
  computation and index transforms)
- Expensive functions called multiple times with the same arguments (e.g., `expf`, `logf`,
  `rsqrtf`)
- Address computations contain repeated multiplications and offsets (especially common in
  multi-dimensional array indexing)

## Implementation Notes

1. **Identify redundant computations**: analyze the instruction composition with NCU's
   Instruction Count metrics, or read the source for repeated expressions. Focus on:
   - Expressions invariant inside loops
   - Identical subexpressions appearing multiple times
   - Expensive function calls computed repeatedly
2. **Manual CSE**: extract repeated expressions into `const` local variables so the compiler
   can recognize their invariance.

   ```cuda
   // Before: x * scale is computed twice
   float t1 = x * scale;
   float val1 = t1 + bias;
   float val2 = (x * scale) * (x * scale);
   // After: the product is computed once
   const float t = x * scale;
   float val1 = t + bias;
   float val2 = t * t;
   ```

3. **Loop-invariant code motion**: move invariant computations out of the loop. For GPU
   kernels, `blockDim.x`, `gridDim.x`, compile-time constants, and kernel parameter
   combinations are common invariants.

   ```cuda
   // Before
   for (int i = 0; i < N; i++) {
       float inv_sqrt_n = rsqrtf((float)N);  // recomputed every iteration
       out[i] = in[i] * inv_sqrt_n;
   }
   // After
   const float inv_sqrt_n = rsqrtf((float)N);
   for (int i = 0; i < N; i++) {
       out[i] = in[i] * inv_sqrt_n;
   }
   ```

4. **Memoization**: for results of compute-heavy functions called repeatedly, cache them in
   `__shared__` memory or registers. Common for lookup tables, normalization factors, and
   precomputed constants.

5. **Verify what the compiler already did**: use `nvcc -Xptxas -v` to check register and
   instruction count changes, or `cuobjdump --dump-sass` to inspect the generated SASS.

## Code Example

```cuda
// Example: loop-invariant hoisting + common subexpression elimination
__global__ void normalize_kernel(float* out, const float* in,
                                  int N, float mean, float std) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Loop invariants: hoisted out of the loop to avoid recomputation
    const float inv_std = 1.0f / std;
    const float neg_mean_over_std = -mean * inv_std;
    const int total_threads = gridDim.x * blockDim.x;

    for (int i = idx; i < N; i += total_threads) {
        // Original code: computed inv_std and inv_std*mean every iteration
        // (the compiler may hoist them, but not always for complex cases)
        // float val = (in[i] - mean) / std;
        // After: use precomputed quantities directly
        float val = in[i] * inv_std + neg_mean_over_std;
        out[i] = val;
    }
}

// Example: CSE in address computation (multi-dimensional array indexing)
__global__ void conv_index_kernel(float* out, const float* in,
                                   int H, int W, int C) {
    int h = blockIdx.y;
    int w = blockIdx.x;
    int c = threadIdx.x;

    // Common subexpression: the HW plane base address is invariant across the c loop
    const int plane_base = h * W + w;

    for (int ci = 0; ci < C; ci += blockDim.x) {
        // No need to recompute h*W + w every time
        int idx = plane_base + (ci + c) * H * W;
        out[idx] = in[idx] * 2.0f;
    }
}
```

## Caveats

- Modern compilers (nvcc with -O2/-O3) already do a fair amount of CSE and LICM; check SASS
  first to confirm the compiler has not already done it before optimizing manually
- Extracting too many temporary variables can increase register pressure and lower occupancy;
  trade off instruction count against register usage
- In floating-point arithmetic, extracting common subexpressions can slightly change numeric
  results (e.g., `a*c + b*c` vs. `(a+b)*c` round differently); usually negligible but worth noting
- Memoization needs extra storage (registers/shared memory); if the reuse count is low, it may
  not pay off
- Qualifiers such as `volatile`, `__restrict__`, and `const` help the compiler perform better
  CSE; using them appropriately reduces the need for manual optimization

## Runtime Pitfalls

- **Incorrect factoring of an affine expression** — Treating `a[i]*scale + bias` as `a[i]*(scale+bias)` is not an algebraic identity and silently changes every output element. Fix/check: factor only when the algebra is exact, and compare against the unfactored expression on random inputs.
- **Hoisting a value that changes or is written concurrently** — Moving a load-dependent expression out of the loop is wrong when the underlying memory can be modified by another warp or block, so the hoisted value is stale for later iterations. Fix/check: hoist only loop-invariant, non-aliased quantities and use `const __restrict__` to prove it.
- **Floating-point CSE changing rounding** — Replacing `a*c + b*c` with `(a+b)*c` changes the rounding and fails exact comparison against the reference. Fix/check: validate with a tolerance and document the allowed error when the transformed form is used.
- **Memo table read without synchronization** — Caching a computed result in shared memory and reading it from other warps before a `__syncthreads()` returns uninitialized data and corrupts the output. Fix/check: publish the memoized value behind a barrier and confirm the reuse count justifies the smem cost.
- **Division by zero from hoisted normalization** — `1.0f / std` hoisted out of the loop still yields Inf when `std` is zero (and `rsqrtf` of a negative yields NaN), and the NaN propagates through every output element. Fix/check: guard the denominator with epsilon and scan outputs for NaN in validation.
- **Extra temporaries spilling** — Extracting common subexpressions lengthens live ranges and can push the compiler to spill, so the reduced instruction count is offset by added LDL/STL traffic. Fix/check: compare register counts and spill bytes in `-Xptxas=-v` before and after the rewrite.

## References

- CUDA C++ Best Practices Guide §12 "Instruction Optimization" (instruction-level optimization overview)
- CUDA C++ Programming Guide §8 "Performance Guidelines" (performance optimization guidelines)
- CUDA C++ Best Practices Guide §10.2.7.1 "Register Pressure" (register pressure and optimization trade-offs)
- nvcc User Manual: `-Xptxas=-v` option (per-kernel resource usage)
- Source anchor: CUDA C++ Best Practices Guide §12 "Instruction Optimization".
