# integer_arithmetic_optimization

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: compute throughput / integer instruction efficiency

## Principle

CUDA Best Practices Guide §12.1.1 states it explicitly: **"Integer division and modulo operation are costly as they compile to up to 20 instructions."**

The core idea of integer arithmetic optimization is to replace expensive division and modulo with cheaper operations (shifts, bitwise AND, multiplication), and to reduce unnecessary 64-bit operations. The main techniques:

- **Division/modulo to shift/bitwise-AND**: when the divisor is a power of two, `i / n` is equivalent to `i >> log2(n)` and `i % n` is equivalent to `i & (n-1)`. The compiler performs this conversion automatically when n is a literal, but not when n is a variable.
- **Magic-number division**: for non-constant divisors, the "magic number" technique converts division into multiply + shift: `a / b ~= a * m >> s`, where m and s are constants precomputed from b. The compiler uses this automatically for literal divisors.
- **64-bit address folding**: global memory addresses are 64-bit, but in many index computations the `offset` in `base + offset` actually fits in 32 bits. Splitting the 64-bit address computation into 32-bit offset arithmetic plus a single 64-bit add reduces the number of 64-bit operations.
- **Strength reduction**: for array index computations such as `base + i * stride` in loops, the compiler can replace the multiply with adds (incrementing by stride each iteration instead of multiplying by i). This requires the loop variable to be a signed integer; with unsigned integers, the different overflow semantics can prevent the compiler from applying the optimization.
- **Use low-cost built-in functions**: built-ins such as `__brev` (bit reverse) and `__popc` (population count) map to a single instruction, much faster than handwritten implementations.
- **Avoid unnecessary type conversions**: `char` and `short` operands usually need to be converted to `int` first, adding extra instructions.

## Applicable Scenarios

- Kernels with many integer divisions and modulo operations (e.g. multi-dimensional array indexing, coordinate computation)
- Frequent 64-bit integer arithmetic in address computations
- NCU shows a high share of integer arithmetic instructions
- Loop bodies contain `i * stride` index computations (strength reduction candidates)
- Divisors/moduli are powers of two or compile-time constants

## Implementation Notes

1. **Power-of-two division/modulo optimization**:

   ```cuda
   // When n is a power of two (the compiler optimizes literal n automatically)
   int div = i / 32;   // compiled to i >> 5
   int mod = i % 32;   // compiled to i & 31

   // But when n is a variable the compiler will not do it; do it manually
   // Make sure n is a power of two, then replace:
   int log_n = 5;  // log2(n), precomputed
   int div = i >> log_n;
   int mod = i & ((1 << log_n) - 1);
   ```

2. **Magic-number division**: for scenarios with a variable divisor, precompute the magic number and shift amount on the host and pass them into the kernel. See Henry Warren's "Hacker's Delight" or the libdivide library for the algorithms.

3. **Address computation optimization**:
   - Split the 64-bit `base + i * stride` into: 32-bit `i * stride` computation (assuming it fits within 4 GB), followed by a single 64-bit pointer addition
   - Mark pointers `const __restrict__` to help the compiler
   - Prefer pointer increments over index arithmetic in loops

4. **Strength reduction**: make sure loop counters are `signed int` rather than `unsigned int` so the compiler can apply more strength reduction (explicitly mentioned in the Best Practices Guide §12.1.5 "Loop Counters Signed vs. Unsigned").

5. **Use built-in functions**: use `__popc`, `__brev`, etc. for popcount and bit-reverse operations.

6. **Reduce int/float conversions**: avoid frequent conversions between integer indices and floating-point computations.

## Code Example

```cuda
// Example: division/modulo to bit operations (when the divisor is a power of two)
__global__ void index_calc_kernel(float* out, const float* in,
                                   int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;

    // This example assumes cols == 128. In production derive col_bits from
    // cols (e.g. __ffs(cols) - 1) or keep cols a compile-time constant.
    const int col_bits = 7;  // log2(128) = 7
    const int col_mask = (1 << col_bits) - 1;

    if (idx < total) {
        // Before: division + modulo (~20 instructions each)
        // int row = idx / cols;
        // int col = idx % cols;

        // After: shift + bitwise AND (1 instruction each)
        int row = idx >> col_bits;
        int col = idx & col_mask;

        out[row * cols + col] = in[idx] * 2.0f;
    }
}

// Example: pointer increment instead of index arithmetic (manual strength reduction)
__global__ void pointer_inc_kernel(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    // Before: indexing with i each time needs i * sizeof(float)
    // for (; i < N; i += stride) {
    //     out[i] = in[i] * 2.0f;
    // }

    // After: pointer increment, adding stride * sizeof(float) per iteration (one add)
    const float* pi = in + i;
    float* po = out + i;
    for (int j = i; j < N; j += stride) {
        *po = *pi * 2.0f;
        pi += stride;
        po += stride;
    }
}

// Example: popcount built-in
__device__ int count_bits(unsigned int x) {
    // Before: handwritten popcount (multiple instructions)
    // int count = 0;
    // while (x) { count += x & 1; x >>= 1; }
    // return count;

    // After: single-instruction popcount
    return __popc(x);
}

// Example: fewer 64-bit operations in 64-bit address computation
__global__ void addr_fold_kernel(float* base, int64_t big_offset, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Optimization: compute the local offset in 32 bits first, then one 64-bit add
    // (only valid when local_offset fits in 32 bits)
    int local_offset = i * 4;  // 32-bit multiply
    float* ptr = base + big_offset + local_offset;

    if (i < N) {
        *ptr = 1.0f;
    }
}
```

## Caveats

- Power-of-two div/mod optimization requires the divisor to actually be a power of two, otherwise results are wrong; add an assertion or document the requirement
- Magic-number division needs different m and s for different divisors; it suits scenarios where the divisor changes rarely
- Unsigned integer overflow semantics are well defined (modulo 2^n), while signed integer overflow is UB (undefined behavior); the compiler exploits this UB for more optimizations. If the code relies on unsigned wraparound, do not switch to signed
- `__popc`, `__brev`, etc. are device built-ins and can only be used in `__device__` code
- Pointer-increment gains vary by compiler; nvcc usually does well on its own, so prefer readability when the manual optimization buys little
- 64-bit integer operations are slower than 32-bit on GPUs (roughly 1/4 to 1/2 the throughput), but address computation is unavoidable; the key is to reduce repeated 64-bit operations
- `int64_t` division is especially expensive (hundreds of cycles) and should be avoided

## Runtime Pitfalls

- **Shift or mask applied to a divisor assumed to be a power of two** — when the runtime divisor is not a power of two the row and column split is wrong, and the wrong index can address outside the buffer with `cudaErrorIllegalAddress` (700). Fix/check: assert the divisor is a power of two at launch, or derive the shift and mask from the actual value.
- **Mask built with a signed shift** — `(1 << bits) - 1` overflows the sign bit at large bit counts, producing a negative mask and out-of-range indices. Fix/check: build the mask in unsigned arithmetic and bound `bits` by the element width.
- **32-bit folding of an offset that does not fit** — truncating a 64-bit element offset into `int` wraps for large arrays, so the pointer lands at the wrong address and the kernel either corrupts data or faults with `cudaErrorIllegalAddress` (700). Fix/check: verify the element count fits in 32 bits before folding, and keep `size_t` arithmetic otherwise.
- **Signed loop counter introduced where wraparound was relied on** — switching an unsigned counter to signed enables strength reduction but makes overflow undefined, so a loop that depended on wrapping now skips iterations or never terminates. Fix/check: keep signed counters only when the trip count is provably below the integer limit, and never rely on wrap semantics.
- **`__popc` or `__brev` called on a 64-bit operand** — the intrinsics take a 32-bit argument, so the upper half of a 64-bit value is dropped and the count or reversal is silently wrong. Fix/check: use the 64-bit variants or split the word explicitly.
- **Magic-number constants reused after the divisor changes** — the precomputed multiplier and shift are valid only for the divisor they were derived from, and applying them to a new runtime divisor returns wrong quotients with no error. Fix/check: recompute the constants when the divisor changes, or restrict the path to a verified constant.

## References

- CUDA C++ Best Practices Guide §12.1.1 "Throughput of Native Arithmetic Instructions" (integer division/modulo cost, strength reduction; see also §12.1.5 "Loop Counters Signed vs. Unsigned")
- CUDA C++ Best Practices Guide §12.1.1 "Type Conversion" (conversion overhead)
- CUDA C++ Programming Guide §10 "C++ Language Extensions"; CUDA Math API "Integer Intrinsics" for `__popc`/`__brev`
- CUDA C++ Best Practices Guide §12.1 "Arithmetic Instructions" (overall arithmetic instruction performance)
