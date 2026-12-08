# specialized_instruction_usage

## Overview
- Target architecture: all (bit operations available on all architectures; some special instructions have a minimum architecture)
- Applicable SM: all
- Bottleneck type: compute throughput / branch overhead (replacing multi-instruction sequences or branches with single special instructions)

## Principle

The GPU instruction set includes many specialized instructions, each taking 1 clock cycle
(or very few), while a hand-written scalar implementation may need a dozen instructions or
even branches. Making good use of these instructions drastically reduces the dynamic
instruction count and also eliminates the possibility of warp divergence.

Common examples:
- **Bit operation instructions**: `__popc(x)` (population count), `__clz(x)` (count leading
  zeros), `__ffs(x)` (find first set bit), `__brev(x)` (bit reversal) — each maps to one or
  two hardware instructions
- **Approximate functions**: `__sinf`, `__expf` and other fast math functions
  (see fast_math_optimization)
- **Type conversions**: `__float_as_uint`, `__uint_as_float` and other bit-level type
  reinterpretations, zero cost
- **min/max/abs**: `fminf`, `fmaxf`, `fabsf` map directly to hardware instructions, faster
  than ternary expressions or branches
- **Select instructions**: use `__shfl_*` (warp shuffle) for intra-warp data exchange instead
  of shared memory round trips

Replacing branches with special instructions not only reduces instruction count but also
eliminates the possibility of intra-warp divergence — often the bigger win on GPUs.

## Applicable Scenarios

- Code contains hand-implemented bit operations (counting bits, finding the highest/lowest
  set bit, bit reversal, etc.)
- Simple conditional operations (e.g., `if (x < 0) x = -x` can be replaced with `fabsf`)
- Intra-warp data exchange currently going through shared memory
- Severe branch divergence where the branch body is simple enough to be replaced with
  branchless instructions
- Type punning between float and integer bit patterns

## Implementation Notes

1. Identify replaceable patterns:
   - Manual bit-counting loop -> `__popc(x)` / `__popcll(x)`
   - Find the most significant bit / compute log2 floor -> `31 - __clz(x)` (32-bit)
   - Find the lowest set bit -> `__ffs(x)`
   - Bit reversal -> `__brev(x)` / `__brevll(x)`
   - Absolute value -> `fabsf(x)` / `abs(x)`
   - Conditional assignment -> `min/max` or `__shfl_*` selection
   - Floating-point bit manipulation -> `__float_as_uint(x)` / `__uint_as_float(u)`
2. Intra-warp data exchange:
   - Cross-lane broadcast -> `__shfl_sync(mask, val, src_lane)`
   - Shift up/down -> `__shfl_up_sync` / `__shfl_down_sync`
   - XOR exchange -> `__shfl_xor_sync`
   - Replace "store to shared memory + sync + load from shared memory" with shuffles
3. Branchless techniques:
   - Replace `if` with bit masks: `(cond ? a : b)` -> selection constructed with bit operations
   - Replace boundary-check branches with `min`/`max`/`clamp`
   - Replace multi-branch switches with LUTs (lookup tables)
4. Use the 64-bit variants (`__popcll`, `__brevll`, `__clzll`, `__ffsll`) for 64-bit integers

## Code Example

```cuda
// Example 1: __popc instead of a manual bit-counting loop
__device__ int count_bits_bad(unsigned int x) {
    int cnt = 0;
    while (x) {        // loop + branch, inefficient and may diverge
        cnt += x & 1;
        x >>= 1;
    }
    return cnt;
}

__device__ int count_bits_good(unsigned int x) {
    return __popc(x);  // single hardware instruction, no branch
}

// Example 2: log2 floor with __clz
__device__ int log2_floor(unsigned int x) {
    return 31 - __clz(x);  // x must be > 0
}

// Example 3: intra-warp prefix sum (shuffle instead of shared memory)
__device__ float warp_prefix_sum(float val) {
    unsigned int full_mask = 0xffffffff;
    #pragma unroll
    for (int delta = 1; delta < 32; delta <<= 1) {
        float n = __shfl_up_sync(full_mask, val, delta);
        if (delta <= (threadIdx.x & 31)) {  // note: this branch is uniform within the warp
            val += n;
        }
    }
    return val;
}

// Example 4: eliminate boundary branches with min/max
__device__ float clamp_bad(float x, float lo, float hi) {
    if (x < lo) return lo;   // may cause divergence
    if (x > hi) return hi;
    return x;
}

__device__ float clamp_good(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);  // two hardware instructions, no branch
}

// Example 5: bit-level type punning (floating-point bit manipulation)
__device__ float flip_sign_bit(float x) {
    unsigned int u = __float_as_uint(x);
    u ^= 0x80000000u;    // flip the sign bit
    return __uint_as_float(u);
}
```

## Caveats

- The result of `__clz(0)` is undefined (behavior varies by architecture); handle input 0 specially
- The `__shfl_*` family requires the `_sync` suffix (Volta+); a full participation mask must
  be provided
- Warp shuffle exchanges data only within a warp (32 threads); cross-warp exchange still
  needs shared memory
- Bit operations work on integer types; convert via `__float_as_uint` etc. for floats
- `__ffs(x)` returns the position of the lowest set bit (1-based) and returns 0 for x=0;
  handle the 0 input case
- Overusing bit tricks hurts readability; replace only hot paths with clear performance gains

## Runtime Pitfalls

- **__clz(0) is undefined** — `31 - __clz(0)` returns an architecture-dependent value, so a zero input yields a bogus bit position and a later index runs out of range (cudaErrorIllegalAddress (700)). Fix/check: test for zero and define the return explicitly before using the result as an index.
- **__ffs(0) yields a negative index** — `__ffs(0)` returns 0, so subtracting 1 for a zero-based position produces -1 and the following access faults with cudaErrorIllegalAddress (700). Fix/check: guard `x != 0` and handle the zero case separately.
- **Shuffle mask names inactive lanes** — calling `__shfl_sync` with a full mask inside a branch where some lanes have already returned (e.g. after an early bounds exit) is undefined: active lanes get garbage or the warp hangs. Fix/check: hoist shuffles above divergent returns and use `__activemask()` or a ballot-derived mask.
- **Cross-warp shuffle assumption** — using `__shfl_*` to exchange data between warps (e.g. as a block reduction) silently returns wrong values because shuffles only reach the 32 lanes of the issuing warp. Fix/check: use shared memory or cluster barriers for any cross-warp exchange.
- **NaN semantics change under branchless min/max** — replacing an if-chain with `fminf`/`fmaxf` changes NaN and signed-zero results, so outputs match on normal data but diverge on edge values. Fix/check: compare against the branchy version on NaN/Inf/±0 inputs and pick the intrinsic with the required semantics.
- **64-bit value truncated through a 32-bit intrinsic** — applying `__popc`/`__brev` to the low word of a 64-bit input instead of `__popcll`/`__brevll` drops the upper bits and returns wrong counts or masks with no error. Fix/check: use the ll variants or combine both halves explicitly.

## References

- CUDA C++ Programming Guide: `__popc`, `__brev`, `__clz`, `__ffs` intrinsics
  (CUDA Math API, wrap-around functions)
- CUDA C++ Programming Guide §10.22 "Warp Shuffle Functions"
  (`__shfl_sync`, `__shfl_up_sync`, `__shfl_down_sync`, `__shfl_xor_sync`)
- CUDA C++ Programming Guide §17.2 "Intrinsic Functions" (fast-math intrinsics such as
  `__sinf`; bit-reinterpretation functions such as `__float_as_uint`/`__uint_as_float` are
  documented in the CUDA Math API)
- CUDA C++ Best Practices Guide §13.1 "Branching and Divergence"
  (recommendations for eliminating branch divergence)
- Source anchor: CUDA C++ Programming Guide intrinsic functions (`__popc`, `__brev`, `__clz`, `__ffs`).
