# branch_reduction_techniques

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: all
- Bottleneck type: warp branch divergence / control flow

## Principle

Branch-reduction techniques convert multiple conditional branches into computation plus direct lookups
via lookup tables, bit operations, computed branch-target indices, etc., reducing the number and severity of warp divergences.

CUDA Best Practices Guide §12.1.2 "Control Flow Instructions" states:

> Any flow control instruction (if, switch, do, for, while) can significantly impact the effective instruction throughput by causing threads of the same warp to diverge... If this happens, the different executions paths have to be serialized, increasing the total number of instructions executed for this warp.

When threads in a warp take different branch paths, all paths must execute serially and the effective throughput
drops by a factor equal to the number of paths. Common branch-reduction techniques:

- **Lookup Table**: replace switch-case or nested if-else with an array lookup, using the condition value as the index to fetch the result directly.
- **Bit Operations Instead of Branches**: implement conditional selection with bit operations (shifts, masks, bit extraction), e.g., sign extension (`(x >> 31) & mask`).
- **Computed Branch Index**: flatten nested conditions into a linear index, replacing multiple tests with a single computation.
- **Data-Driven Execution**: encode the branch logic into the data and handle all cases with a uniform computation path.
- **Merging Similar Branches**: merge branch paths that differ only slightly into one path, using predication for the differing parts.

The core idea of these techniques: **replace branches with computation**, substituting divergent control flow
with a uniform path of memory accesses or arithmetic operations.

## Applicable Scenarios

- Heavy branch divergence within warps (NCU shows a high `derived__avg_thread_executed` value — the average
  number of thread-level instructions executed per warp — or `branch_inst_executed` reporting many unique
  branch targets per instruction)
- switch-case statements with many cases, where different threads in a warp take different cases
- Deeply nested if-else structures
- Index-based discrete selection (choosing different operations based on enum values or category labels)
- Algorithms that are naturally branch-heavy: sorting, classification, decision trees, etc.

## Implementation Notes

1. **switch -> lookup table**: when the switch cases are consecutive integers and the result is data, replace the switch with an array lookup.

   ```cuda
   // Before: the switch may diverge repeatedly
   int val;
   switch (type) {
       case 0: val = a + b; break;
       case 1: val = a - b; break;
       case 2: val = a * b; break;
       case 3: val = a / b; break;
   }

   // After: a lookup table (if all results can be precomputed)
   // or a table of function pointers (if the operations are complex)
   ```

2. **Bit-operation tricks**:
   - Sign extraction: `int sign = (x >> 31) | 1;` (yields +1 or -1)
   - Conditional mask: `int mask = -(cond);` (cond=0 -> 0, cond=1 -> all ones)
   - Branchless maximum: `max_val = a ^ ((a ^ b) & -(a < b));`

3. **Computed branch index**: encode multi-dimensional conditions into a one-dimensional index and replace multiple tests with a single lookup.

4. **Data reordering**: if different categories of data need different processing, sort / bucket the data by category first, then process each category in bulk (avoiding a branch test per data point).

5. **Function pointer table (note: function pointers have overhead on GPUs)**: for many cases where each case does substantial work, a function pointer table may beat switch, but it must be benchmarked.

6. **Prefer warp-uniform branches first**: if the branch condition is uniform within a warp (e.g., the condition depends only on `threadIdx.x / warpSize`), there is no divergence and no optimization is needed.

## Code Example

```cuda
// Example: switch -> lookup table (activation function selector)
enum ActFunc { RELU, SIGMOID, TANH, LEAKY_RELU };

__constant__ float leaky_slope = 0.01f;

__device__ float activate_lut(float x, ActFunc type) {
    // Before: the switch may diverge
    // switch (type) {
    //     case RELU:        return fmaxf(x, 0.0f);
    //     case SIGMOID:     return 1.0f / (1.0f + expf(-x));
    //     case TANH:        return tanhf(x);
    //     case LEAKY_RELU:  return x > 0 ? x : leaky_slope * x;
    // }
    // return x;

    // After: if type is uniform within the warp, there is no divergence;
    // if it differs, divergence remains but instruction scheduling is simpler
    // (switch-case usually compiles to a jump table)
    // An even better approach: bucket the data by type and call a dedicated kernel per bucket
    if (type == RELU) return fmaxf(x, 0.0f);
    if (type == SIGMOID) return 1.0f / (1.0f + expf(-x));
    if (type == TANH) return tanhf(x);
    return x > 0.0f ? x : leaky_slope * x;
}

// Example: branchless sign and absolute value with bit operations
__device__ float fast_abs(float x) {
    // Clear the sign bit with bit operations (equivalent to fabsf; demo only)
    // In practice just use fabsf(x)
    int bits = __float_as_int(x) & 0x7fffffff;
    return __int_as_float(bits);
}

__device__ int sign_of(int x) {
    // Branchless sign function: returns 1 for x>0, -1 for x<0, 0 for x=0
    return (x > 0) - (x < 0);  // the compiler predicates this
}

// Example: computed index instead of nested if-else
__device__ int get_cell_index(int x, int y, int z, int nx, int ny) {
    // Before: multiple bounds checks + branches
    // if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0) return -1;
    // return z * nx * ny + y * nx + x;

    // After: clamp into the valid range (branchless, using min/max)
    // Note: this changes the semantics from "return -1 when out of bounds"
    // to "clamp to the boundary"
    // Use only when the application allows it
    x = min(max(x, 0), nx - 1);
    y = min(max(y, 0), ny - 1);
    z = min(max(z, 0), 10);  // assume z's valid range is [0, 10]
    return z * nx * ny + y * nx + x;
}

// Example: branch optimization in a histogram (atomic instead of branch-based counting)
__global__ void histogram_atomic(int* hist, const float* data, int N,
                                  float min_val, float bin_width, int nbins) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float val = data[i];
        int bin = (int)((val - min_val) / bin_width);

        // Before: branch to test for out-of-bounds
        // if (bin >= 0 && bin < nbins) {
        //     atomicAdd(&hist[bin], 1);
        // }

        // After: clamp bin into the valid range (branchless, but semantics differ
        // slightly — out-of-range values count into the boundary bin instead of being dropped)
        bin = min(max(bin, 0), nbins - 1);
        atomicAdd(&hist[bin], 1);
    }
}
```

## Caveats

- Lookup tables need extra memory space and memory accesses; if the table is tiny and the computation trivial, it may not pay off
- Bit-operation tricks are hard to read; use them only on hot paths and add detailed comments
- Function pointer tables have overhead on GPUs (indirect jumps) and are not guaranteed to beat switch-case; benchmark
- Branch reduction may increase the instruction count per thread (both sides execute some computation); trade branch overhead against extra computation
- If the branch condition is warp-uniform (coalesced branching), the branch itself does not diverge and needs no optimization
- The most thorough branch reduction is **reordering data by branch outcome** (stream compaction / bucketing), then calling a dedicated kernel for each category — a higher-level optimization
- Watch semantic correctness when predicating bounds checks: clamping and dropping out-of-bounds values are different behaviors; choose per business requirements

## Runtime Pitfalls

- **Clamping changes semantics** — replacing the `bin >= 0 && bin < nbins` predicate with min/max counts out-of-range samples into edge bins instead of dropping them, so results are silently wrong at the boundaries. Fix/check: diff against the original kernel on inputs that hit both extremes, or keep the predicate where dropping is required.
- **LUT indexed without a range check** — using the raw selector as the table index reads outside the table for unexpected values, returning garbage or faulting with cudaErrorIllegalAddress (700). Fix/check: clamp or mask the selector to the table size and initialize every entry.
- **Sign trick mishandles zero** — `(x >> 31) | 1` returns +1 for x == 0, so classification code sends zero down the positive path. Fix/check: use `(x > 0) - (x < 0)` or handle zero explicitly, and unit-test x = 0.
- **Host/foreign function pointer in a table** — filling a device function-pointer table with host pointers or symbols from another module produces cudaErrorInvalidDeviceFunction (98) or an illegal jump. Fix/check: populate the table only with __device__ functions from the same linked image and validate the call.
- **Predication grows instruction count** — converting a rare branch into computation makes both paths execute, so a compute-bound kernel slows down even though divergence disappears. Fix/check: measure executed instructions and time before/after, and keep the branch when it is warp-uniform.
- **Reordering changes observable order** — bucketing/compacting by branch outcome permutes the outputs, so downstream code or a reference comparison sees the wrong sequence. Fix/check: scatter results back through a saved index or make the consumer order-insensitive.

## References

- CUDA C++ Best Practices Guide §12.1.2 "Control Flow Instructions" (control flow instructions and warp divergence)
- CUDA C++ Best Practices Guide §13 "Control Flow" (overview of control-flow optimization)
- CUDA C++ Best Practices Guide §13.2 "Branch Predication" (branch predication, complementary to branch reduction)
- CUDA C++ Programming Guide §10.19 "Warp Vote Functions" (warp vote functions for detecting branch uniformity)
