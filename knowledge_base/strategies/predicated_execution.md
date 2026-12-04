# predicated_execution

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: all
- Bottleneck type: warp branch divergence / control flow

## Principle

CUDA Best Practices Guide §13.2 "Branch Predication" explains the branch predication mechanism in detail:

> When using branch predication, none of the instructions whose execution depends on the controlling condition is skipped. Instead, each such instruction is associated with a per-thread condition code or predicate that is set to true or false according to the controlling condition. Although each of these instructions is scheduled for execution, only the instructions with a true predicate are actually executed. Instructions with a false predicate do not write results, and they also do not evaluate addresses or read operands.

When threads in a warp take different paths at a branch, warp divergence occurs — both paths must be executed, inactive threads are masked off, and effective throughput drops.

For **short branches** (branches whose body contains only a few instructions), the compiler replaces the actual branch instruction with predication: all instructions are issued, but each carries a predicate condition; threads with a false predicate write no results and read no operands. This avoids the cost of branching and reconvergence.

Common ways to enable predication manually:
- **Ternary operator (`? :`)**: `x = cond ? a : b`, which the compiler predicates easily
- **Boolean arithmetic**: `x = a * cond + b * (1 - cond)` (only when cond is an integer 0/1)
- **Select instructions**: e.g., PTX `selp` emitted by the compiler from ternaries (hand-rolled
  bit tricks such as `__float_as_uint` are not recommended — poor readability)
- **Rewrite short ifs as branchless expressions**

> The compiler replaces a branch instruction with predicated instructions only if the number of instructions controlled by the branch condition is less than or equal to a certain threshold.

The compiler has a threshold; branches above it are not predicated automatically. Long branches
should keep their real branch structure, because predicating long code is slower instead.

## Applicable Scenarios

- Short branches within a warp (1-5 instructions in the branch body) whose conditions vary
  across the warp
- NCU shows `smsp__warps_active.avg.per_cycle_active` is high but `smsp__inst_executed.sum`
  is abnormally high (many predicated-off instructions still consume issue slots)
- Simple conditional assignments, conditional add/subtract, min/max operations
- Boundary handling (e.g., convolution padding checks)
- Compare-and-swap operations in sorting algorithms

## Implementation Notes

1. **Identify short branches**: find conditional statements whose if-body is short
   (1-3 assignment/arithmetic instructions).
2. **Replace if/else with the ternary operator**:

   ```cuda
   // Before: may cause branch divergence
   if (x > 0.0f) {
       y = x;
   } else {
       y = 0.0f;
   }
   // After: predicated (branchless)
   y = x > 0.0f ? x : 0.0f;
   ```

3. **Replace conditional checks with intrinsics**:
   - `fmaxf(x, 0.0f)` instead of `x > 0 ? x : 0` (ReLU)
   - `fminf`, `fabsf`, etc.
   - `min()`, `max()` for integers

4. **Boolean multiply/add (for integer 0/1 conditions)**:

   ```cuda
   // cond is an integer that is 0 or 1
   result = val_true * cond + val_false * (1 - cond);
   ```

5. **Make predication easier for the compiler**:
   - Keep if-bodies short
   - Avoid function calls inside branches
   - Avoid complex memory accesses inside branches
   - Use `#pragma unroll` to unroll loops, reducing the impact of in-loop branches

6. **Do not predicate long branches**: if the branch body contains many instructions,
   keeping the branch is better — predication executes all paths, so long code gets slower.

## Code Example

```cuda
// Example: branchless ReLU
__device__ float relu_branch(float x) {
    // Before: may diverge
    if (x > 0.0f) return x;
    else return 0.0f;
}
__device__ float relu_predicated(float x) {
    // After: fmaxf, branchless (single instruction)
    return fmaxf(x, 0.0f);
}

// Example: predicated bounds checking
__global__ void clip_kernel(float* out, const float* in, int H, int W) {
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Before: bounds check may cause warp divergence (boundary threads take a different path)
    // if (row >= 0 && row < H && col >= 0 && col < W) {
    //     out[row * W + col] = in[row * W + col] * 2.0f;
    // }

    // After: clamp + conditional write
    // Note: this is only an example; bounds checks are usually still needed to avoid
    // out-of-bounds access. The intent here is to show the predication idea.
    int r = min(max(row, 0), H - 1);
    int c = min(max(col, 0), W - 1);
    bool valid = (row >= 0 && row < H && col >= 0 && col < W);
    float val = in[r * W + c] * 2.0f;
    if (valid) out[row * W + col] = val;  // predicated single store
}

// Example: compare-swap (core operation in sorting)
__device__ void compare_swap(float& a, float& b, bool ascending) {
    // Before: branch divergence (different threads in the warp take different directions)
    // if (ascending ? (a > b) : (a < b)) {
    //     float tmp = a; a = b; b = tmp;
    // }

    // After: branchless compare-swap
    float mn = fminf(a, b);
    float mx = fmaxf(a, b);
    a = ascending ? mn : mx;
    b = ascending ? mx : mn;
}

// Example: merging multiple conditions into one select
__device__ float blend(float a, float b, float t) {
    // Replace multiple conditional branches with fminf/fmaxf
    t = fminf(fmaxf(t, 0.0f), 1.0f);  // clamp to [0, 1]
    return a * (1.0f - t) + b * t;    // lerp, completely branchless
}
```

## Caveats

- Predication avoids branch overhead, but instructions from both sides are still issued
  (false-predicate instructions write no results and read no operands). For long branches,
  predication is actually slower
- The compiler has a threshold for automatic predication; short branches are usually handled
  automatically without manual rewriting. Complex cases (e.g., short branches containing
  function calls or memory operations) may need manual help
- Predicated code can be less readable — weigh performance gains against maintainability
- Predicated memory instructions need care: loads/stores with false predicates perform no
  address computation or memory access, but the instructions are still counted as issued
- Never predicate branches containing `__syncthreads()` — this is undefined behavior
- Intrinsics such as `min`/`max`/`fminf`/`fmaxf` map to single instructions and are the
  preferred way to predicate
- Independent Thread Scheduling on Volta+ changed the branch execution model, but the basic
  predication principle still applies

## Runtime Pitfalls

- **Barrier inside a predicated region** — If a converted branch body contains `__syncthreads()`, or a ternary guards a path only some threads take, not all threads reach the barrier and the block hangs or behaves undefined. Fix/check: never predicate barrier-containing code and keep `__syncthreads()` outside any thread-varying condition.
- **Predicating a long branch** — Replacing a large if/else with a ternary makes every instruction issue for all threads, so the kernel executes far more work and runs slower with no error. Fix/check: keep real branches for bodies longer than a few instructions and inspect the SASS for the predicated sequence.
- **Boolean arithmetic with non-binary conditions** — `val_true * cond + val_false * (1 - cond)` is correct only when cond is exactly 0 or 1; a full-width mask or a float condition silently corrupts the result. Fix/check: normalize the condition to 0/1 explicitly and prefer `selp` / `fminf` / `fmaxf`.
- **Clamp rewrites the loaded address** — Replacing a bounds check with `min(max(row,0),H-1)` makes invalid threads load the clamped element unconditionally; when H or W is zero or the index arithmetic overflows, the address is out of range and raises cudaErrorIllegalAddress (700). Fix/check: keep a real guard around the load or prove the clamped index is in range for every thread.
- **NaN semantics of branchless compare-swap** — `fminf` / `fmaxf` drop NaN while an if/else comparison propagates it, so a sorting kernel built from predicated min/max orders NaN-bearing keys differently and returns an incorrectly sorted result. Fix/check: test with NaN inputs and add explicit NaN ordering where the contract requires it.
- **Side-effect branches turned into selects** — Converting an if that performs a store or atomic into a ternary evaluates both expressions, so the side effect runs for threads that should not perform it or is lost when the select discards it. Fix/check: keep side-effecting code in a real branch and predicate only pure value selection.

## References

- CUDA C++ Best Practices Guide §13.2 "Branch Predication" (predication principle and compiler behavior)
- CUDA C++ Best Practices Guide §12.1.2 "Control Flow Instructions" (control-flow instructions and warp divergence)
- CUDA C++ Programming Guide §10.19 "Warp Vote Functions" (warp-level vote and predicate-related functions)
- CUDA C++ Best Practices Guide §13.1 "Branching and Divergence" (branching and divergence overview)
