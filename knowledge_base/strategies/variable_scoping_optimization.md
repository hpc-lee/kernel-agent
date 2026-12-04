# variable_scoping_optimization

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: all
- Bottleneck type: register pressure / occupancy

## Principle

Variable scoping optimization reduces the number of simultaneously live registers per thread by
arranging the declaration position, storage class, and lifetime of variables, thereby lowering
register pressure and raising occupancy.

The CUDA compiler (nvcc + ptxas) performs live-variable analysis and register allocation, but the
way code is written significantly affects the compiler's optimization results. Sensible scope
management helps the compiler:

- **Free registers early**: declare variables in the innermost scope so the compiler can reclaim
  their registers as soon as they are no longer used
- **Reduce the number of simultaneously live variables**: separate independent computation phases
  with `{ }` blocks so variables of different phases do not overlap in lifetime
- **Choose the right storage class**: `__constant__` for constants, `__shared__` for data shared
  by many threads, registers for short-lived per-thread values
- **`const` qualifier**: mark invariants to help the compiler with constant propagation and
  better register allocation
- **`__restrict__` qualifier**: helps the compiler's alias analysis, reducing unnecessary memory
  reads and temporaries

CUDA C++ Programming Guide §5.3 "Memory Hierarchy" describes the roles of the memory spaces,
including local memory, which holds automatic variables that cannot fit in registers.

## Applicable Scenarios

- Register pressure is high but not yet spilling; you want to lower it further to raise occupancy
- Functions or kernels with many local variables whose lifetimes could be shortened
- Large kernel functions with multiple independent computation phases
- Array variables are placed in local memory (`-Xptxas -v` shows local memory usage)
- Variables are all declared at the top of the function (old C style), with lifetimes covering
  the whole function

## Implementation Notes

1. **Localize variable declarations**: declare at first use instead of at the top of the function.

   ```cuda
   // Before: all variables declared at the top, simultaneously live
   __global__ void bad_scope(float* out, const float* in, int N) {
       int i;
       float a, b, c, d, e, f;
       i = blockIdx.x * blockDim.x + threadIdx.x;
       if (i < N) {
           a = in[i];
           b = a * 2.0f;
           c = b + 1.0f;
           // ...
       }
   }

   // After: declared on demand, shorter lifetimes
   __global__ void good_scope(float* out, const float* in, int N) {
       int i = blockIdx.x * blockDim.x + threadIdx.x;
       if (i < N) {
           float a = in[i];
           float b = a * 2.0f;
           // a's register may be reclaimed here
           float c = b + 1.0f;
           // ...
       }
   }
   ```

2. **Separate independent phases with scope blocks**:

   ```cuda
   {
       // Phase 1: normalization
       float mean = compute_mean(...);
       float std = compute_std(...);
       normalize(data, mean, std);
   }  // mean's and std's registers are released here

   {
       // Phase 2: transformation
       float scale = 2.0f;
       transform(data, scale);
   }  // scale's register is released here
   ```

3. **Choose the right storage class**:
   - Read-only global constants -> `__constant__` (uses the constant cache, no registers)
   - Data shared within a block -> `__shared__` (shared by all threads, no registers)
   - Small short-lived thread-private temporaries -> registers (the default)
   - Large thread-private arrays -> local memory (handled automatically by the compiler, or
     explicitly with `__local__`)

4. **Use `const` for invariants**: the compiler can propagate `const` values and may avoid
   allocating registers for them.

5. **Use `__restrict__` for pointers**: tells the compiler the pointers do not alias, enabling
   better memory access and register optimization.

6. **Array variables**: if the array index is a compile-time constant, the compiler may keep the
   array in registers; with dynamic indices it must go to local memory. Small arrays (4-8
   elements) are often better replaced by scalar variables.

## Code Example

```cuda
// Example 1: shorten variable lifetimes + scope blocks
__global__ void scoped_pipeline(float* out, const float* in, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val = in[idx];

    // Phase 1: normalization
    {
        float mean = 0.5f;    // live only in this scope
        float inv_std = 2.0f;
        val = (val - mean) * inv_std;
    }  // mean's and inv_std's registers can be reclaimed

    // Phase 2: activation
    {
        float neg_val = -val;  // live only in this scope
        val = 1.0f / (1.0f + expf(neg_val));  // sigmoid
    }  // neg_val's register can be reclaimed

    // Phase 3: scale the output
    out[idx] = val * 2.0f - 1.0f;
}

// Example 2: const + __restrict__ help the compiler optimize
__global__ void const_restrict_example(
    float* __restrict__ out,
    const float* __restrict__ in,
    const float scale,
    const int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // scale is const; the compiler may embed it as an immediate operand, using no register
    if (i < N) {
        out[i] = in[i] * scale;
    }
}

// Example 3: shared memory instead of registers for common temporaries
__global__ void shared_constants(float* out, const float* in,
                                  int N, float param1, float param2,
                                  float param3, float param4) {
    // Store block-shared parameters in shared memory to save per-thread registers
    // If every thread kept the 4 parameters in registers: 4 regs/thread x 256 threads = 1024 regs
    // In shared memory: only 4 x 4B = 16 bytes
    __shared__ float s_p1, s_p2, s_p3, s_p4;

    int tid = threadIdx.x;
    if (tid == 0) {
        s_p1 = param1;
        s_p2 = param2;
        s_p3 = param3;
        s_p4 = param4;
    }
    __syncthreads();

    // Read from shared memory (~20-cycle latency, but saves registers)
    float p1 = s_p1, p2 = s_p2, p3 = s_p3, p4 = s_p4;

    int i = blockIdx.x * blockDim.x + tid;
    if (i < N) {
        float v = in[i];
        v = v * p1 + p2;
        v = v * p3 + p4;
        out[i] = v;
    }
}

// Example 4: replace a dynamically indexed small array with scalars
__device__ float small_array_as_scalars(float x) {
    // Before: a dynamically indexed array must live in local memory
    // float coeffs[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    // float result = 0.0f;
    // for (int i = 0; i < 4; i++) {
    //     result += coeffs[i] * powf(x, (float)i);
    // }

    // After: unrolled into scalars; the compiler can keep them in registers
    float c0 = 1.0f, c1 = 2.0f, c2 = 3.0f, c3 = 4.0f;
    return c0 + c1 * x + c2 * x * x + c3 * x * x * x;
}
```

## Caveats

- Modern compilers (nvcc with -O2/-O3) already do a good job of live-variable analysis and
  register allocation; manual scoping gains can be limited
- Scope blocks (`{ }`) are only hints to the compiler; it does not strictly reclaim registers at
  scope boundaries
- Moving variables into shared memory introduces shared memory latency (~20 cycles); if these
  variables are used frequently, the trade may not pay off
- `const` has limited effect on basic-type parameters (float, int) -- the compiler usually
  recognizes constants already; but `const` on pointers and arrays helps optimization
- The effect of `__restrict__` depends on actual aliasing; if there was no aliasing to begin
  with, adding it changes nothing
- Array scalarization only suits very small arrays (< 8 elements); larger arrays lose performance
  to code bloat instead
- Variable scoping is the "first step" of register-pressure optimization: low cost, low risk;
  try it first
- Compare register usage before/after with `nvcc -Xptxas -v` to confirm the actual effect

## Runtime Pitfalls

- **Uninitialized shared copies** — moving parameters into `__shared__` without a single-writer initialization and a following `__syncthreads()` lets other threads read garbage, producing wrong output with no error. Fix/check: keep the one-thread store plus barrier, or read the parameters directly from their argument registers.
- **Shared-memory latency on hot values** — values moved from registers into shared memory and then read in an inner loop add a shared-memory round trip per access; the kernel is correct but slower. Fix/check: use NCU to confirm the register saving actually raised occupancy before keeping the move.
- **`__restrict__` on aliasing pointers** — promising no aliasing when input and output overlap lets the compiler reorder or eliminate loads, yielding silently wrong results. Fix/check: annotate only pointers that never alias, and compare against a build without `__restrict__` when debugging.
- **Hand-unrolled scalar arrays** — replacing a small array with individual scalars can raise live registers and code size, pushing the kernel into spills or lower occupancy instead of reducing pressure. Fix/check: compare `-Xptxas -v` register and spill counts before and after.
- **Scope blocks that do not change allocation** — braces are not a hard lifetime boundary, so the measured register count and occupancy can stay identical; there is no error, just no gain. Fix/check: verify with `-Xptxas -v` and use `__launch_bounds__` if occupancy must be capped.

## References

- CUDA C++ Best Practices Guide §10.2.7.1 "Register Pressure" (register pressure and remedies)
- CUDA C++ Programming Guide §5.3 "Memory Hierarchy" (memory hierarchy and space characteristics)
- CUDA C++ Programming Guide §10.2 "Variable Memory Space Specifiers" (storage-class specifiers)
- CUDA C++ Programming Guide §10.38 "Launch Bounds" (more direct register-use control)
- CUDA C++ Best Practices Guide §11.1 "Occupancy" (occupancy and performance)
