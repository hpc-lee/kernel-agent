# register_pressure_reduction

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: all
- Bottleneck type: occupancy / register pressure

## Principle

Register pressure means that each thread in the kernel uses too many registers, reducing the
number of warps/blocks that can reside on an SM, and thus lowering occupancy.

CUDA Best Practices Guide §10.2.7.1 "Register Pressure" explains:

> Register pressure occurs when there are not enough registers available for a given task. Even though each multiprocessor contains thousands of 32-bit registers... these are partitioned among concurrent threads. To prevent the compiler from allocating too many registers, use the -maxrregcount=N compiler command-line option or the launch bounds kernel definition qualifier to control the maximum number of registers to allocated per thread.

CUDA Programming Guide §8.2.3 notes:

- The register file per SM is fixed in size (e.g., A100/sm_80 has 65536 32-bit registers, as
  does H100/sm_90)
- Registers are allocated at warp granularity: registers per thread x threads per warp x
  active warps <= total registers
- When register pressure is too high, the compiler spills some variables to local memory
  (register spilling), which severely hurts performance

Ways to reduce register pressure:
- Reduce the number of simultaneously live variables per thread (shorten lifetimes, reuse variables)
- Use `__launch_bounds__` to guide the compiler's register allocation
- Use the `-maxrregcount` compiler option to cap registers per thread
- Store some data in shared memory instead of registers
- Reduce loop unrolling (unrolling increases register usage)
- Use `const` and `__restrict__` to help the compiler allocate registers better

## Applicable Scenarios

- NCU shows low occupancy and the bottleneck analysis points to registers
  (`smsp__warps_active.avg` < 50% of the theoretical maximum)
- `nvcc -Xptxas=-v` shows too many registers per thread (e.g., > 64)
- The compiler reports "too many resources requested for launch" (cannot launch due to
  insufficient registers)
- High local memory traffic (high `local_load` / `local_store` metrics), indicating spilling
- Kernels with many live local variables, deeply unrolled loops, or complex expressions

## Implementation Notes

1. **Measure register usage**:
   ```bash
   nvcc -Xptxas=-v -arch=sm_80 kernel.cu
   # Output: ptxas info    : Compiling entry function ...
   #         ptxas info    : Used N registers, ... bytes smem, ... bytes cmem
   ```

2. **Compute theoretical occupancy**:
   - Max registers per SM / (registers per thread x threads per block) = max warps/blocks
   - Compare with the `cudaOccupancyMaxActiveBlocksPerMultiprocessor` API result

3. **Reduce live variables**:
   - Shorten variable lifetimes: declare only when needed, let variables die when unused
   - Reuse variables: use the same register variable across phases (the compiler usually does
     this automatically; complex cases need manual work)
   - Move long-lived variables to shared memory or constant memory

4. **Use `__launch_bounds__`**: tell the compiler the maximum threads per block and the
   minimum blocks per SM; the compiler adjusts its register allocation strategy accordingly.

5. **Use `-maxrregcount=N`**: globally limits registers for all kernels, but may cause more
   spilling.

6. **Reduce loop unrolling**: `#pragma unroll 1` or a smaller unroll factor lowers register
   pressure.

7. **Use shared memory instead of registers**: for variables shared by multiple threads, keep
   them in shared memory so all threads share them, saving registers.

## Code Example

```cuda
// Example 1: shorten variable lifetimes to reduce simultaneously live variables
__global__ void short_lifetime_kernel(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        // Before: all variables live at once, using more registers
        // float a = in[i] * 2.0f;
        // float b = a + 1.0f;
        // float c = sinf(b);
        // float d = c * c;
        // float e = expf(d);
        // out[i] = e;

        // After: reuse/shorten lifetimes as much as possible (the compiler usually
        // does this, but complex expressions may need help)
        float tmp = in[i] * 2.0f + 1.0f;    // a + b -> one step, one fewer variable
        tmp = sinf(tmp);                      // overwrite tmp
        tmp = tmp * tmp;                      // c * c
        out[i] = expf(tmp);                   // write the result directly
    }
}

// Example 2: guide the compiler with __launch_bounds__
// Tells the compiler: max 256 threads per block, at least 4 blocks per SM
// The compiler tries to keep registers within the range that fits 4 blocks
__global__ void __launch_bounds__(256, 4)
launch_bounds_kernel(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        // ... complex computation ...
        out[i] = in[i] * 2.0f;
    }
}

// Example 3: reduce loop unrolling to lower register pressure
__global__ void reduced_unroll_kernel(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    // Before: unrolled 8 times, needing 8 temporary registers
    // #pragma unroll 8
    // for (int j = i; j < N; j += stride) {
    //     float v0 = in[j];
    //     float v1 = in[j + stride];
    //     ...
    // }

    // After: no unrolling (or unroll 2), reducing register usage
    #pragma unroll 2
    for (int j = i; j < N; j += stride) {
        out[j] = in[j] * 2.0f;
    }
}

// Example 4: keep temporary data in shared memory to save registers
__global__ void shared_mem_temporary(float* out, const float* in, int N) {
    // Store block-common temporary data in shared memory
    // instead of giving every thread its own copy in registers
    __shared__ float s_common_factor;
    __shared__ float s_mean;

    int tid = threadIdx.x;

    if (tid == 0) {
        s_common_factor = 2.0f * 3.14159f / N;  // computed by one thread only
    }
    __syncthreads();
    // All threads read from shared memory, no per-thread copies
    float factor = s_common_factor;

    int i = blockIdx.x * blockDim.x + tid;
    if (i < N) {
        out[i] = in[i] * factor;
    }
}
```

## Caveats

- Reducing register pressure usually means fewer registers per thread, which can cause more
  spilling to local memory and actually hurt performance. Find the balance between occupancy
  and spilling
- The `minBlocksPerMultiprocessor` parameter of `__launch_bounds__` is a hint, not a hard
  limit; the compiler may not satisfy it if spilling would result
- `-maxrregcount` is a global setting affecting all kernels; prefer `__launch_bounds__` for
  per-kernel control
- Replacing registers with shared memory introduces shared memory access latency (about 20
  cycles) and bank conflict risk; use it only when register pressure really needs to drop
- Reducing loop unrolling can lower ILP (instruction-level parallelism) and hurt
  compute-bound kernels
- Register allocation is a complex compiler optimization; manual tweaks have limited effect.
  Prefer reducing variable count at the algorithm level
- The register file per SM is 64K 32-bit registers (256 KB) on sm_70/sm_80/sm_90 alike; the
  difference is the per-thread register limit: 255 on sm_70/80/86/90, raised to 256 on
  sm_90a/sm_100a (register capacity can be reallocated among warpgroups on sm_90a+)
- 256 registers is the per-thread ceiling (the maximum is architecture-dependent); beyond it
  spilling is unavoidable

## Runtime Pitfalls

- **Cap turns into spilling** — `-maxrregcount` or an aggressive `__launch_bounds__` minBlocks squeezes registers below what the kernel needs, so ptxas emits spill loads/stores and the kernel is slower even though occupancy rose. Fix/check: compare spill bytes and stack frame with achieved occupancy before and after, and relax the cap until spilling disappears.
- **Launch rejected by the register budget** — a block whose registers exceed the device limit, or a blockDim larger than the `__launch_bounds__` maxThreadsPerBlock, fails at launch with cudaErrorLaunchOutOfResources (701). Fix/check: keep blockDim within the launch-bounds value and confirm resident blocks with `cudaOccupancyMaxActiveBlocksPerMultiprocessor`.
- **Registers constrained with no occupancy gain** — when shared memory or block slots already cap blocks per SM, the reduced register budget only adds spilling and does not raise residency. Fix/check: read `launch__occupancy_limit_*` in NCU first and tune only the resource actually limiting blocks.
- **Race on the shared-memory replacement** — moving per-thread temporaries into `__shared__` as in the factor example without a `__syncthreads()` between the single-writer store and the block-wide read makes threads consume uninitialized shared data, giving nondeterministic output. Fix/check: barrier after the initialization store and keep genuinely per-thread values in registers.
- **Global maxrregcount hits unrelated kernels** — `-maxrregcount` applies to every kernel in the translation unit, so kernels that were not under pressure start spilling and regress. Fix/check: use per-kernel `__launch_bounds__` or `__maxnreg__` instead of the global flag.
- **Lost ILP after unroll reduction** — lowering `#pragma unroll` to cut registers removes independent in-flight operations, so a compute-bound loop slows even with more resident warps. Fix/check: compare issue/stall metrics and restore unrolling where spilling was not the real limiter.

## References

- CUDA C++ Best Practices Guide §10.2.7.1 "Register Pressure" (definition and mitigation)
- CUDA C++ Programming Guide §10.38 "Launch Bounds" (syntax and semantics of `__launch_bounds__`)
- CUDA C++ Programming Guide §10.39 "Maximum Number of Registers per Thread" (`__maxnreg__` qualifier)
- CUDA C++ Programming Guide §8.2.3.1 "Occupancy Calculator" (occupancy calculation API)
- CUDA C++ Best Practices Guide §11.1 "Occupancy" (occupancy and performance)
