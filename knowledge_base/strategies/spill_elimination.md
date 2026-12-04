# spill_elimination

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: all
- Bottleneck type: register spilling / memory bandwidth / latency

## Principle

Register spilling occurs when the compiler, due to insufficient registers, places some
variables in local memory. Although local memory is called "local", it physically resides in
global memory (DRAM), with latency of hundreds of cycles and DRAM-limited bandwidth.

The CUDA C++ Programming Guide §8.3.2 "Device Memory Accesses" (Local Memory) lists the
variables the compiler tends to place in local memory:

> Automatic variables that the compiler is likely to place in local memory are:
> - Arrays for which it cannot determine that they are indexed with constant quantities,
> - Large structures or arrays that would consume too much register space,
> - Any variable if the kernel uses more registers than available (this is also known as register spilling).

The CUDA Best Practices Guide §10.2.7.1 also notes that register pressure causes spilling and
recommends `-maxrregcount` or `__launch_bounds__` to control register count. But limiting
registers can itself **increase** spilling — the key is to eliminate the root cause.

Detecting spilling:
- `nvcc -Xptxas=-v`: shows per-kernel register, shared memory, and local memory usage
  (non-zero local memory means spilling)
- NCU: `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum` /
  `l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum` metrics
- SASS analysis: look for `STL`/`LDL` instructions (store local / load local)

Strategies to eliminate spilling:
1. Reduce the number and size of variables (algorithm level)
2. Shorten variable lifetimes (scope optimization)
3. Replace large arrays with shared memory
4. Reduce loop unrolling (unrolling increases register demand)
5. Split into multiple kernels (each kernel needs fewer registers)
6. Use smaller data types (half instead of float, int instead of double, etc.)

## Applicable Scenarios

- `-Xptxas=-v` shows local memory usage > 0 (especially > 128 bytes/thread)
- NCU shows high local load/store traffic
- Kernel performance far below expectations while DRAM bandwidth utilization is high
- Code contains large arrays, large structs, or deeply unrolled loops
- Register usage at or above the architecture limit (255 registers per thread)

## Implementation Notes

1. **Detect spilling**:

   ```bash
   nvcc -Xptxas=-v -arch=sm_80 kernel.cu -o kernel
   # Output looks like:
   # ptxas info    : Compiling entry function '_Z10my_kernelPfS_i' for 'sm_80'
   # ptxas info    : Function properties for _Z10my_kernelPfS_i
   #     128 bytes stack frame, 128 bytes spill stores, 288 bytes spill loads
   # ptxas info    : Used 255 registers, 4 bytes smem, 392 bytes cmem[0]
   #                    ^^^ 255 is the ceiling, so spilling is certain
   #                     ^^^ stack frame = local memory size
   ```

2. **Find the spilled variables**:
   - Large arrays: the most common cause, especially with non-compile-time-constant indices
   - Large structs: same as above
   - Deep unrolling: unrolled loops have many independent temporaries
   - Complex expressions: the compiler needs many temporary registers

3. **Move arrays to shared memory**: if the array is shared within the block or can be
   processed in tiles, move it to shared memory.

4. **Scalarize small arrays**: if the array is small and indices are constant, expand it
   into scalar variables.

5. **Reduce the unroll factor**: `#pragma unroll 2` instead of `#pragma unroll` (full unroll).

6. **Split kernels**: split one large kernel into two smaller ones, each with lower register
   demand.

7. **Use `__launch_bounds__`**: guide the compiler's trade-off between registers and
   spilling, but note it may increase spilling.

## Code Example

```cuda
// Example 1: move a large array from local memory to shared memory
// Before: large array with dynamic indices; the compiler puts it in local memory
__global__ void local_array_kernel(float* out, const float* in, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // An array of 64 floats with dynamic indices -> local memory
    // Each thread uses 64 x 4 = 256 bytes of local memory
    float tmp[64];
    #pragma unroll
    for (int i = 0; i < 64; i++) {
        tmp[i] = in[idx + i * N];
    }

    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 64; i++) {
        sum += tmp[i] * tmp[i];
    }

    out[idx] = sqrtf(sum);
}

// After: if the data is shared within the block, use shared memory
// (note: this changes the data layout; only applies when the data is shareable)
__global__ void shared_array_kernel(float* out, const float* in, int N) {
    __shared__ float s_tmp[64];  // the whole block shares 64 floats

    int tid = threadIdx.x;
    if (tid < 64) {
        s_tmp[tid] = in[tid * N + blockIdx.x];  // one element loaded per thread
    }
    __syncthreads();

    // All threads read from shared memory (~20 cycles, far faster than local
    // memory's hundreds of cycles)
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 64; i++) {
        float v = s_tmp[i];
        sum += v * v;
    }

    out[blockIdx.x * blockDim.x + tid] = sqrtf(sum);
}

// Example 2: reduce loop unrolling to eliminate spilling
// Before: full unroll + many temporaries -> spilling
__global__ void fully_unrolled_kernel(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x * 16 + threadIdx.x;

    // Fully unrolled 16 times -> 16 independent temporaries -> high register pressure
    #pragma unroll 16
    for (int j = 0; j < 16; j++) {
        int idx = i + j * blockDim.x;
        if (idx < N) {
            float v = in[idx];
            // ... complex computation with many intermediate variables per iteration ...
            v = sinf(v) * cosf(v) + expf(-v);
            out[idx] = v;
        }
    }
}

// After: unroll 4 times -> lower register demand, spilling eliminated
__global__ void partially_unrolled_kernel(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x * 4 + threadIdx.x;

    #pragma unroll 4
    for (int j = 0; j < 4; j++) {
        int idx = i + j * blockDim.x;
        if (idx < N) {
            float v = in[idx];
            v = sinf(v) * cosf(v) + expf(-v);
            out[idx] = v;
        }
    }
}

// Example 3: split kernels to reduce per-kernel register demand
// Before: one kernel does everything, high register demand
__global__ void big_kernel(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        // Stage 1: many intermediate variables
        float a1, a2, a3, a4, a5, a6, a7, a8;
        // ... compute a1-a8 ...

        // Stage 2: more variables
        float b1, b2, b3, b4, b5, b6, b7, b8;
        // ... compute b1-b8 ...

        out[i] = a1 + b1;
    }
}

// After: split into two kernels, each with halved register demand
__global__ void kernel_stage1(float* tmp, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float a1, a2, a3, a4, a5, a6, a7, a8;
        // ... compute a1-a8 ...
        tmp[i] = a1;  // write back only the result needed by the next stage
    }
}

__global__ void kernel_stage2(float* out, const float* tmp, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float a1 = tmp[i];  // read the previous stage's result
        float b1, b2, b3, b4, b5, b6, b7, b8;
        // ... compute b1-b8 ...
        out[i] = a1 + b1;
    }
}
```

## Caveats

- The performance impact of register spilling can be very large (2x-10x slowdown), because
  local memory sits in DRAM with latency hundreds of times that of registers
- Limiting registers (`-maxrregcount`, `__launch_bounds__`) may increase spilling, since the
  compiler must do the same work with fewer registers
- Shared memory capacity is limited (tens to over two hundred KB per SM); you cannot move
  all local memory data to shared memory
- Shared memory has bank conflict issues; arrange the data layout carefully
- Splitting kernels increases global memory traffic (intermediate results written and read
  from global memory) and kernel launch overhead; weigh the trade-off
- If the spilled array is thread-private and heavily read/written, shared memory may not be a
  good choice (every thread would need its own copy)
- Since sm_5x, local memory accesses are always cached in L2 like global memory accesses, so
  access patterns with locality may perform better than pure DRAM access
- The best way to find spilled variables is to inspect the generated PTX or SASS code and
  look for loads/stores in the `local` space
- Sometimes increasing the register limit (relaxing `__launch_bounds__`) reduces spilling,
  because the compiler no longer needs to squeeze variables out

## Runtime Pitfalls

- **Thread-private array moved to shared memory** — converting `float tmp[64]` into `__shared__ s_tmp` gives every thread the same slots, so threads overwrite each other and results are wrong; dropping the `tid < N` guard also writes past the array and corrupts adjacent smem. Fix/check: only move genuinely block-shared data, and make the index mapping conflict-free before switching.
- **Barrier missing after the shared fill** — the `shared_array_kernel` pattern reads s_tmp from every thread right after `if (tid < 64) s_tmp[tid] = ...`, so without `__syncthreads()` readers consume uninitialized values. Fix/check: put a barrier between the fill and the block-wide read.
- **Cap increases spilling instead of removing it** — tightening `-maxrregcount` or `__launch_bounds__` to fix spilling forces the compiler to spill more, visible as growing spill stores/loads and stack frame in ptxas output plus higher local-memory traffic. Fix/check: compare stack frame and spill bytes at each register setting and relax the cap when they grow.
- **Unroll change leaves output uncovered** — changing the unroll factor also changes the per-thread element count; keeping the old grid formula or index scaling silently skips elements and leaves part of the output buffer unwritten. Fix/check: recompute grid as `(N + blockDim*C - 1)/(blockDim*C)` and verify output coverage.
- **Split kernels add DRAM traffic and latency** — writing intermediates to global memory and reading them back in a second kernel doubles traffic and adds launch latency, so a kernel that spilled less runs slower overall. Fix/check: compare DRAM throughput and total time against the single-kernel version before accepting the split.
- **Residual spills hidden by the ptxas summary** — reducing unroll can remove the reported spill while a dynamically indexed array still forces a stack frame, leaving LDL/STL instructions in SASS. Fix/check: inspect the SASS for LDL/STL rather than trusting only the ptxas spill line.

## References

- CUDA C++ Programming Guide §8.3.2 "Device Memory Accesses" (Local Memory: usage scenarios
  and performance characteristics)
- CUDA C++ Best Practices Guide §10.2.7.1 "Register Pressure" (register pressure and spilling)
- CUDA C++ Best Practices Guide §10.2.4 "Local Memory" (local memory performance impact)
- CUDA C++ Programming Guide §10.38 "Launch Bounds" (`__launch_bounds__` and register control)
- CUDA C++ Programming Guide §10.39 "Maximum Number of Registers per Thread" (`__maxnreg__` qualifier)
