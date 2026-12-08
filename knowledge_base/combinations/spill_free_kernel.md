# spill_free_kernel

## Overview
- Members (in application order): register_pressure_reduction -> spill_elimination -> launch_bounds_tuning
- Target architecture: all
- Applicable SM: all
- Bottleneck type: local memory spill (the register allocator spills live values to local memory, adding latency and traffic to the hot loop)

## Principle
A spill is a register-allocation failure: at some point in the kernel more values are live at
once than the per-thread register budget allows, so ptxas writes the excess to local memory
(which is backed by device memory and cached in L1). `ptxas -v` reports it as a non-zero stack
frame and `local_load`/`local_store`; in NCU the spill shows up as local-memory traffic and
long-scoreboard stalls, not as a global-memory bottleneck.

The recipe attacks the cause in order. `register_pressure_reduction` first shrinks the live
set: recompute cheap values instead of keeping them, narrow 64-bit indices to 32-bit where
the problem size allows, hoist only the invariants that are actually reused, and shorten the
distance between a load and its last use. `spill_elimination` then removes the specific object
that spilled: a local array indexed by a runtime value is the classic case, because the
compiler must place it in local memory; replace it with a compile-time-sized, fully unrolled
fragment (or with shared memory when the array is genuinely shared). `launch_bounds_tuning`
finally makes the budget explicit: `__launch_bounds__(threads, minBlocksPerSM)` tells ptxas how
many registers per thread it may use, so it stops spilling for a residency target the kernel
does not need. Set the bound from the occupancy you actually want, not from the maximum; an
over-aggressive bound creates spills instead of removing them.

Verify after each step: `ptxas -v` must show 0 bytes stack frame, and the NCU
`memory_l2_theoretical_sectors_global` / `local_load` counters must fall. If the stack frame
is still non-zero, the spilled object is still live across the loop; that is a source-level
problem, not a flag problem.

## Applicable Scenarios
- `ptxas -v` reports a non-zero stack frame or `spill stores/loads`
- NCU shows local-memory traffic or long-scoreboard stalls in a kernel with no obvious global
  memory bottleneck
- a per-thread local array or accumulator window is indexed by a runtime value
- register pressure limits occupancy, but reducing the block size alone does not remove the
  spill

## Code Example
```cuda
// Before: a runtime-indexed local array forces the window into local memory,
// and the 64-bit index keeps extra registers live.
__global__ void spilled_window(float* out, const float* in, int n, int shift) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float win[16];                       // runtime index -> local memory
    #pragma unroll
    for (int k = 0; k < 16; ++k) win[k] = in[(i + k) % n];
    out[i] = win[(i >> shift) & 15];    // dynamic index into win
}

// After: the window is a compile-time fragment, the dynamic index selects
// with a bounded unrolled tree, and __launch_bounds__ sets the budget.
__global__ void __launch_bounds__(256, 4)
spill_free_window(float* out, const float* in, int n, int shift) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float win[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) win[k] = in[(i + k) % n];

    const int sel = (i >> shift) & 15;
    float v = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) v = (k == sel) ? win[k] : v;
    out[i] = v;
}
// Check: nvcc -Xptxas -v must report 0 bytes stack frame for the second kernel.
```

## References
- Member strategy docs: strategies/register_pressure_reduction.md, strategies/spill_elimination.md, strategies/launch_bounds_tuning.md
- CUDA C++ Programming Guide §10.38 "Launch Bounds" (`__launch_bounds__`, `maxrregcount`)
- CUDA C++ Best Practices Guide §12.2 "Register Pressure" (live ranges and spills)
- NVIDIA Nsight Compute: `launch__registers_per_thread`, `memory_l1tex__t_sectors_pipe_lsu_mem_local_op_ld`
