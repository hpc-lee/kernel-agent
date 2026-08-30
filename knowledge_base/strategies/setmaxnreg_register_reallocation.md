# setmaxnreg_register_reallocation

## Overview
- Target architecture: sm_90a+ (H100/H200/B100/B200)
- Bottleneck type: occupancy / register resources (warp specialization scenarios)
- Expected gain: high (up to 1.5x-2x in warp-specialized producer/consumer designs)

## Principle

In a traditional CUDA kernel, all warps in a CTA have the same per-thread register count
(statically determined at compile time). But in warp specialization (producer/consumer
patterns), different warpgroups have completely different roles: the producer warpgroup only
loads data (needing few registers), while the consumer warpgroup does the compute (needing
many registers for accumulators). Static uniform allocation wastes resources.

The `setmaxnreg` PTX instruction, introduced with sm_90a, supports dynamically adjusting the
per-thread register count of each warpgroup at runtime. The CTA maintains a shared register pool:
- `setmaxnreg.dec.sync.aligned.u32 N`: the current warpgroup releases surplus registers to the
  CTA pool, lowering its per-thread maximum register count to N
- `setmaxnreg.inc.sync.aligned.u32 N`: the current warpgroup requests more registers from the
  CTA pool, raising the count to N; it blocks until enough registers are available

This way the producer can run with very few registers (e.g., 64) and hand most of the register
space to the consumer (e.g., 192 or 256), substantially increasing the consumer's accumulator/
data tile size without reducing occupancy.

## Applicable Scenarios

- Warp specialization patterns (clear producer/consumer warpgroup division of labor)
- The consumer side needs many registers (e.g., wgmma accumulation in GEMM, large-tile convolution)
- Target architecture is H100 (sm_90a) or newer (B100/B200, sm_100a)
- Static register allocation leaves the consumer short of registers or wastes registers on the producer

## Implementation Notes

1. Confirm the target architecture is sm_90a+ (`setmaxnreg` was introduced in PTX ISA 8.0)
2. The kernel must be launched with a valid maximum per-thread register count via a compile-time
   option or performance-tuning directive (e.g., `-maxrregcount=255`)
3. The producer warpgroup executes `setmaxnreg.dec` first to release registers
4. The consumer warpgroup executes `setmaxnreg.inc` to request more registers (blocks until available)
5. All warps within a warpgroup must execute the same `setmaxnreg` instruction (enforced by the
   `.aligned` qualifier)
6. After executing a `setmaxnreg` instruction, the warpgroup must synchronize explicitly before
   executing the next `setmaxnreg`
7. The `imm-reg-count` operand must be in the range 24-256 and must be a multiple of 8
8. The contents of registers obtained by `.inc` are undefined; they must be initialized before use

## Code Example

```cuda
// Producer and consumer dynamically adjust registers in a warp-specialized kernel
// Compile with: -arch=sm_90a and -maxrregcount=255

__global__ void specialized_kernel(...) {
    // warpgroup 0: producer — only loads data, needs few registers
    if (threadIdx.x < blockDim.x / 2) {
        // Release registers: from 255 down to 64
        asm volatile("setmaxnreg.dec.sync.aligned.u32 64;");

        // Producer loop: load data into shared memory
        while (...) {
            // Pseudo-code; use __pipeline_memcpy_async or cp.async in practice
            cp.async_load_to_shared();
            // ...
        }
    }
    // warpgroup 1: consumer — compute-intensive, needs many registers
    else {
        // Request more registers: raise from the initial value to 192
        // Blocks until the CTA register pool has enough space
        asm volatile("setmaxnreg.inc.sync.aligned.u32 192;");

        // Consumer loop: use the larger register file for wgmma and other compute
        float acc[48];  // many more accumulators thanks to the extra registers
        #pragma unroll
        for (int i = 0; i < 48; i++) acc[i] = 0.0f;

        while (...) {
            // wgmma / mma compute...
            compute_with_large_accumulators(acc);
        }
    }
}
```

## Caveats

- Supported only on sm_90a, sm_100a, sm_101a, sm_120a, etc.; not supported on sm_80/86/90
- For `.dec`, the current register count must be >= imm-reg-count; for `.inc`, it must be
  <= imm-reg-count; otherwise the behavior is undefined
- In conditionally executed code, `setmaxnreg` may only be used when all threads in the
  warpgroup are known to evaluate the condition identically
- `.inc` is a blocking operation; if the producer does not release registers in time, the
  consumer waits — design the release/request ordering accordingly
- The contents of newly acquired registers are undefined; initialize them explicitly before use
- Must be combined with `-maxrregcount` or `__launch_bounds__` to specify a valid initial
  maximum register count
- Prefer using it through libraries such as CUTLASS / cuBLAS; hand-written usage is complex
  and error-prone

## References

- PTX ISA §9.7.19.5 "Miscellaneous Instructions: setmaxnreg"
- CUDA C++ Programming Guide §20.8.4 "Features Accelerating Specialized Computations"
  (Hopper dynamic reassignment of register capacity)
- PTX ISA 8.0 Release Notes: adds support for the setmaxnreg instruction
