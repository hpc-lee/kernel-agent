# setmaxnreg_register_reallocation

## Overview
- Target architecture: sm_90a, sm_100a, sm_101a, sm_103a, sm_120a (Hopper and Blackwell a-variants)
- Bottleneck type: occupancy / register resources (warp specialization scenarios)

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
- Target architecture is sm_90a / sm_100a / sm_101a / sm_103a / sm_120a
- Static register allocation leaves the consumer short of registers or wastes registers on the producer

## Implementation Notes

1. Confirm the target architecture is sm_90a+ (`setmaxnreg` was introduced in PTX ISA 8.0)
2. The kernel must be launched with a valid maximum per-thread register count via a compile-time
   option or performance-tuning directive (e.g., `-maxrregcount=255`)
3. The producer warpgroup executes `setmaxnreg.dec` first to release registers
4. The consumer warpgroup may execute `setmaxnreg.inc` to request more registers (blocks until
   available); with `__launch_bounds__(THREADS, 1)` the consumer already holds the max budget,
   so omitting `.inc` is legal and simpler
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
        float acc[48];   // many more accumulators thanks to the extra registers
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

- Supported only on sm_90a, sm_100a, sm_101a, sm_103a, sm_120a, etc.; not supported on sm_80/86/90
- For `.dec`, the current register count must be >= imm-reg-count; for `.inc`, it must be
  <= imm-reg-count; otherwise the behavior is undefined
- In conditionally executed code, `setmaxnreg` may only be used when all threads in the
  warpgroup are known to evaluate the condition identically
- `.inc` is a blocking operation; if the producer does not release registers in time, the
  consumer waits — design the release/request ordering accordingly
- The contents of newly acquired registers are undefined; initialize them explicitly before use
- Must be combined with `-maxrregcount` or `__launch_bounds__` to specify a valid initial
  maximum register count
- Hand-written usage is complex; isolate it behind a small helper and verify the resulting register counts with `cuobjdump --dump-resource-usage`.
  and error-prone
- From a committed kernel (12.21x, 001_Square_matrix_multiplication fp32 V6): `.dec` goes at
  the TOP of the producer branch — releasing registers FIRST is what funds the consumer. The
  symmetric `.inc` is optional: with `__launch_bounds__(THREADS, 1)` the consumer already holds
  the max budget, and `.inc` BLOCKS until the producer's release lands, so omitting it is both
  legal and simpler. Compile with `-gencode=arch=compute_90a,code=sm_90a` — plain `sm_90`
  rejects `setmaxnreg` at ptxas.

## Runtime Pitfalls

- **Consumer blocks forever on .inc** — if the producer warpgroup never executes `setmaxnreg.dec` (early return, wrong branch, missing release), the consumer's `.inc` waits for registers that never free and the kernel hangs, surfacing as cudaErrorLaunchTimeout (702) on GPUs with a watchdog. Fix/check: guarantee every producer warpgroup reaches `.dec` and that inc <= the released amount.
- **Divergent setmaxnreg inside a warpgroup** — executing the instruction under a condition that is not uniform across the warpgroup violates the `.aligned`/`.sync` contract and leaves register state undefined, showing up as garbage output or cudaErrorIllegalAddress (700). Fix/check: guard at warpgroup granularity (threadIdx range), never inside a data-dependent branch.
- **Uninitialized registers from .inc** — code assumes registers acquired by `.inc` are zero or retain prior values, but their contents are undefined, so accumulators start from garbage and emit NaN or wrong results. Fix/check: explicitly initialize every accumulator and temporary after the `.inc`.
- **Missing initial register ceiling** — without `-maxrregcount` or `__launch_bounds__` establishing the kernel's per-thread maximum, an `.inc` request above the initial allocation cannot be satisfied and behavior is undefined (hang or corrupted registers). Fix/check: compile with an explicit max register count and keep inc values within it.
- **Instruction unsupported on the target** — `setmaxnreg` exists only on sm_90a and newer `-a` targets, so building for sm_90/sm_80 fails in ptxas and a binary carrying only the `-a` image fails to launch on other devices. Fix/check: build with `-arch=sm_90a`, ship a fallback path, and verify the device compute capability at runtime.
- **Back-to-back setmaxnreg without a warpgroup sync** — issuing a second `setmaxnreg` before the warpgroup synchronizes after the first is undefined and can yield wrong register counts, corrupting live values. Fix/check: place a warpgroup barrier between consecutive `setmaxnreg` operations.

## References

- PTX ISA §9.7.19.5 "Miscellaneous Instructions: setmaxnreg"
- CUDA C++ Programming Guide §20.8.4 "Features Accelerating Specialized Computations"
  (Hopper dynamic reassignment of register capacity)
- PTX ISA 8.0 Release Notes: adds support for the setmaxnreg instruction
- Source anchor: PTX ISA §9.7.19.5 "Miscellaneous Instructions: setmaxnreg". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/arch/reg_reconfig.h`.
