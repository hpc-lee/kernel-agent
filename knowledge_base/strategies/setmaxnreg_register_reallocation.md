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
// Warp-specialized register reallocation (requires sm_90a, PTX ISA 8.0+).
// Compile with: nvcc -arch=sm_90a -O3
// __launch_bounds__(384, 1) caps the initial allocation at 65536/384 = 168
// registers/thread (multiple-of-8 rounding), so the producer's .dec and the
// consumers' .inc targets are both legal relative to the starting count.
#include <cuda_runtime.h>

constexpr int kThreads   = 384;   // 3 warpgroups: 1 producer + 2 consumers
constexpr int kTile      = 2048;  // floats staged in shared memory
constexpr int kProducers = 128;   // threads in the producer warpgroup

__global__ void __launch_bounds__(kThreads, 1)
specialized_reduce(const float* __restrict__ in,
                   float* __restrict__ out,
                   int n)
{
    __shared__ float smem[kTile];
    const int tid = threadIdx.x;

    if (tid < kProducers) {
        // Producer warpgroup: give back registers, keep 40 per thread.
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        for (int i = tid; i < kTile; i += kProducers) {
            const int g = blockIdx.x * kTile + i;
            smem[i] = (g < n) ? in[g] : 0.0f;
        }
    } else {
        // Consumer warpgroups: raise to 232 registers per thread. This blocks
        // until the producer's released registers reach the CTA pool.
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    }

    __syncthreads();  // producer's shared-memory stores are now visible

    if (tid >= kProducers) {
        // Registers obtained via .inc have undefined contents: initialize.
        float acc = 0.0f;
        const int c = tid - kProducers;                  // 0..255
        for (int i = c; i < kTile; i += kThreads - kProducers)
            acc += smem[i];
        for (int off = 16; off > 0; off >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        if ((c & 31) == 0)  // one partial sum per consumer warp
            out[blockIdx.x * ((kThreads - kProducers) / 32) + c / 32] = acc;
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
