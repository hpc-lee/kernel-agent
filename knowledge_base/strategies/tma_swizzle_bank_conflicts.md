# tma_swizzle_bank_conflicts

## Overview
- Target architecture: sm_90+ (Hopper / H100 Tensor Memory Accelerator)
- Bottleneck type: shared memory bandwidth / latency (shared memory bank conflicts)

## Principle

The Hopper architecture (sm_90) introduces the **Tensor Memory Accelerator (TMA)**, a hardware
engine dedicated to asynchronous data transfer between global and shared memory. Besides bulk
async copies, TMA has a built-in **hardware-level address swizzle** that reorders addresses into
a bank-conflict-free shared memory layout while data is being copied from global memory.

TMA-supported swizzle modes:
- **128B swizzle**: interleaving at 128-byte granularity (matching 32 banks x 4 bytes)
- **64B swizzle**: interleaving at 64-byte granularity
- **32B swizzle**: interleaving at 32-byte granularity
- **Bulk (no swizzle)**: plain linear copy

Advantages of hardware swizzle:
- **Zero software overhead**: swizzling is done by the TMA hardware, not by thread instructions
- **Fully transparent**: configured through the TMA descriptor; loads and stores using the same
  descriptor are automatically symmetric
- **Combined with bulk copies**: loading and swizzle/permutation happen in one step

Source anchor: CUDA C++ Programming Guide §10.29.3 "TMA Swizzle". CUTLASS/CuTe implements the corresponding structure in `include/cute/swizzle.hpp`.

## Applicable Scenarios

- Target architecture is sm_90+ (H100 / H800 / H200)
- The kernel moves global<->shared data with TMA
- Shared memory accesses suffer bank conflicts and the access pattern fits a TMA swizzle mode
- Typical workloads: high-performance GEMM, convolution, attention kernels on Hopper

## Implementation Notes

1. **Confirm sm_90+**; older architectures do not support TMA
2. **Set the swizzle mode when encoding the TMA descriptor**:
   - Use `cuTensorMapEncodeTiled` with a `CUtensorMapSwizzle` value
     (`CU_TENSOR_MAP_SWIZZLE_NONE` / `_32B` / `_64B` / `_128B`), or the CuTe helpers
     `cute::SM90_TMA_LOAD` / `SM90_TMA_STORE`
   - The swizzle parameters are part of the tensor map
3. **Pick the swizzle granularity**:
   - 128B swizzle: for large contiguous accesses of 128+ bytes (the most common choice)
   - 64B / 32B: for finer-grained access patterns
4. **Symmetric load/store**: TMA loads and stores use the same swizzle configuration; data is
   stored normally in global memory and automatically swizzled in shared memory
5. **Combine with TMA multicast**: Hopper's TMA also supports multi-block multicast, which can be
   combined with swizzle

## Code Example

```cuda
// TMA swizzle example (CuTe / CUTLASS interfaces)
// On sm_90+, a TMA load automatically produces a bank-conflict-free shared memory layout

#include <cute/tensor.hpp>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90.hpp>

using namespace cute;

// Define the tensor shape and layout
// Suppose we load a 128x128 float tile into shared memory

void configure_tma_with_swizzle() {
    // Global tensor: row-major, no swizzle
    auto gA_shape = make_shape(128, 128);  // (M, K)
    auto gA_layout = make_layout(gA_shape, GenRowMajor{});

    // Shared memory tensor: 128B swizzle layout
    // The TMA hardware automatically writes the linear global data into shared
    // memory using the swizzle pattern
    auto sA_shape = make_shape(128, 128);
    auto swizzle = Swizzle<3, 3, 3>{};  // 128B swizzle (b=B3, m=M3, s=S3, 16B atom)
    auto sA_layout = composition(swizzle, make_layout(sA_shape, GenRowMajor{}));

    // Encode the TMA descriptor
    // The descriptor carries the swizzle information; the hardware applies it during the copy
    // ... (see cuTensorMapEncodeTiled in the host API)
    // cute::make_tma_tensor(tma_descriptor, gA_layout, sA_layout);
    // ... use CUTLASS's TMA wrappers in practice

    // When the TMA load completes, the data in shared memory is already swizzled
    // and bank-conflict-free; subsequent MMA / ldmatrix reads see no bank conflicts
}

// ========== Inline-PTX view (conceptual) ==========
// The swizzle is configured inside the tensor map via:
//
//   swizzle = { CU_TENSOR_MAP_SWIZZLE_NONE, 32B, 64B, 128B }
//
// When writing to shared memory, the hardware reorders addresses so that:
//   - data within the same 128B block is spread across different banks
//   - a regular warp access pattern (32 consecutive floats = 128 bytes) spreads
//     evenly over the 32 banks
//
// Reads use the same descriptor; TMA inverts the mapping automatically, and the
// data on the global side keeps its normal order
```

## Caveats

- **sm_90+ only**; sm_80 and below do not have this feature; compile with `-arch=sm_90`
- TMA swizzle applies **only on the TMA transfer path**; software that reads/writes shared
  memory directly is not swizzled automatically
- The swizzle mode must match the actual shared memory access pattern, otherwise it can
  introduce conflicts instead of removing them
- 128B / 64B / 32B swizzles are predefined modes; arbitrary custom swizzles are not supported
- A TMA copy is issued by a **single (elected) thread**, typically inside a producer warp; this
  differs from ordinary thread-level operations
- Best performance requires combining TMA with **clusters** and **TMA multicast**
- Debugging is hard; use the high-level CUTLASS / CuTe wrappers instead of handwritten PTX

## Runtime Pitfalls

- **Consumer reads ignore the swizzle** — indexing shared memory with plain row-major offsets after a swizzled TMA load reads permuted elements and silently computes wrong values. Fix/check: build the consumer tensor with the same `Swizzle<...>` composition (e.g., CuTe `make_tensor` over the swizzled layout) so `ldmatrix`/MMA addresses match the hardware mapping.
- **Load and store descriptors disagree** — a load encoded with 128B swizzle and a store encoded with `CU_TENSOR_MAP_SWIZZLE_NONE` write data back in the wrong order, corrupting global output with no CUDA error. Fix/check: encode both tensor maps from one swizzle configuration and assert their modes match.
- **Swizzle granularity exceeds the inner tile extent** — encoding a 128B swizzle for a tile whose innermost box dimension is narrower than the swizzle atom makes `cuTensorMapEncodeTiled` return an error; launching with the failed descriptor produces cudaErrorIllegalAddress (700). Fix/check: check the encoder return value and pick the swizzle mode the tile's inner byte extent can support.
- **Double swizzling** — a manual XOR/padding scheme layered on top of TMA swizzle, or `SWIZZLE_NONE` on a layout consumers assume is swizzled, leaves bank conflicts or permuted data; the kernel is either slow or silently wrong. Fix/check: keep one swizzle owner and confirm with NCU shared-memory bank-conflict metrics plus an element-wise comparison.
- **Every lane issues the same TMA copy** — issuing the transfer from all threads instead of one elected thread duplicates the copy and over-arrives the mbarrier, so consumers proceed on partially filled tiles or hang. Fix/check: issue from a single elected lane and initialize the barrier arrival count for exactly one transaction.
- **Running on pre-Hopper hardware** — the sm_90-only path produces cudaErrorNoKernelImageForDevice (209) or cudaErrorInvalidDeviceFunction (98) at launch when the loaded image lacks the device's architecture. Fix/check: provide a non-TMA fallback chosen by a runtime capability query.

## References

- NVIDIA H100 Whitepaper: "Tensor Memory Accelerator (TMA)"
- CUDA C++ Programming Guide §10.29.3 "TMA Swizzle"
- PTX ISA: `cp.async.bulk.tensor` / `cp.async.bulk` instructions
- CUTLASS 3.x: `include/cute/arch/copy_sm90.hpp` (TMA wrappers)
- CUTLASS documentation: "Hopper Architecture Tutorial"
