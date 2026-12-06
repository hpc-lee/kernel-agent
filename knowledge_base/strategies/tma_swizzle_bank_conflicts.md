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

## Applicable Scenarios

- Target architecture is sm_90+ (H100 / H800 / H200)
- The kernel moves global<->shared data with TMA
- Shared memory accesses suffer bank conflicts and the access pattern fits a TMA swizzle mode
- Typical workloads: high-performance GEMM, convolution, attention kernels on Hopper

## Implementation Notes

1. **Confirm sm_90+**; older architectures do not support TMA
2. **Set the swizzle mode when encoding the TMA descriptor**:
   - Use `cuTensorMapEncodeTiled` with a `CUtensorMapSwizzle` value
     (`CU_TENSOR_MAP_SWIZZLE_NONE` / `_32B` / `_64B` / `_128B`), then issue
     `cp.async.bulk.tensor` from one elected thread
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
// Pure-CUDA TMA swizzle example (driver API + inline PTX, sm_90+).
// The swizzle lives in the tensor map; the TMA engine applies it during the copy.

#include <cuda.h>
#include <cstdint>

// ---------- Host: encode a 128B-swizzled 2D tensor map ----------
// Row-major fp32 [rows][cols]; one box is 8 rows x 32 floats (128 B inner).
CUtensorMap make_swizzled_map(void* gmem, uint64_t rows, uint64_t cols) {
    CUtensorMap map{};
    cuuint64_t gdim[2]    = {cols, rows};            // innermost dimension first
    cuuint64_t gstride[1] = {cols * sizeof(float)};  // bytes, dimension 1
    cuuint32_t box[2]     = {32, 8};                 // 32 floats = 128 B
    cuuint32_t estride[2] = {1, 1};
    CUresult r = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, gmem, gdim, gstride,
        box, estride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,                  // the hardware swizzle mode
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    // check r == CUDA_SUCCESS before launching
    (void)r;
    return map;
}

// ---------- Device: mbarrier + 2D bulk tensor copy ----------
__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(smem_addr(bar)), "r"(count));
}

__device__ __forceinline__ void mbarrier_expect_tx(uint64_t* bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_addr(bar)), "r"(bytes));
}

__device__ __forceinline__ void mbarrier_wait(uint64_t* bar, uint32_t phase) {
    asm volatile(
        "{ .reg .pred p; WAIT: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; "
        "@!p bra WAIT; }" :: "r"(smem_addr(bar)), "r"(phase));
}

__device__ __forceinline__ void tma_load_2d(void* smem, const void* map,
                                            int x, int y, uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(smem_addr(smem)), "l"(map), "r"(x), "r"(y),
           "r"(smem_addr(bar))
        : "memory");
}

// ---------- Kernel skeleton ----------
__global__ void tma_swizzle_load(const __grid_constant__ CUtensorMap map,
                                 float* out, int rows, int cols) {
    __shared__ alignas(128) float tile[8][32];
    __shared__ uint64_t bar;

    if (threadIdx.x == 0) {
        mbarrier_init(&bar, 1);              // one transaction
        mbarrier_expect_tx(&bar, sizeof(tile));
        tma_load_2d(tile, &map, 0, 0, &bar); // x = inner coordinate, y = outer
    }
    __syncthreads();
    mbarrier_wait(&bar, 0);                  // phase 0 for the first use

    // The hardware wrote the tile in 128B-swizzled order. Element (r, c) is
    // NOT at &tile[r][c]; consumers must use the matching swizzle address
    // mapping (or ldmatrix/MMA instructions that understand the layout).
    // Plain row-major indexing reads permuted elements and silently computes
    // wrong values.
    (void)out; (void)rows; (void)cols;
}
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
- Debugging is hard; keep the tensor-map encoder and the PTX copy helper in one place, and check
  the encoder return value

## Runtime Pitfalls

- **Consumer reads ignore the swizzle** — indexing shared memory with plain row-major offsets after a swizzled TMA load reads permuted elements and silently computes wrong values. Fix/check: build the consumer address mapping with the same swizzle composition so `ldmatrix`/MMA addresses match the hardware mapping.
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
- Source anchor: CUDA C++ Programming Guide §10.29.3 "TMA Swizzle". CUTLASS/CuTe implements the corresponding structure in `include/cute/swizzle.hpp`.
