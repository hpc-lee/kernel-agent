# tma_swizzle_bank_conflicts

## Overview
- Target architecture: sm_90+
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

### CuTe mapping
The call sequence is the same on every architecture; only the atom and the load primitive change. Read the row that matches the compile target - this section is not tied to one GPU.

| Target | Constructible atom (tf32 / fp16) | Load |
| --- | --- | --- |
| sm_80 / sm_86 / sm_89 | SM80_16x8x8_F32TF32TF32F32_TN / SM80_16x8x16_F32F16F16F32_TN | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread, then wait for the pipeline's remaining stages |
| sm_90a | SM90_64x128x8_F32TF32TF32_SS_TN{} / SM90_64x128x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>{} | SM90_TMA_LOAD{} — bulk tensor load with a per-stage mbarrier |
| sm_100a (CUTLASS 3.8+) | SM100_MMA_TF32_SS<float, float, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} / SM100_MMA_F16BF16_SS<half_t, half_t, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} | SM100_TMA_2SM_LOAD |
| sm_120 (CUTLASS 4.x) | SM120_16x8x32_TN<float_e2m1_t, float_e2m1_t, float>{} | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread |

- On a target without TMA, the cp.async row is the load path; do not emulate TMA with inline PTX.
- On every row: build the TiledMMA from the atom, form per-thread shared-memory views (partition_A / partition_B), size the register accumulator with partition_C, then issue the multiply-accumulate through CuTe's gemm.
- If the target has no tensor-core path at all, keep the scalar/vectorized form described above; do not force an atom onto it.
- Scope: this is the CuTe variant; the PTX description above remains authoritative for instruction semantics - do not mix the two.

## Code Example

```cuda
// TMA swizzle via CuTe: on sm_90+ the TMA load itself writes a bank-conflict-free
// shared-memory layout, so no manual padding is needed.
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>
#include <cute/arch/copy_sm90_tma.hpp>

using namespace cute;

void configure_tma_with_swizzle() {
  // Global tensor: row-major, unswizzled.
  auto gA_shape  = make_shape(128, 128);            // (M, K)
  auto gA_layout = make_layout(gA_shape, GenRowMajor{});
  auto gA        = make_tensor(make_gmem_ptr((half_t*)nullptr), gA_layout);

  // Shared-memory tensor: 128-byte swizzle.
  // Swizzle<B,M,S> encodes 2^B banks x 2^M-byte atom x 2^S-atom period:
  //   <1,4,3> = 32B (SW32), <2,4,3> = 64B (SW64), <3,4,3> = 128B (SW128)
  //   <3,4,3> matches CU_TENSOR_MAP_SWIZZLE_128B.
  auto sA_shape  = make_shape(128, 128);
  auto swizzle   = Swizzle<3, 4, 3>{};
  auto sA_layout = composition(swizzle, make_layout(sA_shape, GenRowMajor{}));

  // The TMA copy object carries the swizzle mode; the hardware applies it during
  // the copy, so the data lands in shared memory already swizzled and conflict-free.
  // to_CUtensorMapSwizzle() is what maps Swizzle<3,4,3> to CU_TENSOR_MAP_SWIZZLE_128B
  // when the descriptor is encoded on the host.
  auto tma_copy = make_tma_copy(SM90_TMA_LOAD{}, gA, sA_layout);
  (void)tma_copy;
}
```

Consumer side: a swizzled tile is addressed with the XOR mapping
`physical = logical ^ (((logical >> 7) & 0x7) << 4)` for 128-byte swizzle — the swizzle
permutes 16-byte atoms within each 128-byte row group, so the layout stays dense (no
padding) while any 16-byte-aligned read is bank-conflict-free.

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
