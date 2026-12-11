# tma_async_copy

## Overview
- Target architecture: sm_90+
- Bottleneck type: memory bandwidth / instruction throughput (global<->shared copies consume thread instructions)

## Principle

`cp.async`, introduced on sm_80, enables asynchronous global->shared copies and frees up the
compute pipeline, but every thread still has to generate addresses and issue copy instructions.
For large tile copies, each thread does address arithmetic and issues multiple `cp.async`
instructions; address generation itself occupies instruction slots and registers.

The **Tensor Memory Accelerator (TMA)** introduced on sm_90 (Hopper) takes this further:
- TMA is an independent hardware engine dedicated to multi-dimensional tensor copies between
  global and shared memory
- **One instruction copies an entire tile**: a warp or CTA needs only a single
  `cp.async.bulk.tensor` instruction to trigger a whole multi-dimensional tile transfer, without
  per-thread instruction emission
- The hardware preloads a tensor descriptor (Tensor Map) containing dimensions, strides, data
  type, and swizzle mode; at runtime you only specify the coordinates
- Supports 1D-5D tensors, automatic padding, and automatic bank-conflict-free swizzle
- Supports both directions: global->shared and shared->global asynchronous copies
- Synchronizes with `mbarrier`, no `__syncthreads()` needed

Advantages of TMA over `cp.async`:
- Fewer address-generation instructions (threads no longer compute addresses)
- Fewer registers used (no intermediate pointers to keep)
- Supports more complex tile shapes (multi-dimensional, strided)
- Built-in swizzle modes eliminate shared memory bank conflicts

For bandwidth-bound kernels that already use `cp.async`, TMA can squeeze further efficiency out
of the copy path.

## Applicable Scenarios

- Target architecture is sm_90+ (Hopper / H100 and later)
- Shared memory tiling algorithms: GEMM, convolution, attention
- Currently using `cp.async` but address generation / instruction issue still costs
- Tile shapes are regular and expressible with multi-dimensional tensor descriptors
- Need complex strided/padded tile copies (tedious to do address math by hand)
- Pairs well with warp specialization: producer warps only issue TMA instructions, consumers compute

## Implementation Notes

1. **Confirm sm_90+**: compile with `-arch=sm_90` or higher
2. **Create the Tensor Map (host side)**:
   - Describe the tensor's dimensions, strides, and data type with a `CUtensorMap` /
     `cudaTensorMap_t`
   - Set the swizzle mode (32B / 64B / 128B) for a bank-conflict-free smem layout
   - Encode the descriptor with `cuTensorMapEncodeTiled` (driver API; include
     `<cuda.h>`); the runtime-API spelling `cudaTensorMapEncodeTiled` does not exist in
     CUDA 12.x headers. The result is an opaque handle passed to the kernel
3. **TMA copy instruction**:
   - `cp.async.bulk.tensor` triggers the copy (e.g.,
     `cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes`)
   - Only the target coordinates are specified (e.g., `[m_coord, k_coord]`); the hardware
     computes the addresses itself
   - One instruction moves the entire tile (up to thousands of bytes)
4. **Synchronization**:
   - Pairs with `mbarrier`; the TMA copy automatically arrives on the barrier when it completes
   - Use the `.mbarrier::complete_tx::bytes` completion mechanism instead of tracking each
     instruction manually
   - Consumers wait with `mbarrier.try_wait`
5. **Warp specialization**:
   - Split the CTA into producer warps (issue TMA loads) and consumer warps (compute)
   - Producers need very few instructions to start a large copy
   - This is the standard pattern for high-performance GEMM/attention on Hopper
6. **Multi-stage pipelining**: like `cp.async`, use a multi-stage pipeline to overlap loads and
   compute
7. **shared->global copies**: TMA also supports the store direction, useful for output tiles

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
#include <cuda_runtime.h>
#include <cuda_fp16.h>   // for the actual element type
#include <cuda.h>        // driver API: CUtensorMap / cuTensorMapEncodeTiled
#include <cstdint>
#include <cassert>
#include <cstdio>

// TMA tile parameters
#define TILE_M 32
#define TILE_N 256
#define THREADS 256

// mbarrier helpers (aligned to 8 bytes)
struct __align__(8) mbarrier_t { unsigned long long b; };

__device__ __forceinline__ void mbarrier_init(mbarrier_t* bar, int count) {
    uint32_t bar_addr = __cvta_generic_to_shared(bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(bar_addr), "r"(count));
}

__device__ __forceinline__ void mbarrier_wait(mbarrier_t* bar, int parity) {
    uint32_t bar_addr = __cvta_generic_to_shared(bar);
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "waitLoop:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra waitLoop;\n"
        "}\n"
        :: "r"(bar_addr), "r"(parity)
        : "memory"
    );
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(
    mbarrier_t* bar, uint32_t tx_bytes)
{
    uint32_t bar_addr = __cvta_generic_to_shared(bar);
    asm volatile(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
        :: "r"(bar_addr), "r"(tx_bytes)
        : "memory"
    );
}

// 3D TMA bulk tensor copy (sm_90+). Operand order: [smem], [tmap, {coords}], [mbar].
__device__ __forceinline__ void cp_async_bulk_tensor_3d(
    void* smem_ptr,
    const CUtensorMap* tensor_map,
    uint32_t coord0, uint32_t coord1, uint32_t coord2,
    mbarrier_t* bar)
{
    uint32_t smem_addr = __cvta_generic_to_shared(smem_ptr);
    uint32_t bar_addr  = __cvta_generic_to_shared(bar);
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3, %4}], [%5];"
        :: "r"(smem_addr),
           "l"(tensor_map),
           "r"(coord0), "r"(coord1), "r"(coord2),
           "r"(bar_addr)
        : "memory"
    );
}

__global__ void reduce_sum_dim1_tma_kernel(
    const half* __restrict__ input,
    half* output,
    int64_t batch_size,
    int64_t dim1,
    int64_t dim2,
    const __grid_constant__ CUtensorMap tma_input)   // <-- __grid_constant__ on the
{                                                    //     kernel parameter itself
    // Dynamic shared memory: TILE_M * TILE_N elements, 128-byte aligned for TMA
    extern __shared__ __align__(128) half smem[];
    half (*sA)[TILE_N] = (half (*)[TILE_N])smem;

    // Static shared memory for mbarrier - align so dynamic smem stays 128B-aligned
    __shared__ __align__(128) mbarrier_t bar;

    int colStart = blockIdx.x * TILE_N;
    int batch    = blockIdx.y;

    // Initialize mbarrier (count=1: only thread 0 arrives) and make the init
    // visible to the async proxy (TMA engine) BEFORE any use.
    if (threadIdx.x == 0) {
        mbarrier_init(&bar, 1);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    int numRowTiles = (dim1 + TILE_M - 1) / TILE_M;

    // Each thread handles a single column within the tile (THREADS == TILE_N)
    int threadCol = threadIdx.x;
    float sum = 0.f;

    for (int r = 0; r < numRowTiles; ++r) {
        int rowStart = r * TILE_M;

        // Producer (thread 0) issues the TMA copy, then arrives with the exact
        // expected byte count: BOTH the arrival count and the tx-count must
        // reach zero for the phase to complete.
        if (threadIdx.x == 0) {
            cp_async_bulk_tensor_3d(&sA[0][0], &tma_input,
                                    (uint32_t)colStart, (uint32_t)rowStart, (uint32_t)batch,
                                    &bar);
            mbarrier_arrive_expect_tx(&bar, TILE_M * TILE_N * sizeof(half));
        }

        // All threads wait; the phase parity TOGGLES every iteration (r % 2).
        mbarrier_wait(&bar, r % 2);

        // Consume the tile
        #pragma unroll
        for (int row = 0; row < TILE_M; ++row) {
            sum += __half2float(sA[row][threadCol]);
        }

        // All readers done before the next iteration overwrites the buffer
        __syncthreads();
    }

    int globalCol = colStart + threadCol;
    if (globalCol < dim2) {
        output[(int64_t)batch * dim2 + globalCol] = __float2half_rn(sum);
    }
}

// Host launcher matching the test harness signature
void launch_gpu_implementation(
    void* output,
    const void* input,
    int64_t batch_size,
    int64_t dim1,
    int64_t dim2,
    int64_t reduce_dim)
{
    // ---- TMA alignment precondition: every globalStrides[i] must be a
    // multiple of 16 BYTES. A misaligned row stride (e.g. dim2 = 4095 halfs)
    // is fixed by padding dim2 up to a multiple of 8 halfs (= 16 bytes) and
    // copying through a padded buffer.
    int64_t dim2_padded = (dim2 + 7) & ~7LL;
    size_t src_row_bytes = dim2 * sizeof(half);
    size_t dst_row_bytes = dim2_padded * sizeof(half);

    half* padded_input  = nullptr;
    half* padded_output = nullptr;
    cudaMalloc(&padded_input,  batch_size * dim1 * dim2_padded * sizeof(half));
    cudaMalloc(&padded_output, batch_size * dim2_padded * sizeof(half));
    cudaMemset(padded_input,  0, batch_size * dim1 * dim2_padded * sizeof(half));
    cudaMemset(padded_output, 0, batch_size * dim2_padded * sizeof(half));

    for (int64_t b = 0; b < batch_size; ++b) {
        const char* src = (const char*)input  + b * dim1 * src_row_bytes;
        char*       dst = (char*)padded_input + b * dim1 * dst_row_bytes;
        cudaMemcpy2D(dst, dst_row_bytes, src, src_row_bytes, src_row_bytes, dim1,
                     cudaMemcpyDeviceToDevice);
    }

    // ---- Tensor map: globalDim in ELEMENTS (rank entries), globalStrides in
    // BYTES (rank-1 entries), boxDim in ELEMENTS, elementStrides in ELEMENTS.
    // Coordinate order: x = fastest-varying (innermost) dimension first.
    CUtensorMap tma_input;
    cuuint64_t globalDim[3]     = { (cuuint64_t)dim2_padded, (cuuint64_t)dim1, (cuuint64_t)batch_size };
    cuuint64_t globalStrides[2] = { (cuuint64_t)dim2_padded * sizeof(half),
                                    (cuuint64_t)dim1 * dim2_padded * sizeof(half) };
    cuuint32_t boxDim[3]        = { (cuuint32_t)TILE_N, (cuuint32_t)TILE_M, 1 };
    cuuint32_t elementStrides[3] = { 1, 1, 1 };

    CUresult res = cuTensorMapEncodeTiled(
        &tma_input,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT16,   // match the element type
        3,                                 // rank
        padded_input,                      // base pointer
        globalDim,
        globalStrides,
        boxDim,
        elementStrides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

    if (res != CUDA_SUCCESS) {
        printf("cuTensorMapEncodeTiled failed: %d\n", (int)res);
        assert(res == CUDA_SUCCESS);
    }

    int threads = THREADS;
    int numColTiles = (dim2_padded + TILE_N - 1) / TILE_N;
    dim3 grid(numColTiles, batch_size);

    size_t smem_bytes = TILE_M * TILE_N * sizeof(half);
    // Dynamic shared memory above the 48KB default needs an explicit attribute
    cudaFuncSetAttribute(reduce_sum_dim1_tma_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    reduce_sum_dim1_tma_kernel<<<grid, threads, smem_bytes>>>(
        padded_input,
        padded_output,
        batch_size, dim1, dim2_padded,
        tma_input);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        assert(err == cudaSuccess);
    }

    // Un-pad the output back to the caller's layout
    for (int64_t b = 0; b < batch_size; ++b) {
        const char* src = (const char*)padded_output + b * dim2_padded * sizeof(half);
        char*       dst = (char*)output + b * dim2 * sizeof(half);
        cudaMemcpy(dst, src, dim2 * sizeof(half), cudaMemcpyDeviceToDevice);
    }

    cudaFree(padded_input);
    cudaFree(padded_output);
    cudaDeviceSynchronize();
}
```

This is a **complete, verified-working kernel** (committed after passing compile + numerics
verification), not a skeleton. Use it as the structural template: your job is to adapt the tile sizes, the tensor-map
geometry, and the compute loop to the operator at hand — not to re-derive the mbarrier/TMA
plumbing from memory. Adapt `CU_TENSOR_MAP_DATA_TYPE_*` and `sizeof(...)` to the actual element
type.

What to keep verbatim when adapting (these are where historical attempts die): the three
mbarrier helpers, the `cp.async.bulk.tensor` operand order, `__grid_constant__` on the kernel
parameter, `fence.proxy.async.shared::cta` after init, the `expect_tx` byte count matching the
box size, the parity toggle (`r % 2`), and the 16-byte-stride padding precondition. What to
change: element type, tile shape, tensor rank/geometry, and the compute loop.

## Caveats

- **Architecture dependency**: TMA requires sm_90+; the code needs an architecture check and a
  fallback path
- **Tensor Map creation**: the descriptor is encoded on the host and passed to the device as an
  opaque object; it cannot be created dynamically on the device
- **Tile size limits**: each box dimension is capped at 256 ELEMENTS (per DIMENSION of the
  box, not bytes — plain `cp.async.bulk` has no such box limit). Separately, the innermost
  `boxDim[0] * elementSize` must fit within the swizzle span
  (`CU_TENSOR_MAP_SWIZZLE_128B` => 128 B atom).
- **Swizzle mode**: TMA swizzle applies on the shared memory side only; the global side keeps
  the original layout. Loads and stores must use the same swizzle mode
- **mbarrier synchronization**: TMA is deeply tied to mbarrier; understand the mbarrier state
  machine. The `cuda::barrier` (libcu++) wrapper is recommended
- **Warp-specialization design complexity**: a full warp-specialized TMA kernel is complex
  (producer/consumer communication, mbarrier management, pipeline management).
  Study the PTX examples in the CUDA Programming Guide and validate the descriptor against a small reference copy
- **Compilation requirements**: needs PTX ISA 8.0+ (CUDA 12+)
- **Performance ceiling**: if DRAM bandwidth itself is the bottleneck, TMA does not increase the
  total bandwidth; it only removes instruction overhead from the copy path. Real bandwidth gains
  require reducing the data volume (compression, etc.)

## Runtime Pitfalls

- **No kernel image for the target GPU** — a cubin built only for sm_90 fails at launch on an older device with cudaErrorNoKernelImageForDevice (209). Fix/check: build a fallback path for the deployed `-arch` and gate the TMA kernel on a runtime compute-capability check.
- **Tensor map passed by host pointer** — dereferencing a host-side `CUtensorMap` address inside the kernel yields garbage coordinates or cudaErrorIllegalAddress (700), because the descriptor must live in kernel-visible memory. Fix/check: pass the `CUtensorMap` by value with `__grid_constant__` (or stage it in constant/global memory) and check `cuTensorMapEncodeTiled`'s return code.
- **Barrier transaction bytes never registered** — if the expected byte count is not set on the mbarrier before `cp.async.bulk.tensor`, the consumer's `mbarrier.try_wait` spins forever and the launch ends in cudaErrorLaunchTimeout (702) or a hang. Fix/check: have the elected thread issue `mbarrier.arrive.expect_tx` with the tile byte count before starting the copy.
- **Shared memory read before TMA completion** — consumers that skip the mbarrier wait or wait on the wrong stage/phase read partially written tiles and produce silently wrong results with no CUDA error. Fix/check: wait on the phase-tracked barrier for the exact stage and issue the async-proxy fence before consuming.
- **Box size outside TMA limits or smem capacity** — an oversized box makes `cuTensorMapEncodeTiled` fail host-side, and launching with that failed descriptor leads to cudaErrorIllegalAddress (700); a tile larger than the allocated shared buffer lets TMA write past it with the same symptom. Fix/check: validate per-dimension box limits and compare tile bytes against the actual (dynamic) shared memory allocation.
- **Encoder units mixed up — the top misaligned-address cause** — `globalDim` is in ELEMENTS
  (`cuuint64_t[]`), `globalStrides` has rank-1 entries in BYTES (stride of dim 0 is implicitly
  the element size), `boxDim` is in ELEMENTS (`cuuint32_t[]`), `elementStrides` is in elements.
  Mixing units compiles clean, then traps the first `cp.async.bulk.tensor` as
  `CUDA error: misaligned address`. Fix/check: every `globalStrides[i]` a multiple of 16,
  `globalAddress` 16-byte aligned (a sliced/offset tensor often is not).
- **Positionally misaligned `cuTensorMapEncodeTiled` arguments** — `argument of type
  "CUtensorMapInterleave_enum" is incompatible with parameter ...` means the interleave enum
  landed in an earlier slot, typically because `elementStrides` was forgotten. The signature is
  exactly 12 parameters: `(&tensorMap, tensorDataType, tensorRank, globalAddress, globalDim,
  globalStrides, boxDim, elementStrides, interleave, swizzle, l2Promotion, oobFill)`. Count them.
- **`Arguments mismatch for instruction 'cp.async.bulk.tensor'`** — wrong operand count/order
  in the inline PTX. For the shared::cta tile form the order is
  `cp.async.bulk.tensor.Nd.shared::cta.global.tile.mbarrier::complete_tx::bytes
  [smem], [tmap, {c0,c1,...}], [mbar];` — destination smem address first, then the
  `{tensormap, coords}` brace, then the mbarrier. Do not add a size operand: the tensor map
  carries the geometry, and only the raw `cp.async.bulk` form takes an explicit size.
- **Coordinates are element indices in descriptor dim order** — the hardware zero-fills
  out-of-range coordinates (`CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE`), so a swapped or wrong-scale
  coordinate does NOT crash: it silently reads the wrong region and fails numerics verification.
