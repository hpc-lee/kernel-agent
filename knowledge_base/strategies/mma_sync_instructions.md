# mma_sync_instructions

## Overview
- Target architecture: all
- Bottleneck type: compute throughput (Tensor Core operations need fine-grained control to maximize utilization)

## Principle

`mma.sync` is a warp-level matrix multiply-accumulate instruction at the PTX level, lower-level and more flexible than the CUDA C++ `wmma` API.
One `mma.sync` instruction is executed cooperatively by the 32 threads of a warp and performs one C += A × B matrix operation;
the results are written directly into the threads' registers (i.e., fragments).

Differences between `wmma.mma.sync` (the PTX instruction behind the WMMA API) and `mma.sync`:
- `wmma.mma.sync` uses fixed shapes such as 16x16x16, with operands organized as vector registers
- `mma.sync` supports finer-grained shapes (e.g., m8n8k4, m16n8k8, m16n8k16), with more flexible
  fragment layouts usable for non-square tiles or non-standard data layouts

The `mma.sync` fragment layout is architecture-dependent: which matrix elements each lane holds is
determined by the hardware, and the programmer must load the data into registers according to the
specified layout. This leaves room for optimization (e.g., eliminating shared memory bank conflicts,
custom swizzle layouts) but also increases complexity.

Typical supported shapes and precisions (sm_80+):
- F16: m16n8k16, m16n8k8, m8n8k4
- BF16: m16n8k16, m16n8k8
- TF32: m16n8k8
- FP8 (sm_89+): m16n8k32 (e4m3/e5m2, f32 accumulator); m16n8k16 with f16 accumulator (PTX ISA 8.7+)
- INT8: m16n8k32, m16n8k16
- FP64: m8n8k4

## Applicable Scenarios

- Need finer control than `nvcuda::wmma` (custom fragment layouts, non-standard shapes)
- Optimize the shared memory → register data movement (eliminate bank conflicts, custom swizzle)
- Build non-square MMA tiles (e.g., m16n8 shapes to fit a specific warp tiling)
- Hand-written high-performance GEMM / convolution kernels chasing maximum performance
- Need precisions that the wmma API does not cover directly, such as FP8 (sm_89+) or INT8

## Implementation Notes

1. Choose the shape and precision:
   - Maximum throughput: prefer shapes with large K (e.g., m16n8k16 with FP16)
   - Small-tile scenarios: m8n8k4 or m16n8k8
2. Understand the fragment layout:
   - The A/B/D matrices of `mma.sync` are each composed of several `.v4.f16` (or other type) vector registers
   - The element positions held by each lane are defined by the "Matrix Fragments" tables in the PTX ISA
   - Registers must be filled exactly per the layout, or the results are wrong
3. Data load path:
   - shared memory → registers: use vector load instructions to load per the fragment layout
   - The shared memory layout (swizzle / padding) can be customized to eliminate bank conflicts
4. Correspondence with the WMMA API:
   - A 16x16x16 MMA = 2 × m16n8k16 (concatenated along N) + data rearrangement
   - `mma.sync` is lower-level and suitable for building custom TiledMMA
5. Compilation requirements:
   - PTX inline assembly must be wrapped in `asm volatile`
   - The target architecture must reach the required version (m8n8k4 from sm_70; more from sm_80+ / sm_89+)
6. Warp synchronization: `mma.sync` is a warp-collective instruction; all participating threads must
   arrive together, which is normally implied by the warp-synchronous execution model

### CuTe mapping
The call sequence is the same on every architecture; only the atom and the load primitive change. Read the row that matches the compile target - this section is not tied to one GPU.

| Target | Constructible atom (tf32 / fp16) | Load |
| --- | --- | --- |
| sm_80 / sm_86 / sm_89 | SM80_16x8x8_F32TF32TF32F32_TN / SM80_16x8x16_F32F16F16F32_TN | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread, then wait for the pipeline's remaining stages |
| sm_90a | SM90_64x128x8_F32TF32TF32_SS_TN{} / SM90_64x128x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>{} | SM90_TMA_LOAD{} — bulk tensor load with a per-stage mbarrier |
| sm_100a (CUTLASS 3.8+) | SM100_MMA_TF32_SS<float, float, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} / SM100_MMA_F16BF16_SS<half_t, half_t, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} | SM100_TMA_2SM_LOAD |
| sm_120 (CUTLASS 4.x) | SM120_16x8x32_TN<float_e2m1_t, float_e2m1_t, float>{} | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread |

- On every row: build the TiledMMA from the atom, form per-thread shared-memory views (partition_A / partition_B), size the register accumulator with partition_C, then issue the multiply-accumulate through CuTe's gemm.
- If the target has no tensor-core path at all, keep the scalar/vectorized form described above; do not force an atom onto it.
- Scope: this is the CuTe variant; the PTX description above remains authoritative for instruction semantics - do not mix the two.

## Code Example

```cuda
// mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
// One warp computes a 16x8 tile: D(16x8) += A(16x16) * B(16x8).
// A: row-major M x K (K contiguous); B: N x K K-major, B[n * K + k];
// D: row-major M x N. Compile with -arch=sm_80 (m16n8k16 f16 needs sm_80+).
#include <cuda_fp16.h>

__device__ __forceinline__ uint32_t pack_half2(half lo, half hi) {
    return static_cast<uint32_t>(__half_as_ushort(lo))
         | (static_cast<uint32_t>(__half_as_ushort(hi)) << 16);
}

// Launch with blockDim.x = 32 and gridDim.x = (M / 16) * (N / 8).
__global__ void mma_m16n8k16(const half* __restrict__ A,
                             const half* __restrict__ B,
                             float* __restrict__ D,
                             int M, int N, int K) {
    const int tiles_n = N / 8;
    const int m0 = (blockIdx.x / tiles_n) * 16;
    const int n0 = (blockIdx.x % tiles_n) * 8;

    const int lane  = threadIdx.x & 31;
    const int group = lane >> 2; // 0..7: row inside the 16-row tile
    const int tig   = lane & 3;  // 0..3: column pair inside the 8-column tile

    float d[4] = {0.f, 0.f, 0.f, 0.f};

    for (int k0 = 0; k0 < K; k0 += 16) {
        // A fragment: rows group and group+8, columns 2*tig, 2*tig+1 and +8.
        const half* a0 = A + (m0 + group) * K + k0 + 2 * tig;
        const half* a1 = a0 + 8 * K;
        uint32_t a[4];
        a[0] = pack_half2(a0[0], a0[1]);
        a[1] = pack_half2(a1[0], a1[1]);
        a[2] = pack_half2(a0[8], a0[9]);
        a[3] = pack_half2(a1[8], a1[9]);

        // B fragment, column n0+group: rows 2*tig, 2*tig+1 and +8.
        const half* b0 = B + (n0 + group) * K + k0 + 2 * tig;
        uint32_t b[2];
        b[0] = pack_half2(b0[0], b0[1]);
        b[1] = pack_half2(b0[8], b0[9]);

        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]));
    }

    // C fragment: row group (d[0], d[1]) and row group+8 (d[2], d[3]).
    float* d0 = D + (m0 + group) * N + n0 + 2 * tig;
    float* d1 = d0 + 8 * N;
    d0[0] = d[0]; d0[1] = d[1];
    d1[0] = d[2]; d1[1] = d[3];
}
```

## Caveats

- **The fragment layout must be exactly right**: which elements each lane holds is defined by the
  hardware; a wrong order produces completely wrong results. Consult the "Matrix Fragments" tables
  in the PTX ISA for the specific shape
- `mma.sync` is a warp-collective operation; all 32 threads must execute it together, with no branch divergence
- **Target architecture must match**: m8n8k4 is supported from sm_70; m16n8k8 (and INT8 m8n8k16) from sm_75;
  m16n8k16, BF16, TF32, INT8 m16n8k32, and FP64 m8n8k4 from sm_80; FP8 (e4m3/e5m2) from sm_89;
  the newer e3m2/e2m3/e2m1 formats require sm_120a
- With inline PTX, register allocation must be managed manually; mind the input/output constraints (`+f` / `+r` etc.)
- The row/col-major layout of the A/B matrices must match the instruction suffix (`.row.col` etc.)
- Prefer a tested tile abstraction to generate `mma.sync` code, avoiding the
  error-prone hand-written fragment layouts

## Runtime Pitfalls

- **TF32 `mma.sync` on an fp32 task** — `mma.sync...f32.tf32.tf32.f32` rounds each operand to a 10-bit mantissa (`cvt.rna.tf32.f32`); one such MMA per product is not fp32-accurate and fails a 1e-2 allclose check on long-K GEMM deterministically. Fix/check: use the hi/lo split with three MMAs (lo*hi, hi*lo, hi*hi) into the same fp32 accumulator, and budget for 3x the MMA count; this does not apply when the harness dtype is fp16/bf16. Measured on 001_Square_matrix_multiplication (fp32, N=2048, A40, run l1-30step-1206): three single-pass TF32 candidates (steps 5, 10, 12) each failed numerics with the identical maxdiff 0.0724 against rtol=atol=1e-2; the two repairs that kept tensor cores via the 3xTF32 split ran 0.59x and 0.94x of the fp32 tiled kernel they replaced, and the third repair dropped tensor cores altogether (0.91x). None was committed. The split must use TF32, never FP16/BF16: TF32 keeps fp32's 8-bit exponent, so 3xTF32 is scale-invariant, while an FP16 hi/lo split has a 5-bit exponent and is wrong outside roughly [1e-6, 6.5e4]. Measured on the same operator (run l1-30step-1206-v2, step 3): an FP16 hi/lo three-MMA kernel passed the driver's two input distributions and was committed at 1.71x, but returned inf for inputs scaled by 1e5, 2.8% relative error at 1e-6, and all zeros at 1e-9; a 3xTF32 kernel held ~2e-5 relative error across that whole range.
- **Fragment layout mismatch** — Loading A, B, or D elements in an order that does not match the PTX fragment table for the chosen shape produces completely wrong products with no error; the kernel runs and returns garbage. Fix/check: validate one warp tile against a small reference GEMM, or generate the layout with a tested tile abstraction.
- **Divergent `mma.sync`** — Placing the instruction under a lane-varying condition, inside a thread-varying loop, or in a partially populated warp violates the warp-collective contract and yields undefined results or a hang. Fix/check: ensure all 32 lanes reach every `mma.sync` and launch with blockDim a multiple of 32.
- **Misaligned 32-bit fragment loads** — The half2 load pattern reinterprets a `half*` shared address as `uint32_t`; an odd half offset makes the address only 2-byte aligned and the load raises cudaErrorMisalignedAddress (716). Fix/check: align the tile base to 4 or 16 bytes and keep fragment strides even in halves.
- **Shape not available on the target** — Emitting `m16n8k16` or FP8 `m16n8k32` PTX for a device below the required sm version fails at assembly, and a fatbin without a matching image fails to launch on that device (cudaErrorInvalidDeviceFunction (98) for function-pointer launches). Fix/check: guard with `__CUDA_ARCH__` and ship a fallback kernel for older architectures.
- **Partial-warp launch** — A block size that is not a multiple of 32 leaves the last warp with fewer active lanes, so the collective `mma.sync` executes with an incomplete warp and undefined fragment data. Fix/check: round blockDim.x up to a multiple of 32 and mask the tail work instead of shrinking the warp.
- **Out-of-bounds edge fragments** — When K or the tile dimension is not a multiple of the instruction shape, the final fragment load reads past the shared tile or global buffer, returning garbage or raising cudaErrorIllegalAddress (700). Fix/check: zero-pad the tile to the shape multiple or predicate the fragment load.
