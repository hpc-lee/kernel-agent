# mma_sync_instructions

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: sm_70+ (`mma.sync` m8n8k4; sm_75+ adds m16n8k8; sm_80+ supports the richer shape and precision set)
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

## Code Example

```cuda
// mma.sync m16n8k16.f16.f16.f32 inline PTX example
// One warp computes 16x8 D += A * B, where A:16x16, B:16x8, D:16x8
// A matrix: row-major, 16 rows × 16 columns
// B matrix: row-major, 16 rows × 8 columns
// D matrix: row-major, 16 rows × 8 columns

__device__ void mma_sync_m16n8k16_f16(
    const half* __restrict__ smem_A,   // 16x16
    const half* __restrict__ smem_B,   // 16x8
    float* __restrict__ smem_D         // 16x8
) {
    // Fragment register declaration (m16n8k16.f16.f16.f32)
    // A: 4 x .f16x2 registers per lane (8 half elements, 16 bytes per lane)
    // B: 2 x .f16x2 registers per lane (4 half elements, 8 bytes per lane)
    // D: 4 x .f32     registers per lane (16 bytes per lane)
    uint32_t a[4];    // A matrix fragment
    uint32_t b[2];    // B matrix fragment
    uint32_t d[4];    // D (accumulator) matrix fragment

    int lane = threadIdx.x % 32;

    // Load the A fragment (sketch: read from shared memory per the m16n8k16 A
    // fragment layout)
    // The real load must follow the lane → element mapping in the fragment table
    // exactly; simplified here for illustration
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        a[i] = *reinterpret_cast<const uint32_t*>(
            smem_A + (lane % 8) * 16 + (lane / 8) * 4 + i * 2  // sketch address
        );
    }

    // Load the B fragment
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        b[i] = *reinterpret_cast<const uint32_t*>(
            smem_B + (lane % 8) * 8 + (lane / 8) * 4 + i * 2   // sketch address
        );
    }

    // Initialize D = 0
    #pragma unroll
    for (int i = 0; i < 4; i++) d[i] = 0;

    // Execute mma.sync: D += A * B
    // Instruction format: mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 d, a, b, c;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1])
    );

    // Write the D fragment back to shared memory (sketch)
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        *reinterpret_cast<float*>(
            smem_D + (lane % 8) * 8 + (lane / 8) * 4 + i  // sketch address
        ) = reinterpret_cast<float*>(d)[i];
    }
}

// A more practical approach: let the CuTe TiledMMA manage fragment layouts
// automatically
// CUTLASS CuTe example (conceptual):
// using TiledMMA = decltype(make_tiled_mma(
//     SM80_16x8x16_F16F16F32F32_TT{},
//     Layout<_2, _2>{},   // 2x2 MMA per warp -> 32x16 output
//     Layout<_1, _1>{}
// ));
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
- Prefer the CUTLASS / CuTe TiledMMA wrapper to generate `mma.sync` code,
  avoiding the error-prone hand-written fragment layouts

## Runtime Pitfalls

- **Fragment layout mismatch** — Loading A, B, or D elements in an order that does not match the PTX fragment table for the chosen shape produces completely wrong products with no error; the kernel runs and returns garbage. Fix/check: validate one warp tile against a small reference GEMM, or let a CuTe TiledMMA generate the layout.
- **Divergent `mma.sync`** — Placing the instruction under a lane-varying condition, inside a thread-varying loop, or in a partially populated warp violates the warp-collective contract and yields undefined results or a hang. Fix/check: ensure all 32 lanes reach every `mma.sync` and launch with blockDim a multiple of 32.
- **Misaligned 32-bit fragment loads** — The half2 load pattern reinterprets a `half*` shared address as `uint32_t`; an odd half offset makes the address only 2-byte aligned and the load raises cudaErrorMisalignedAddress (716). Fix/check: align the tile base to 4 or 16 bytes and keep fragment strides even in halves.
- **Shape not available on the target** — Emitting `m16n8k16` or FP8 `m16n8k32` PTX for a device below the required sm version fails at assembly, and a fatbin without a matching image fails to launch on that device (cudaErrorInvalidDeviceFunction (98) for function-pointer launches). Fix/check: guard with `__CUDA_ARCH__` and ship a fallback kernel for older architectures.
- **Partial-warp launch** — A block size that is not a multiple of 32 leaves the last warp with fewer active lanes, so the collective `mma.sync` executes with an incomplete warp and undefined fragment data. Fix/check: round blockDim.x up to a multiple of 32 and mask the tail work instead of shrinking the warp.
- **Out-of-bounds edge fragments** — When K or the tile dimension is not a multiple of the instruction shape, the final fragment load reads past the shared tile or global buffer, returning garbage or raising cudaErrorIllegalAddress (700). Fix/check: zero-pad the tile to the shape multiple or predicate the fragment load.

## References

- PTX ISA §9.7.14 "Warp Level Matrix Multiply-Accumulate Instructions"
  (`mma.sync` / `wmma.mma.sync` instruction syntax, shape tables, fragment layout tables)
- PTX ISA §9.7.14.5 "Matrix multiply-accumulate operation using mma instruction"
  (detailed description of each shape from `mma.sync.aligned.m8n8k4` to `m16n8k16`)
- CUDA C++ Programming Guide §10.24 "Warp Matrix Functions"
  (the high-level WMMA API, useful for cross-referencing with `mma.sync`)
- CUTLASS: `include/cute/arch/mma_sm80.hpp`
  (CuTe wrappers and tile configurations for sm_80 `mma.sync`)
