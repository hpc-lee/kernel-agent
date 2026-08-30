# tensor_core_utilization

## Overview
- Target architecture: sm_70+ (Volta and later all have Tensor Cores)
- Bottleneck type: compute throughput (FMA/arithmetic-instruction-bound, Tensor Cores underused)
- Expected gain: high (4x-16x for FP16/BF16 GEMM-like kernels, depending on precision and architecture)

## Principle

GPU Tensor Cores are dedicated hardware matrix multiply-accumulate (MMA) units that complete far
more floating-point operations per cycle than ordinary CUDA cores. On the A100 (sm_80), for
example, each SM has 4 third-generation Tensor Cores; per clock the SM executes 1024 FP16 FMAs
(2048 FLOP) on the Tensor Cores, while the CUDA cores deliver only 64 FMAs per clock.

When the inner loop is written as scalar FMAs, the compiler can only schedule it onto the CUDA
cores and the Tensor Cores sit idle. After restructuring the inner computation as a dense matrix
multiply (GEMM form) and expressing it with `nvcuda::wmma` or the `mma.sync` PTX instruction,
the compiler/hardware dispatches the computation to the Tensor Cores, and throughput can jump
by an order of magnitude.

Tensor Cores work at warp granularity: 32 threads jointly hold the fragments of matrices A, B,
and C, and a single `wmma.mma.sync` instruction performs one warp-level MMA: C += A x B.

## Applicable Scenarios

- Inner computations expressible as matrix multiply (GEMM, convolution via im2col, attention's
  QK^T / PV products)
- Compute-bound kernels where NCU shows `sm__pipe_tensor_op_hmma_cycles_active` near 0 while
  `smsp__inst_executed_pipe_fma.sum` is high
- Data that naturally has matrix/tensor structure and can be tiled into 16x16x16 (or larger)
  MMA tiles
- Tensor-Core-friendly precisions: FP16, BF16, TF32, FP8, INT8

## Implementation Notes

1. Identify matrixizable inner loops: replace the `for k: C[i][j] += A[i][k] * B[k][j]` pattern
   entirely with MMA
2. Choose the API level:
   - High level: `nvcuda::wmma` (built into CUDA C++, type-safe, portable across architectures)
   - Low level: PTX `mma.sync` / `wmma.mma.sync` (fine control of fragment layout)
   - Library level: CUTLASS / CuTe (production-grade GEMM/convolution implementations)
3. Choose the MMA shape:
   - FP16/BF16: m16n16k16 (warp level) or m64nNk16 (wgmma level, sm_90a+)
   - TF32: m16n16k8
   - INT8: m16n8k32
4. Use `wmma::load_matrix_sync` / `wmma::store_matrix_sync` to move data between shared memory
   and fragments; the layout (row_major / col_major) must match what the PTX instruction expects
5. Add shared memory tiling and double buffering in the outer loops so MMA computation overlaps
   with global memory loads

## Code Example

```cuda
#include <mma.h>
using namespace nvcuda;

// Warp-level 16x16x16 FP16 MMA; each warp computes a 16x16 C tile
__device__ void warp_gemm_16x16x16_f16(
    half* __restrict__ sA,   // 16x16, shared memory
    half* __restrict__ sB,   // 16x16, shared memory
    float* __restrict__ sC   // 16x16, shared memory (accumulator in float)
) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;

    wmma::fill_fragment(c_frag, 0.0f);

    wmma::load_matrix_sync(a_frag, sA, 16);
    wmma::load_matrix_sync(b_frag, sB, 16);

    // C = A * B + C  (one wmma.mma.sync instruction)
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

    wmma::store_matrix_sync(sC, c_frag, 16, wmma::mem_row_major);
}
```

## Caveats

- The MMA shape must exactly match a supported combination (m/n/k must be specific multiples);
  pad when it does not
- The accumulator precision is usually higher than the inputs (e.g., FP16 inputs -> FP32
  accumulation) to avoid precision loss
- The register layout of `wmma` fragments is opaque; never assume which lane holds which element
- FP32 data does not use the Tensor Core by default; explicitly convert to TF32 (sm_80+) or
  FP16/BF16
- Tensor Core throughput is strongly precision-dependent: FP8 > FP16/BF16 > TF32 > FP64; choose
  per the application's precision requirements
- `load_matrix_sync` / `store_matrix_sync` require the memory pointer `mptr` to be 256-bit
  (32-byte) aligned and the leading dimension `ldm` to be a multiple of 16 bytes; pair this
  with the `wmma::row_major` / `wmma::col_major` layouts

## References

- CUDA C++ Programming Guide §10.24 "Warp Matrix Functions"
  (`nvcuda::wmma` namespace, fragment types, load/store/mma_sync interfaces)
- PTX ISA §9.7.14 "Warp Level Matrix Multiply-Accumulate Instructions"
  (`wmma.mma.sync`, `mma.sync` instruction semantics and shape matrices)
- NVIDIA Developer Blog: "Mixed-Precision Programming with CUDA" (Tensor Core precision advice)
- CUTLASS: `include/cute/arch/mma_sm80.hpp`, `include/cute/arch/mma_sm90.hpp`
  (CuTe wrappers for each Tensor Core generation)
