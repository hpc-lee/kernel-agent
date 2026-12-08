# tensor_core_utilization

## Overview
- Target architecture: sm_70+ (Volta and later all have Tensor Cores)
- Applicable SM: all
- Bottleneck type: compute throughput (FMA/arithmetic-instruction-bound, Tensor Cores underused)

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
   - Library level: a production GEMM/convolution library (usually better tuned than a first-cut hand-written kernel)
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

## Runtime Pitfalls

- **Misaligned load_matrix_sync** — mptr must be 32-byte aligned and ldm a multiple of 16 bytes; a shared tile with the wrong base alignment or an odd leading dimension raises cudaErrorMisalignedAddress (716) at the next sync (sticky). Fix/check: `__align__(32)` the shared tile and pad ldm to a 16-byte multiple.
- **Partial tiles read past the buffer** — tiles whose M/N/K are not multiples of the fragment shape make `load_matrix_sync` read beyond the shared or global tile, returning garbage or raising cudaErrorIllegalAddress (700). Fix/check: pad shared tiles to fragment multiples and zero the padding.
- **Warp-divergent WMMA call** — `load_matrix_sync`, `mma_sync`, and `store_matrix_sync` are warp-wide; calling them after an early return or inside a data-dependent branch leaves part of the warp inactive and the result is undefined (garbage or hang). Fix/check: keep the warp converged and use predicated stores instead of returns.
- **Layout mismatch** — loading col-major B data into a row_major fragment computes the transpose of the intended product; the kernel runs clean and only the numerical comparison fails. Fix/check: verify one 16x16 tile against a scalar reference and match the fragment layout to the stored layout.
- **Shared accumulator overwritten without a barrier** — storing the fragment into sC while another warp still loads sA/sB, or reusing the tile in the next K step without a barrier, produces intermittent wrong results. Fix/check: `__syncthreads()` between the load, mma, and store phases, or double-buffer.
- **Single-pass TF32 fails an fp32 tolerance** — on an fp32 task, converting operands to TF32 and issuing one MMA per product keeps only a 10-bit mantissa; over a long K the accumulated error exceeds a 1e-2 allclose tolerance and the numerical comparison fails deterministically (same maxdiff every run). Fix/check: an fp32 operator needs the three-MMA big/small split (see combinations/ampere_3xtf32_gemm.md), and that costs 3x the MMA count - estimate whether it still beats the current fp32 kernel before choosing this technique; when the harness dtype is fp16/bf16 this pitfall does not apply. Measured on 001_Square_matrix_multiplication (fp32, N=2048, A40, run l1-30step-1206): three single-pass TF32 candidates (steps 5, 10, 12) each failed numerics with the identical maxdiff 0.0724 against rtol=atol=1e-2; the two repairs that kept tensor cores via the 3xTF32 split ran 0.59x and 0.94x of the fp32 tiled kernel they replaced, and the third repair dropped tensor cores altogether (0.91x). None was committed. The split must use TF32, never FP16/BF16: TF32 keeps fp32's 8-bit exponent, so 3xTF32 is scale-invariant, while an FP16 hi/lo split has a 5-bit exponent and is wrong outside roughly [1e-6, 6.5e4]. Measured on the same operator (run l1-30step-1206-v2, step 3): an FP16 hi/lo three-MMA kernel passed the driver's two input distributions and was committed at 1.71x, but returned inf for inputs scaled by 1e5, 2.8% relative error at 1e-6, and all zeros at 1e-9; a 3xTF32 kernel held ~2e-5 relative error across that whole range.
- **FP32 inputs never reach the tensor core** — leaving operands as float without TF32 conversion keeps the inner loop on CUDA cores, so the kernel runs but the tensor-pipe cycle metric stays near zero. Fix/check: convert to TF32/FP16/BF16 fragments and confirm the tensor-pipe activity metric moves.

## References

- CUDA C++ Programming Guide §10.24 "Warp Matrix Functions"
  (`nvcuda::wmma` namespace, fragment types, load/store/mma_sync interfaces)
- PTX ISA §9.7.14 "Warp Level Matrix Multiply-Accumulate Instructions"
  (`wmma.mma.sync`, `mma.sync` instruction semantics and shape matrices)
- NVIDIA Developer Blog: "Mixed-Precision Programming with CUDA" (Tensor Core precision advice)
- CUTLASS: `include/cute/arch/mma_sm80.hpp`, `include/cute/arch/mma_sm90.hpp`
  (CuTe wrappers for each Tensor Core generation)
