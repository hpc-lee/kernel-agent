# tensor_core_precision_tuning

## Overview
- Target architecture: sm_70+ (Tensor Core precision support expands across architectures; sm_80+ has the richest set)
- Applicable SM: all
- Bottleneck type: compute throughput (Tensor Core utilization is directly affected by the precision choice; lower precision gives higher throughput)

## Principle

Tensor Core peak throughput is directly tied to the input precision: the lower the precision, the
more multiply-accumulates can be completed per cycle. Low-precision data uses fewer bits, so the
hardware can pack more multiplier arrays into the same die area and power budget, and the same
register/storage bandwidth can hold more elements.

Taking the H100 (sm_90, 4th-generation Tensor Core) as an example, per-SM Tensor Core throughput
at the boost clock (1.98 GHz, dense, per NVIDIA's datasheet) is roughly:
- FP8 (e4m3/e5m2): ~1979 TFLOPS (~7570 FLOP/SM/cycle, about 30x FP32)
- FP16 / BF16: ~989 TFLOPS (~3790 FLOP/SM/cycle, about 15x FP32)
- TF32: ~495 TFLOPS (~1890 FLOP/SM/cycle, about 7.5x FP32, precision close to FP32)
- FP64: 34 TFLOPS (~128 FLOP/SM/cycle, half of FP32)
- INT8: ~3958 TOPS (8-bit integer, per NVIDIA's datasheet)
- FP32 (CUDA cores, for comparison): 67 TFLOPS (256 FLOP/SM/cycle)

Key features:
- **TF32** (sm_80+): inputs are FP32; the Tensor Core internally truncates them to the 19-bit
  TF32 format (8-bit exponent + 10-bit mantissa + sign) for the multiply, accumulating in FP32.
  Precision is close to FP32, throughput is half of FP16
- **FP8** (sm_89+ / sm_90+): two formats -- E4M3 (4-bit exponent + 3-bit mantissa, good for
  forward pass) and E5M2 (5-bit exponent + 2-bit mantissa, good for gradients, wider dynamic range)
- **Sparse Tensor Core** (sm_80+): exploits 2:4 structured sparsity to double the theoretical
  throughput
- **Mixed precision**: low-precision inputs with a high-precision accumulator (e.g., FP16 inputs
  -> FP32 accumulation) to balance speed and accuracy

## Applicable Scenarios

- Deep learning training / inference (some precision tolerance, but peak throughput is the goal)
- The kernel currently uses FP32 or FP64, but the workload tolerates lower precision
- NCU shows low `sm__pipe_tensor_op_hmma_cycles_active`; you want to raise Tensor Core utilization
- Signal processing, graphics rendering, and scientific computing parts that can accept reduced
  numerical precision
- Scenarios that need a precision/performance trade-off

## Implementation Notes

1. **Assess the precision requirement**:
   - Training: BF16 or FP16 with FP32 accumulation is usually sufficient (AMP = Automatic
     Mixed Precision)
   - Inference: INT8 or FP8 is usually sufficient
   - Scientific computing: TF32 can serve as a drop-in replacement for FP32 (small precision loss)
2. **Choose the precision combination**:
   - Highest performance: FP8 (sm_89+) -> INT8 -> FP16 -> BF16 -> TF32 -> FP64
   - Balance of precision and performance: BF16 (training) / INT8 (inference)
   - Precision first: TF32 or FP32 via the Tensor Core (TF32 mode)
3. **Enabling TF32 (for existing FP32 code)**:
   - Framework GEMMs commonly enable TF32 on sm_80+ by default; set the input conversion explicitly so the precision choice is visible
   - Custom kernels: explicitly convert FP32 inputs to TF32 (wmma::precision::tf32)
   - The environment variable `NVIDIA_TF32_OVERRIDE=0` forces TF32 off
4. **Mixed-precision programming pattern**:
   - Convert input data to a low precision (FP16/BF16/FP8)
   - Accumulate in a high precision (FP32 / FP16)
   - Convert the output back to the required precision
5. **Structured sparsity (2:4 sparsity)**:
   - At least 2 of every 4 consecutive elements in the weight matrix are zero
   - The Tensor Core automatically exploits the sparsity, doubling throughput
   - Requires sparsification during training plus runtime metadata
6. **Precision conversion cost**:
   - FP32 <-> FP16/BF16 conversion is cheap (a single instruction)
   - FP8 needs careful scaling-factor management (to avoid overflow/underflow)
   - Conversions are instruction overhead and should be hoisted out of loops

## Code Example

```cuda
// Example 1: TF32 MMA (FP32 inputs, converted to TF32 inside the Tensor Core)
#include <mma.h>
using namespace nvcuda;

__device__ void tf32_warp_gemm(float* sA, float* sB, float* sC) {
    // TF32 shape: m16n16k8. The fragment element type is precision::tf32,
    // not float; each loaded value must be rounded with __float_to_tf32.
    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> c_frag;

    wmma::fill_fragment(c_frag, 0.0f);
    wmma::load_matrix_sync(a_frag, sA, 16);
    wmma::load_matrix_sync(b_frag, sB, 16);
    for (int i = 0; i < a_frag.num_elements; ++i)
        a_frag.x[i] = wmma::__float_to_tf32(a_frag.x[i]);
    for (int i = 0; i < b_frag.num_elements; ++i)
        b_frag.x[i] = wmma::__float_to_tf32(b_frag.x[i]);
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    wmma::store_matrix_sync(sC, c_frag, 16, wmma::mem_row_major);
}

// Example 2: BF16 inputs with FP32 accumulation (mixed precision)
#include <cuda_bf16.h>

__device__ __nv_bfloat16 bf16_fma(__nv_bfloat16 a, __nv_bfloat16 b, float c) {
    // Multiply in FP32, accumulate in FP32, round the result back to BF16.
    return __float2bfloat16_rn(__bfloat162float(a) * __bfloat162float(b) + c);
}

// Example 4: 2:4 structured sparsity is a PTX form, not a WMMA fragment:
// mma.sp.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 {d0..d3},
//   {a0,a1,a2,a3}, {b0,b1}, {c0..c3}, meta;
// A is compressed (2 values per 4) and `meta` carries the 2-bit selection
// mask; see the PTX ISA "Sparse Matrix Storage" section.
```

## Caveats

- **Accuracy loss assessment**: validate numerical stability and final accuracy (accuracy,
  error, etc.) on real datasets before lowering the precision
- FP8 has limited dynamic range (E4M3 about +/-448, E5M2 about +/-57344) and overflows or
  underflows easily; scaling factors are mandatory
- **Accumulator precision**: low-precision inputs must be accumulated in high precision
  (e.g., FP16 inputs -> FP32 accumulation), otherwise error accumulation can diverge training
  or corrupt inference results
- **Architecture compatibility**:
  - sm_70 (V100): FP16 only
  - sm_80 (A100): FP16 / BF16 / TF32 / INT8 / FP64
  - sm_89 (Ada): +FP8
  - sm_90 (H100): all the above + FP8 + richer shapes
  - sm_100a (B100/B200): 5th-generation Tensor Core + more FP8 variants
- **Conversion overhead**: frequently converting between FP32 and low precision cancels the
  performance gain; keep data "flowing" in low precision and convert only at the input/output
  boundaries
- Structured sparsity requires the 2:4 pattern (exactly 2 of every 4 consecutive elements zero);
  unstructured sparsity cannot be exploited
- TF32 applies automatically to matrix multiplies (A x B in TF32, result FP32), while ordinary
  non-GEMM FP32 arithmetic is unaffected

## Runtime Pitfalls

- **TF32 is not a drop-in for an fp32 harness tolerance** — "precision close to FP32" holds for training-style workloads, not for a fixed allclose check: a single TF32 pass over a long K accumulates a 10-bit-mantissa error that exceeds rtol=atol=1e-2. Fix/check: read the harness dtype and tolerance first; on an fp32 task only 3xTF32 (three MMAs, big/small split) is admissible, and its 3x MMA cost can make it slower than a good fp32 tiled kernel. Measured on 001_Square_matrix_multiplication (fp32, N=2048, A40, run l1-30step-1206): three single-pass TF32 candidates (steps 5, 10, 12) each failed numerics with the identical maxdiff 0.0724 against rtol=atol=1e-2; the two repairs that kept tensor cores via the 3xTF32 split ran 0.59x and 0.94x of the fp32 tiled kernel they replaced, and the third repair dropped tensor cores altogether (0.91x). None was committed. The split must use TF32, never FP16/BF16: TF32 keeps fp32's 8-bit exponent, so 3xTF32 is scale-invariant, while an FP16 hi/lo split has a 5-bit exponent and is wrong outside roughly [1e-6, 6.5e4]. Measured on the same operator (run l1-30step-1206-v2, step 3): an FP16 hi/lo three-MMA kernel passed the driver's two input distributions and was committed at 1.71x, but returned inf for inputs scaled by 1e5, 2.8% relative error at 1e-6, and all zeros at 1e-9; a 3xTF32 kernel held ~2e-5 relative error across that whole range.
- **FP8 overflow or underflow without scaling** — unscaled E4M3/E5M2 operands saturate or flush to zero, so the GEMM returns Inf/NaN or badly wrong values with no error. Fix/check: apply per-tensor or per-block scaling factors and validate the representable range on real data.
- **Low-precision accumulation** — accumulating FP16/BF16 products instead of FP32 over a long K loop loses precision and can overflow the accumulator, diverging training or corrupting inference. Fix/check: keep the accumulator in FP32 and convert only in the epilogue.
- **TF32 operands not converted** — using TF32 fragments with raw float values without `__float_to_tf32` leaves the mantissa bits in the wrong format and the MMA returns wrong numbers even though the kernel runs cleanly. Fix/check: convert each fragment element with `__float_to_tf32` after loading.
- **Wrong MMA shape for the precision** — TF32 requires k=8, FP16 k=16, INT8 k=32; instantiating a fragment with a mismatched K makes load/mma consume the wrong number of elements, giving garbage results or out-of-range fragment access. Fix/check: bind the shape constants to the precision and static_assert the combination.
- **Sparsity metadata mismatch** — the 2:4 sparse path trusts metadata to describe the zero pattern; metadata built for a different pruning pattern (or after values change) silently computes the wrong product. Fix/check: generate metadata from the same pruned matrix and validate against the dense reference.
- **Precision not supported on the target** — BF16 MMA needs sm_80+ and FP8 needs sm_89+, so building such a kernel for an older target fails in ptxas or the launch finds no compatible device image. Fix/check: gate with `__CUDA_ARCH__` and provide an architecture-appropriate fallback path.

## References

- CUDA C++ Programming Guide §10.24 "Warp Matrix Functions"
  (precision types and shapes supported by the WMMA API)
- CUDA C++ Programming Guide §20.8 "Compute Capability 9.0"
  (H100 Tensor Core precisions: FP8 / FP16 / BF16 / TF32 / INT8 / FP64)
- NVIDIA Developer Blog: "Mixed-Precision Programming with CUDA"
  (mixed-precision programming advice and precision/performance trade-offs)
- PTX ISA §9.7.14 "Warp Level Matrix Multiply-Accumulate Instructions"
  (MMA shapes and throughput matrices per precision)
- CUDA Math API: `cuda_bf16.h` header
  (BF16 types and conversion intrinsics)
- Source anchor: CUDA C++ Programming Guide §10.24 "Warp Matrix Functions". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/gemm/warp/mma_tensor_op.h`.
