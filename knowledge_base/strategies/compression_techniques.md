# compression_techniques

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: all (FP8 requires sm_89+; INT4/sparsity each have their own architecture requirements)
- Bottleneck type: memory bandwidth (the data volume itself is too large; moving bytes is the bottleneck)

## Principle

The fundamental contradiction for memory-bandwidth-bound kernels is: the number of bytes that must be
moved exceeds the bandwidth the memory system can provide. Mathematically there are two solutions:
reduce the amount of computation, or reduce the amount of data. Compression belongs to the latter —
represent the same (or approximate) information with fewer bytes, directly lowering the bandwidth demand.

Main compression approaches:

1. **Lower the numeric precision**:
   - FP32 → FP16/BF16: bytes halved, bandwidth demand halved
   - FP32 → FP8 (E4M3 / E5M2): bytes reduced to 1/4
   - FP32 → INT8/INT4: bytes reduced to 1/4 ~ 1/8, but quantization/dequantization is required

2. **Structured sparsity (2:4)**:
   - sm_80+ tensor cores support 2:4 structured sparsity: 2 of every 4 weights are zero
   - Hardware compresses the weight storage automatically; matrix multiply throughput doubles and
     weight read bandwidth is halved

3. **Lossless compression (e.g., data rearrangement)**:
   - Exploit data patterns (zero values, repeated values) to reduce storage
   - Run-length encoding (RLE), Huffman coding, etc.

The essence of compression is **trading precision or sparsity for bandwidth**. When the precision loss
is within acceptable bounds, this is one of the highest-return optimizations for bandwidth-bound
kernels — it directly reduces the number of bytes that must be moved.

## Applicable Scenarios

- The kernel is clearly memory-bandwidth-bound and there is little room left at the algorithm level
- Precision requirements are not extreme (later stages of training, inference, etc.)
- The data itself has redundancy (sparse weights, low precision is sufficient)
- Deep learning inference/training, image processing, signal processing, and other scenarios with some
  tolerance for precision loss
- In LLM inference, the weight size determines whether it fits in HBM and the inference bandwidth

## Implementation Notes

1. **Choose the right precision**:
   - FP16: smaller dynamic range than FP32; watch for overflow; mixed precision is common in training
   - BF16: same dynamic range as FP32 but lower precision; friendlier for large-model training
   - TF32: supported by sm_80+ tensor cores, ~19-bit effective precision, drop-in replacement for FP32
   - FP8: sm_89+; two formats, E4M3 (forward) and E5M2 (gradients)
   - INT8: requires quantization calibration; commonly used in inference
   - INT4: extreme compression; requires group-wise quantization; common in LLM inference

2. **Quantization flow (INT8/INT4)**:
   - Offline: collect calibration data → compute scale factors → quantize weights
   - Online: load quantized data → dequantize → compute (or use tensor core MMA directly)
   - Watch the precision and storage location of the scale factors

3. **2:4 structured sparsity**:
   - Training: train a dense model → prune (keep the 2 largest of every 4 weights) → fine-tune
   - Inference: use cuSPARSELt or CUTLASS sparse MMA for the sparse matrix multiply
   - sm_80+ tensor cores natively support sparse MMA, doubling throughput

4. **Mixed-precision training**:
   - Keep weights in FP32, compute in FP16/BF16
   - Use loss scaling to prevent gradient underflow
   - Read-heavy workloads: the savings mainly come from the bandwidth of activations and gradients

5. **Storage format selection**:
   - Make sure low-precision data is contiguous and aligned in memory
   - Vectorize the loads of low-precision data (e.g., half2, and float4-style vector loads of FP8)

## Code Example

```cuda
// ========== Vectorized FP16 element-wise ==========
#include <cuda_fp16.h>

__global__ void scale_fp16(half* __restrict__ out,
                           const half* __restrict__ in,
                           float alpha, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i * 2 + 1 < n) {
        // half2 vectorization: one instruction processes 2 halves
        half2 v = *reinterpret_cast<const half2*>(in + i * 2);
        half2 s = __float2half2_rn(alpha);
        half2 result = __hmul2(v, s);
        *reinterpret_cast<half2*>(out + i * 2) = result;
    }
}

// ========== Tensor Core TF32 GEMM (sm_80+) ==========
// Just compile with -arch=sm_80 and use mma.sync.m8n8k4.f32.tf32,
// or use cuBLAS TF32 mode: cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH)

// ========== INT8 quantized dot product ==========
__global__ void dot_int8(const int8_t* A, const int8_t* B,
                         int* C, int M, int N, int K,
                         float scale_a, float scale_b) {
    // Note: this shows the concept; in practice use the tensor core WMMA / MMA instructions
    // The dp4a instruction can do 4-way INT8 dot-product accumulation (sm_61+)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Use the __dp4a intrinsic for the INT8 vector dot product
}

// ========== 2:4 sparse matrix multiply (using cuSPARSELt) ==========
/*  Pseudocode (host side):
    #include <cusparseLt.h>
    cusparseLtHandle_t handle;
    cusparseLtMatDescriptor_t matA;  // 2:4 sparse matrix
    cusparseLtDenseDescriptor_t matB, matC;
    // Initialize, compress the matrix, execute SpMM
    cusparseLtMatmul(handle, &matA, &matB, &matC, ...);
*/

// ========== FP8 GEMM (sm_89+) ==========
/*  Use the cuBLAS FP8 interface:
    cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH);
    cublasLtMatmul(..., CUDA_R_8F_E4M3, ...);  // forward
    cublasLtMatmul(..., CUDA_R_8F_E5M2, ...);  // gradients
*/
```

## Caveats

- **Precision loss**: lower precision or quantization can affect result accuracy. Must be evaluated within
  the accuracy requirements of the application
- **Numerical stability of mixed precision**: FP16 training needs loss scaling; BF16 has a larger dynamic
  range but lower precision — each has its pros and cons
- **Quantization error accumulation**: INT8/INT4 quantization introduces errors that accumulate in deep
  networks. Common mitigations: per-channel quantization, symmetric/asymmetric quantization, group-wise
  quantization
- **Dequantization overhead**: quantized data must be dequantized before compute; the dequantization cost
  (compute and bandwidth) must be counted. Tensor core MMA can consume low-precision data directly,
  avoiding explicit dequantization
- **Architecture support**:
  - TF32 → sm_80+
  - FP8 → sm_89+ (Ada/Hopper)
  - 2:4 sparsity → sm_80+
  - INT8 tensor core → sm_75+
- **Bandwidth vs compute**: if the kernel is compute-bound, lower precision may actually be faster because
  the tensor core throughput is higher at low precision; this is a bonus
- **Data conversion cost**: FP32 ↔ FP16/INT8 conversion itself has overhead; weigh bandwidth savings
  against conversion cost
- **Correctness validation**: after compression, verify that the output accuracy meets the requirements.
  Common metrics: absolute error, relative error, top-1 accuracy, PSNR, etc.

## Runtime Pitfalls

- **Low-precision overflow/underflow** — FP16/BF16/FP8 storage saturates to inf/NaN or flushes small values to zero, so downstream layers produce NaN or degraded output. Fix/check: profile the value range, apply scaling/loss scaling, clamp before conversion, and compare with the FP32 reference.
- **Accumulation in the compressed type** — summing long chains in half or via __hmul2 accumulates rounding error until the result exceeds tolerance. Fix/check: widen lanes to FP32 for accumulation and check max relative error over a full reduction.
- **Misaligned low-precision vector load** — reinterpreting a half*/int8_t* at an odd element offset as half2/float4 performs a wider access on an under-aligned address, faulting with cudaErrorMisalignedAddress (716) or shifting the data. Fix/check: align compact buffers to the vector width and peel leading elements.
- **Dense data fed to sparse MMA** — passing a matrix that was not actually pruned to 2:4 (or whose metadata mismatches the mask) computes a different product, silently. Fix/check: verify the pruning mask and compare cuSPARSELt output against a dense reference.
- **Format not supported by the target** — FP8 (sm_89+) or TF32 (sm_80+) code built only for older SMs fails to launch, and library calls can return a not-supported status for the requested compute type. Fix/check: build per-architecture and select formats from the device's compute capability.
- **Conversion overhead cancels bandwidth savings** — converting FP32 to FP16/INT8 inside the hot loop adds instructions and traffic, so the kernel runs slower than the dense version. Fix/check: store and consume the compressed format end-to-end and time the full conversion path.

## References

- CUDA C++ Programming Guide §20.2 "Features and Technical Specifications"
- NVIDIA Tensor Core Whitepaper
- NVIDIA FP8 programming guide (Ada Lovelace / Hopper)
- cuBLAS Documentation: Mixed Precision and TF32
- cuSPARSELt: Sparse Matrix Multiplication Library
- NVIDIA Developer Blog: "Accelerating Inference with Sparsity Using Ampere Sparse Tensor Cores"
- "Mixed Precision Training" (Micikevicius et al., 2017)
