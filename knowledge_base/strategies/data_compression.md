# data_compression

## Overview
- Target architecture: all (quantization/sparsity apply broadly; hardware Compute Data Compression requires devices reporting CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, e.g., A100/H100; 2:4 structured sparsity requires Ampere+ Sparse Tensor Cores)
- Applicable SM: all
- Bottleneck type: memory bandwidth / transfer bandwidth (PCIe/HBM)

## Principle

When a kernel is bound by memory bandwidth (HBM or PCIe), reducing the amount of data that must be transferred is equivalent to increasing the effective bandwidth. Data compression encodes the data before transfer (quantization, sparsification, packing, etc.) and decodes it at the consuming end, trading a small amount of compute for significant bandwidth savings.

Common compression approaches:
- **Quantization**: high precision to low precision, e.g., FP32 -> FP16/INT8/INT4, halving or quartering the storage
- **Sparsity**: store only the non-zero elements (CSR/COO formats), suitable for sparse matrices/activations
- **Hardware Compute Data Compression**: on Ampere+ devices that support it, compressible data patterns are automatically compressed at the DRAM level, saving DRAM bandwidth, L2 read bandwidth, and L2 capacity. It must be opted in at allocation time (Driver API `cuMemCreate` with `CU_MEM_ALLOCATION_COMP_GENERIC`; query support with `CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED`, see Programming Guide §14.3.2.1)
- **Structured Sparsity**: Ampere+ Tensor Cores support the 2:4 sparse pattern; sparse weight matrix multiplication achieves roughly 2x throughput (PTX `mma.sp`)

The gain comes from: fewer DRAM/PCIe transfers and better cache utilization (the same cache holds more data). The cost is the encode/decode compute overhead and possible precision loss.

## Applicable Scenarios

- Kernel is memory-bandwidth-bound (HBM or PCIe); NCU shows DRAM Throughput near its peak in the SpeedOfLight section
- Data is naturally compressible: image/audio features, neural network activations/weights, sparse matrices
- The kernel has spare compute (low compute intensity) and can trade a little compute for bandwidth
- Post-training quantized or pruned model inference

## Implementation Notes

1. Confirm the bandwidth bottleneck: compression is usually effective when NCU shows DRAM utilization > 80% while Compute (SM) throughput < 50%
2. Choose a compression strategy:
   - FP32 -> FP16/BF16: small precision loss, natively supported by Tensor Cores; GEMM/convolution benefit directly
   - INT8 quantization: requires calibration; bandwidth drops to 1/4; suited for inference
   - Sparse formats: usually worthwhile only when sparsity > 70%
   - 2:4 structured sparsity: Ampere+ Sparse Tensor Cores, computed directly without unpacking
3. Encode/compress on the producing side (host or a preceding kernel)
4. Decode/unpack on the consuming side (the current kernel), preferably in registers
5. Combine with vectorized loads (`float4`, `uint4`, etc.) to maximize memory bandwidth utilization
6. Validate precision: ensure the compressed results meet the application's error tolerance

## Code Example

```cuda
// Compression: CSR stores only the non-zero values plus their column
// indices, so traffic scales with nnz instead of M*N. One warp per row;
// host contract: row_ptr[0] == 0, row_ptr[rows] == nnz, and values/col_idx
// hold exactly nnz entries. Launch with blockDim.x = 256 (8 warps/block).
#include <cuda_runtime.h>

__global__ void csr_spmv(const float* __restrict__ values,
                         const int*   __restrict__ col_idx,
                         const int*   __restrict__ row_ptr,
                         const float* __restrict__ x,
                         float*       __restrict__ y, int rows) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;  // warp-uniform: the whole warp exits together

    float sum = 0.0f;
    for (int k = row_ptr[row] + lane; k < row_ptr[row + 1]; k += 32)
        sum += values[k] * __ldg(&x[col_idx[k]]);

    // All 32 lanes are still active, so the full mask is valid.
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, off);

    if (lane == 0) y[row] = sum;
}
```

## Caveats

- Quantization/compression introduces precision loss; validate it per application (training vs. inference, error tolerance)
- Unpacking/decoding costs extra compute; if compute is already the bottleneck, compression may actually hurt performance
- Sparse formats can degrade cache efficiency for irregular access patterns; the gain depends on sparsity and access pattern
- Hardware Compute Data Compression only helps specific data patterns (repeated values, zero padding, etc.) and must be opted in at allocation time through the Driver API
- 2:4 sparsity requires training-time pruning, and only Ampere+ Tensor Cores support it
- Watch alignment and vectorized-load efficiency when converting data types

## Runtime Pitfalls

- **FP16 range overflow in the quantize step** — values outside the half exponent range convert to infinity or flush to denormals, so the consumer kernel produces inf or NaN outputs with no CUDA error. Fix/check: clamp or scale before `__float2half` or use BF16 for wide dynamic range, and compare against an FP32 reference over the full input range.
- **Vector load misaligned on the packed buffer** — reading the half buffer through `float4`/`uint4` pointers whose base or pitch is not 16-byte aligned raises `cudaErrorMisalignedAddress` (716). Fix/check: align packed allocations and rows to the vector width and use `half2`/`uint4` with matching packing.
- **Sparsity metadata out of sync with packed values** — the 2:4 pattern encoded in the metadata fragment does not match the pruned values actually stored, so the sparse MMA reads the wrong elements and the GEMM result is silently wrong. Fix/check: generate metadata and packed weights with the same pruning routine, and validate against a dense reference on small matrices.
- **Sparse row offsets past the payload** — an empty or short row decodes an offset that is not checked against the value and index array lengths, and the gather faults with `cudaErrorIllegalAddress` (700). Fix/check: validate every row start and end against the allocated length before the loop and skip empty rows explicitly.
- **Compression opt-in on an unsupported device** — `cuMemCreate` with the generic-compression property fails when the device does not report support, and an unchecked error leaves the kernel with an unmapped pointer that faults with `cudaErrorIllegalAddress` (700). Fix/check: query `CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED` first and fall back to normal allocations.
- **Decode cost overtaking the bandwidth saved** — unpacking and converting every element makes the kernel compute-bound, so it runs slower than the uncompressed version with no error. Fix/check: keep the decode in registers, combine it with vectorized loads, and confirm the kernel is still DRAM-bound in NCU.

## References

- CUDA C++ Programming Guide §10.24 "Warp Matrix Functions" (nvcuda::wmma)
- CUDA C++ Programming Guide §14.3.2.1 "Compressible Memory" (Compute Data Compression)
- CUDA C++ Best Practices Guide §10 "Memory Optimizations"
- PTX ISA §9.7.14.6 "Matrix multiply-accumulate operation using mma.sp instruction with sparse matrix A" (2:4 structured sparsity)
- CUDA Runtime API: `__float2half` / `__half2float`
