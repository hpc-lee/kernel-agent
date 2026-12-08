# SIMD_operations

## Overview
- Target architecture: sm_53+ (half2 vector arithmetic, e.g., `__hfma2`); sm_80+ best for BF16 and overall performance
- Applicable SM: all
- Bottleneck type: mixed / compute throughput

## Principle

CUDA GPUs support vector data types (half2, float2, float4, etc.) and corresponding vector
instructions that process multiple data elements in a single instruction, similar to CPU SIMD.
This is data-level parallelism within each thread.

Key mechanisms:
- **`half2` + `__hfma2`** (sm_53+): one instruction performs 2 half-precision fused
  multiply-adds, with twice the FMA throughput of FP32 (on CUDA cores outside Tensor Cores)
- **`float4` vectorized load/store**: one ld/st instruction reads or writes 4 floats,
  improving memory bandwidth utilization and reducing instruction count
- **`float2` / `short2` / `int4`**: other vector types for different precisions

Note: this strategy shares its mechanism with the identically named strategy
`SIMD_operations` under the `compute_bound` category; they can cross-reference each other.
The difference is the application scenario — this one emphasizes raising arithmetic intensity
and compute density through vectorization under a mixed bottleneck.

## Applicable Scenarios

- Element-wise operations where each thread handles independent data
- Low-precision arithmetic (FP16 / BF16), where half2/bfloat162 doubles throughput
- Current code uses scalar operations and memory access is consecutive
- Memory bandwidth or compute throughput is near saturation and further performance is needed

## Implementation Notes

1. Confirm the data precision:
   - FP16: use `half2` + `__hfma2` / `__hmul2` / `__hadd2`
   - BF16: use `__nv_bfloat162` + the corresponding functions (sm_80+)
   - FP32: use `float4` to improve memory access efficiency
2. Vectorize memory access:
   - Use `float4*` / `half2*` pointer types for bulk loads
   - Ensure address alignment (16-byte alignment for float4, 4-byte alignment for half2)
3. Vectorize the computation:
   - Use built-in vector functions (`__hfma2`, `__hadd2`, `__hsub2`, `__hmul2`)
   - Or manually unroll loops to process each component of the vector
4. Boundary handling: handle tail elements separately when the length is not divisible by
   the vector width
5. Combine with `#pragma unroll` to let the compiler optimize further

## Code Example

```cuda
#include <cuda_fp16.h>

// Example 1: half2 vector FMA (twice the throughput of scalar half)
__global__ void half2_fma_kernel(half2* out, const half2* a,
                                  const half2* b, const half2* c, int N2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N2) {
        half2 av = a[i];
        half2 bv = b[i];
        half2 cv = c[i];
        // One instruction: 2 FMAs
        out[i] = __hfma2(av, bv, cv);
    }
}

// Example 2: float4 vectorized element-wise operation (improved memory access)
__global__ void float4_scale_kernel(float* out, const float* in,
                                     float scale, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    float4* out4 = reinterpret_cast<float4*>(out);
    const float4* in4 = reinterpret_cast<const float4*>(in);
    int N4 = N / 4;

    for (int i = idx; i < N4; i += stride) {
        float4 v = in4[i];
        v.x *= scale;
        v.y *= scale;
        v.z *= scale;
        v.w *= scale;
        out4[i] = v;
    }

    // Handle the tail
    int tail_start = N4 * 4;
    for (int i = tail_start + (idx % 4); i < N; i += 4) {
        out[i] = in[i] * scale;
    }
}

// Example 3: general scalar-to-half2 vectorized pattern
__global__ void scalar_to_half2_vectorized(half* out, const half* a,
                                            const half* b, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    half2* out2 = reinterpret_cast<half2*>(out);
    const half2* a2 = reinterpret_cast<const half2*>(a);
    const half2* b2 = reinterpret_cast<const half2*>(b);
    int N2 = N / 2;

    for (int idx = i; idx < N2; idx += stride) {
        half2 av = a2[idx];
        half2 bv = b2[idx];
        out2[idx] = __hadd2(av, bv);
    }
    // Tail
    if (N % 2 != 0 && i == 0) {
        out[N-1] = __hadd(a[N-1], b[N-1]);
    }
}
```

## Caveats

- Low-precision vectors such as `half2` can degrade numeric accuracy; verify it
- Vectorized loads require memory alignment; misaligned access may incur penalties
  (on some architectures)
- Not every operation has a vector instruction; complex operations may need splitting into
  components
- For FP32, float4 mainly improves memory access; the computation is still scalar
  (each component computed independently)
- The half2 FMA instruction `__hfma2` is supported on sm_53+
- BF16 vectorization (`__nv_bfloat162`) has hardware acceleration on sm_80+
- When combining with Tensor Cores (WMMA / MMA), watch the data layout

## Runtime Pitfalls

- **Misaligned vector reinterpret** — casting a buffer whose base is offset by a non-multiple of 16 bytes (e.g., a sub-tensor) to float4* faults the 16-byte load/store with cudaErrorMisalignedAddress (716). Fix/check: allocate or align vector bases to 16 bytes, offset only by whole vectors, and assert pointer alignment before the kernel.
- **Scalar/vector count mix-up** — the host sizes the grid in elements while the kernel divides by the vector width (or the reverse), so the last partial vector is skipped or the final vector write runs past the buffer (cudaErrorIllegalAddress (700)). Fix/check: compute N2/N4 once on the host, pass the divided count to both launch and kernel, and test odd lengths.
- **Tail left unwritten** — the tail path is guarded by a lane-specific condition (`i == 0` or a lane-residue check) that does not cover all residues of a grid-strided launch, leaving the final elements unchanged. Fix/check: give the tail a full bounds-checked loop and verify every element against a scalar reference for lengths not divisible by the vector width.
- **Low-precision accumulation** — keeping a running sum in half2 via __hfma2/__hadd2 saturates to inf or loses low bits, so results deviate from the FP32 reference without any error. Fix/check: widen vector lanes to float for accumulations and compare against a float reference near the FP16 range limit.
- **half2 on an odd half offset** — reinterpreting `in + odd_index` as half2* performs a 4-byte access on a 2-byte-aligned address, giving cudaErrorMisalignedAddress (716) or shifted elements. Fix/check: keep half buffers 4-byte aligned and peel the leading odd element before the vector loop.

## References

- CUDA C++ Programming Guide §10.7 "Mathematical Functions" (half math functions)
- CUDA C++ Programming Guide: half precision related sections
- CUDA C++ Best Practices Guide: floating-point performance optimization
- PTX ISA: `fma.rn.f16x2`, `fma.rn.bf16x2` instructions
- `cuda_fp16.h`, `cuda_bf16.h` header API documentation
- Source anchor: CUDA C++ Programming Guide §10.7 "Mathematical Functions".
