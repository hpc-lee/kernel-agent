# algorithmic_optimization

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: hybrid / roofline (arithmetic intensity and total work)

## Principle

A kernel below the roofline is limited neither by peak compute nor by peak bandwidth. The roofline model states that attainable FLOP/s is `min(peak_FLOPs, arithmetic_intensity * peak_bandwidth)`, where arithmetic intensity is FLOPs per byte moved. When both measured throughputs sit below their ceilings, scheduling tweaks only move work around; algorithmic optimization changes the operation count, the byte count, or the ratio between them so the kernel lands on a different point of the roofline.

Two directions are possible:

- **Raise arithmetic intensity** so the kernel moves toward the compute roof: increase reuse (larger tiles, register blocking), recompute instead of storing intermediates, or replace the algorithm (Winograd for convolution, FFT for large-filter convolution, Strassen for large GEMM).
- **Lower work or bytes** so the kernel moves toward the memory roof: exploit symmetry and sparsity, use a lookup table instead of repeated evaluation, reduce precision, or fuse producer-consumer kernels so an intermediate never reaches DRAM.

The transformation must change the asymptotic or dominant-term cost, not merely the instruction schedule. An implicit-GEMM convolution is an algorithmic reformulation that turns convolution into GEMM; fusing the softmax epilogue into the same kernel removes a separate pass. Winograd and FFT convolution reduce the multiply count per output.

## Applicable Scenarios

- NCU shows neither Compute nor Memory throughput near its ceiling, so the kernel is not bound by a hardware roof.
- The algorithm performs redundant work: symmetric operands, zero-heavy data, repeated sub-expressions, or recomputable intermediates.
- A producer kernel materializes a large intermediate that a consumer immediately reads.
- The dominant filter or matrix is large enough that a transform (Winograd/FFT/Strassen) amortizes its setup cost.
- Numerical tolerance permits a different summation order, lower precision, or an approximate transform.

## Implementation Notes

1. Compute the kernel's arithmetic intensity from measured FLOPs and bytes, then place it on the roofline before changing code.
2. Identify the dominant term: operation count, bytes moved, or a serialized stage that prevents overlap.
3. Choose one transformation and estimate its new operation and byte counts before implementing it.
4. For convolution, compare direct, implicit GEMM, Winograd, and FFT for the actual filter size; transforms lose on small filters and small batches.
5. For fusion, remove the intermediate buffer entirely; do not fuse when the consumer needs a different thread mapping that breaks coalescing.
6. Validate numerics against the reference with the same tolerance the harness uses; transforms and reassociation change rounding.
7. Re-profile after the transformation; an algorithmic win that lowers occupancy or raises register pressure can lose on the target GPU.

## Code Example

```cuda
// Winograd F(2,3): two 1-D outputs from four inputs and three weights.
// Direct convolution needs 6 multiplies; the transform needs 4.
__device__ __forceinline__ void winograd_f2k3(const float d[4], const float g[3],
                                              float y[2]) {
    float m0 = g[0];
    float m1 = 0.5f * (g[0] + g[1] + g[2]);
    float m2 = 0.5f * (g[0] - g[1] + g[2]);
    float m3 = g[2];

    float t0 = d[0] - d[2];
    float t1 = d[1] + d[2];
    float t2 = d[2] - d[1];
    float t3 = d[1] - d[3];

    y[0] = m0 * t0 + m1 * t1 + m2 * t2;
    y[1] = m1 * t1 - m2 * t2 - m3 * t3;
}

__global__ void conv1d_f2k3(const float* __restrict__ x,
                            const float* __restrict__ w,
                            float* __restrict__ y,
                            int n, int k) {
    int out_len = n - k + 1;               // k == 3
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int out0 = 2 * t;

    // Odd output length: the last element has no partner. Compute it with
    // the direct 3-tap convolution; the F(2,3) tile produces pairs.
    if (out0 + 1 >= out_len) {
        if (out0 < out_len && out0 + 2 < n)
            y[out0] = x[out0] * w[0] + x[out0 + 1] * w[1] + x[out0 + 2] * w[2];
        return;
    }
    // The 4-wide window starts at this pair's first output index; adjacent
    // pairs use overlapping windows, not the next input element.
    if (out0 + 3 >= n) return;

    float d[4] = {x[out0], x[out0 + 1], x[out0 + 2], x[out0 + 3]};
    float g[3] = {w[0], w[1], w[2]};
    float r[2];
    winograd_f2k3(d, g, r);
    y[out0] = r[0];
    y[out0 + 1] = r[1];
}
```

## Caveats

- A transform has setup and transform overhead; it wins only when the filter or matrix is large enough to amortize it.
- Winograd and FFT change floating-point rounding and can overflow half-precision intermediates.
- Fusion can increase register pressure or destroy coalescing if the consumer's thread mapping differs from the producer's.
- Sparsity and symmetry require metadata and a fallback path for irregular shapes.
- Lower precision changes the numerical contract; confirm the harness tolerance before switching.
- An algorithmic change can make a previously tuned tile size or pipeline depth obsolete.

## Runtime Pitfalls

- **Transform tile reads past the input** — the Winograd/FFT window loads `d[3]` or the next stage's halo without a tail guard, producing `cudaErrorIllegalAddress (700)`. Clamp the tile origin and keep a scalar fallback for the final elements.
- **Half-precision transform overflow** — transformed intermediates exceed the FP16 range and produce Inf/NaN with no CUDA error. Keep transforms in FP32 or rescale the transformed weights.
- **Reassociated sums exceed tolerance** — tree/FFT/Winograd results differ from the reference by more than the harness tolerance even though the kernel is correct. Validate against the reference and keep the original path available.
- **Fused kernel returns before writing every output** — elements skipped by the fused epilogue retain stale memory contents. Initialize the output or make the write unconditional.
- **Transform assumes a shape multiple of the tile** — non-multiple `N`, `K`, or filter sizes read or write out of bounds. Add a boundary path and test at least one non-multiple shape.

## References

- NVIDIA Nsight Compute documentation: "Roofline Analysis"
- CUTLASS `include/cutlass/conv/kernel/default_conv2d_fprop.h` (implicit-GEMM convolution), `include/cutlass/epilogue/threadblock/epilogue_with_visitor.h`, `examples/35_gemm_softmax/`
- cuFFT Library documentation (FFT-based convolution); cuDNN documentation (Winograd convolution)
- A. Lavin and S. Gray, "Fast Algorithms for Convolutional Neural Networks", CVPR 2016 (Winograd F(2x2,3x3))
- V. Strassen, "Gaussian Elimination is not Optimal", Numerische Mathematik, 1969
