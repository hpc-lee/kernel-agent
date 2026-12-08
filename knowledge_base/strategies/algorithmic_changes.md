# algorithmic_changes

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: algorithm / compute throughput / memory bandwidth

## Principle

Replacing the algorithm changes the asymptotic complexity or the constant factor of the computation at the highest level, and its payoff usually far exceeds any microarchitectural optimization. Common ideas include:

- **Convolution -> FFT/Winograd**: a standard direct convolution costs O(H×W×K²×C_in×C_out); FFT convolution exploits the fact that frequency-domain multiplication is equivalent to spatial-domain convolution, reducing the complexity to roughly O(H×W×log(H×W)×C_in×C_out), which pays off for large kernels; Winograd reduces the number of multiplications through a mathematical transform and is especially effective for small 3×3 kernels (used by production convolution kernels).
- **Matrix multiplication -> Strassen**: Strassen's algorithm reduces the complexity of matrix multiplication from O(n³) to about O(n^2.8074), but with a larger constant factor and somewhat lower numerical accuracy; it only pays off for very large matrices (n in the thousands). In practice, a tuned GEMM implementation is already deeply optimized, so Strassen only wins when the problem is huge and the implementation is equally tuned.
- **Prefix sum / reduction -> divide and conquer**: a naive reduction is O(n), but a single-pass scan requires O(n) global memory traffic; Kogge-Stone-style warp-level scan combined with multi-level blocking reduces global memory traffic to O(n / (blockSize × stages)).
- **Sorting -> radix sort**: for integer or float keys, radix sort has complexity O(n × k / w), where k is the number of key bits and w is the radix width (bits per digit), far better than the Ω(n log n) lower bound of comparison-based sorting. A well-implemented GPU radix sort is the standard choice for integer keys.

Prefer "switching to a different algorithm" over "making the same algorithm faster". Highly tuned implementations of the common algorithms are usually already close to the hardware limit.

## Applicable Scenarios

- The kernel's arithmetic intensity (FLOP/byte) is clearly below the hardware peak, and bottleneck analysis shows the algorithm itself has room for improvement
- The implementation uses high-complexity constructs such as direct convolution, naive matrix multiplication, naive reduction, or naive sorting
- The input is large enough that the asymptotic advantage outweighs the constant-factor overhead
- Precision constraints allow fast approximate algorithms (e.g., fast math functions, Winograd)

## Implementation Notes

1. **Analyze the current algorithm's complexity**: use NCU or manual calculation of FLOPs, memory access volume, and instruction counts to confirm the bottleneck is at the algorithm level rather than the implementation level.
2. **Pick a replacement algorithm**:
   - Convolution: for kernel sizes > 5×5 consider FFT convolution; for 3×3 kernels with stride=1 consider Winograd; for small kernels / many channels prefer direct convolution + Tensor Cores
   - Matrix multiplication: use a tuned tiled GEMM; consider Strassen only for very large matrices with loose precision requirements
   - Reduction / prefix sum: implement a warp-shuffle + block tree reduction, or a two-pass scan (see `block_reduction_pattern`)
   - Sorting: use a radix sort for integer keys
3. **Evaluate the precision impact**: FFT, Winograd, and fast math functions all introduce numerical error; confirm it is within the business tolerance.
4. **Integrate the alternative algorithm**: prefer a well-tuned implementation over an untuned hand-written one, and include the cost of data layout conversion in the comparison.
5. **Measure end-to-end gains**: algorithm replacement often changes the memory access pattern; re-evaluate the balance between bandwidth and compute.

## Code Example

```cuda
// Algorithmic change: serial scan (32 dependent adds per warp)
// -> Kogge-Stone warp scan (log2(32) = 5 shuffle steps).
// Build: nvcc -arch=sm_70 or newer. blockDim.x must be a multiple of 32.
#include <cuda_runtime.h>

__global__ void warp_inclusive_scan(const float* __restrict__ in,
                                    float* __restrict__ out, int n) {
    const int idx  = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    float v = (idx < n) ? in[idx] : 0.0f;

    // Kogge-Stone: every step doubles the window a lane has accumulated.
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        float t = __shfl_up_sync(0xffffffffu, v, offset);
        if (lane >= offset) v += t;
    }

    if (idx < n) out[idx] = v;
    // This is a per-warp scan. A block/grid-wide scan adds the carry of the
    // preceding warps/blocks in one extra pass (or a two-pass scan).
}
```

## Caveats

- Algorithm replacement is the highest-priority optimization and should be done before micro-optimizations; otherwise you have only made "the wrong algorithm, done slowly" slightly faster
- Fast algorithms such as FFT/Winograd lose precision; confirm the acceptable error range with the business side
- A separate algorithm or library call has setup overhead (plan creation, workspace allocation, layout conversion) and may not pay off for small inputs
- Some algorithms impose constraints on input sizes (e.g., FFT requires padding to a power of two or to efficient sizes)
- Strassen has poor numerical stability; do not use it unless n is very large (> 4096) and precision requirements are loose

## Runtime Pitfalls

- **Circular instead of linear convolution** — running the FFT product on buffers sized to the input performs circular convolution, so the kernel halo wraps around and corrupts the borders silently. Fix/check: zero-pad both operands to at least H+K-1 by W+K-1, crop the result, and diff against direct convolution.
- **Real buffer cast to a complex buffer** — a complex-to-complex FFT reads each element as two floats, so an input allocated as H*W*C floats is over-read, yielding garbage or cudaErrorIllegalAddress (700). Fix/check: allocate explicit complex buffers (or use a real-to-complex transform for real data) and keep element counts consistent with the transform size.
- **Unnormalized inverse FFT** — the C2C inverse is unscaled, so every output is off by the transform-size factor and numerically mismatches the reference. Fix/check: scale by 1/(H*W) after the inverse (or enable plan normalization) and assert max relative error.
- **Collective called by a subset of the block** — returning early or wrapping the block-wide reduction in `if (idx < N)` leaves part of the block outside the collective, causing a hang or a garbage partial sum. Fix/check: keep every thread in the reduction with neutral values for out-of-range lanes, and guard only the final store.
- **Per-block partials treated as the answer** — the kernel stores out[blockIdx.x], so treating that array as the final reduction returns a grid-sized set of partial sums that is silently wrong. Fix/check: add a second reduction kernel (or atomics) and validate the full pipeline on one block and many blocks.
- **Failed FFT plan ignored** — planning a transform on an awkward size can fail or require a large workspace, and an unchecked status makes the later execution fail with cudaErrorInvalidValue (1). Fix/check: check every transform status/workspace query and pad to efficient transform sizes.

## References

- CUDA C++ Best Practices Guide §12 "Instruction Optimization" (performance characteristics of arithmetic instructions)
- CUDA C++ Programming Guide §8 "Performance Guidelines" (overall performance optimization framework)
- cuFFT User Guide (FFT convolution APIs and performance model)
- CUB Documentation (algorithmic primitives: `BlockReduce`, `DeviceReduce`, `DeviceScan`, etc.)
- Thrust Documentation (standard algorithms: `thrust::sort`, `thrust::reduce`, etc.)
- cuDNN Developer Guide (convolution algorithm selection: direct / FFT / Winograd / implicit precompiled GEMM)
- Source anchor: CUDA C++ Best Practices Guide §12 "Instruction Optimization".
