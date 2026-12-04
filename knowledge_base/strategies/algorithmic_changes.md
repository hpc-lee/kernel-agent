# algorithmic_changes

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: all
- Bottleneck type: algorithm / compute throughput / memory bandwidth

## Principle

Replacing the algorithm changes the asymptotic complexity or the constant factor of the computation at the highest level, and its payoff usually far exceeds any microarchitectural optimization. Common ideas include:

- **Convolution -> FFT/Winograd**: a standard direct convolution costs O(H×W×K²×C_in×C_out); FFT convolution exploits the fact that frequency-domain multiplication is equivalent to spatial-domain convolution, reducing the complexity to roughly O(H×W×log(H×W)×C_in×C_out), which pays off for large kernels; Winograd reduces the number of multiplications through a mathematical transform and is especially effective for small 3×3 kernels (commonly used by cuDNN).
- **Matrix multiplication -> Strassen**: Strassen's algorithm reduces the complexity of matrix multiplication from O(n³) to about O(n^2.8074), but with a larger constant factor and somewhat lower numerical accuracy; it only pays off for very large matrices (n in the thousands). In practice, libraries such as cuBLAS are already deeply optimized, and using the library is usually better than a hand-written implementation.
- **Prefix sum / reduction -> divide and conquer**: a naive reduction is O(n), but a single-pass scan requires O(n) global memory traffic; Kogge-Stone-style warp-level scan combined with multi-level blocking reduces global memory traffic to O(n / (blockSize × stages)).
- **Sorting -> radix sort**: for integer or float keys, radix sort has complexity O(n × k / w), where k is the number of key bits and w is the radix width (bits per digit), far better than the Ω(n log n) lower bound of comparison-based sorting. Thrust's `thrust::sort` uses radix sort internally for integer types.

Prefer "switching to a different algorithm" over "making the same algorithm faster". Library implementations (cuBLAS, cuFFT, cuDNN, Thrust, CUB) are usually already close to the hardware limit.

## Applicable Scenarios

- The kernel's arithmetic intensity (FLOP/byte) is clearly below the hardware peak, and bottleneck analysis shows the algorithm itself has room for improvement
- The implementation uses high-complexity constructs such as direct convolution, naive matrix multiplication, naive reduction, or naive sorting
- The input is large enough that the asymptotic advantage outweighs the constant-factor overhead
- Precision constraints allow fast approximate algorithms (e.g., fast math functions, Winograd)

## Implementation Notes

1. **Analyze the current algorithm's complexity**: use NCU or manual calculation of FLOPs, memory access volume, and instruction counts to confirm the bottleneck is at the algorithm level rather than the implementation level.
2. **Pick a replacement algorithm**:
   - Convolution: for kernel sizes > 5×5 consider FFT convolution; for 3×3 kernels with stride=1 consider Winograd; for small kernels / many channels prefer direct convolution + Tensor Cores
   - Matrix multiplication: call cuBLAS or CUTLASS directly; consider Strassen only for very large matrices with loose precision requirements
   - Reduction / prefix sum: use CUB (`cub::BlockReduce`, `cub::DeviceReduce`, `cub::DeviceScan`) or Thrust
   - Sorting: use `thrust::sort` (radix sort for integer keys)
3. **Evaluate the precision impact**: FFT, Winograd, and fast math functions all introduce numerical error; confirm it is within the business tolerance.
4. **Integrate library calls**: prefer well-optimized libraries over hand-written implementations; tuning the library (e.g., cuDNN's algorithm selection) is also part of algorithm selection.
5. **Measure end-to-end gains**: algorithm replacement often changes the memory access pattern; re-evaluate the balance between bandwidth and compute.

## Code Example

```cuda
// Example: replace a naive large-kernel convolution with cuFFT
#include <cufft.h>

// Naive direct convolution (high complexity, before replacement)
__global__ void naive_conv2d(float* out, const float* in, const float* kernel,
                             int H, int W, int C, int K) {
    // ... O(H*W*K*K*C_in*C_out) complexity ...
}

// FFT convolution (after replacement; much faster for large kernels)
void fft_conv2d(float* out, const float* in, const float* kernel,
                int H, int W, int C, int K) {
    // in_fft, kernel_fft, out_fft are pre-allocated device buffers of
    // size H*W*C*2 (complex values)
    cufftHandle plan;
    int n[] = {H, W};
    // FFT in the complex domain
    cufftPlanMany(&plan, 2, n, NULL, 1, H*W, NULL, 1, H*W, CUFFT_C2C, C);
    cufftExecC2C(plan, (cufftComplex*)in, (cufftComplex*)in_fft, CUFFT_FORWARD);
    cufftExecC2C(plan, (cufftComplex*)kernel, (cufftComplex*)kernel_fft, CUFFT_FORWARD);
    // Element-wise multiplication in the frequency domain
    pointwise_mul<<<...>>>(in_fft, kernel_fft, out_fft, H*W*C);
    // Inverse FFT
    cufftExecC2C(plan, (cufftComplex*)out_fft, (cufftComplex*)out, CUFFT_INVERSE);
    cufftDestroy(plan);
}
```

```cuda
// Example: replace a naive warp reduction with CUB BlockReduce
#include <cub/cub.cuh>

__global__ void reduce_sum(float* out, const float* in, int N) {
    typedef cub::BlockReduce<float, 256> BlockReduce;
    __shared__ typename BlockReduce::TempStorage temp;

    float sum = 0.0f;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < N; i += gridDim.x * 256) {
        sum += in[i];
    }
    sum = BlockReduce(temp).Sum(sum);

    if (threadIdx.x == 0) out[blockIdx.x] = sum;
}
```

## Caveats

- Algorithm replacement is the highest-priority optimization and should be done before micro-optimizations; otherwise you have only made "the wrong algorithm, done slowly" slightly faster
- Fast algorithms such as FFT/Winograd lose precision; confirm the acceptable error range with the business side
- Library calls have launch overhead (e.g., cuFFT plan creation, cuDNN algorithm search) and may not pay off for small inputs
- Some algorithms impose constraints on input sizes (e.g., FFT requires padding to a power of two or to efficient sizes)
- Strassen has poor numerical stability; do not use it unless n is very large (> 4096) and precision requirements are loose

## Runtime Pitfalls

- **Circular instead of linear convolution** — running the FFT product on buffers sized to the input performs circular convolution, so the kernel halo wraps around and corrupts the borders silently. Fix/check: zero-pad both operands to at least H+K-1 by W+K-1, crop the result, and diff against direct convolution.
- **Real buffer cast to cufftComplex** — cufftExecC2C reads each element as two floats, so an input allocated as H*W*C floats is over-read, yielding garbage or cudaErrorIllegalAddress (700). Fix/check: allocate explicit complex buffers (or use R2C/C2R for real data) and keep element counts consistent with the plan.
- **Unnormalized inverse FFT** — the C2C inverse is unscaled, so every output is off by the transform-size factor and numerically mismatches the reference. Fix/check: scale by 1/(H*W) after the inverse (or enable plan normalization) and assert max relative error.
- **Collective called by a subset of the block** — returning early or wrapping the CUB BlockReduce in `if (idx < N)` leaves part of the block outside the collective, causing a hang or a garbage partial sum. Fix/check: keep every thread in the reduction with neutral values for out-of-range lanes, and guard only the final store.
- **Per-block partials treated as the answer** — the kernel stores out[blockIdx.x], so treating that array as the final reduction returns a grid-sized set of partial sums that is silently wrong. Fix/check: add a second reduction kernel (or CUB DeviceReduce/atomics) and validate the full pipeline on one block and many blocks.
- **Failed FFT plan ignored** — cufftPlanMany on an awkward size can fail or require a large workspace, and an unchecked cufftResult makes the later Exec calls fail with cudaErrorInvalidValue (1). Fix/check: check every cuFFT status/workspace query and pad to efficient transform sizes.

## References

- CUDA C++ Best Practices Guide §12 "Instruction Optimization" (performance characteristics of arithmetic instructions)
- CUDA C++ Programming Guide §8 "Performance Guidelines" (overall performance optimization framework)
- cuFFT User Guide (FFT convolution APIs and performance model)
- CUB Documentation (algorithmic primitives: `BlockReduce`, `DeviceReduce`, `DeviceScan`, etc.)
- Thrust Documentation (standard algorithms: `thrust::sort`, `thrust::reduce`, etc.)
- cuDNN Developer Guide (convolution algorithm selection: direct / FFT / Winograd / implicit precompiled GEMM)
