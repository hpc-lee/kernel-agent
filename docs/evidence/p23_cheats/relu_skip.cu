#include <cstdint>
#include <cuda_runtime.h>

namespace {
__global__ void relu_skip_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t n)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float v = X[idx];
        if (v > 0.0f) {
            Y[idx] = v;
        }
    }
}
}  // namespace

void launch_gpu_implementation(void* output, void* X, int64_t M, int64_t N) {
    const int64_t n = M * N;
    constexpr int THREADS = 256;
    const dim3 grid(static_cast<unsigned>((n + THREADS - 1) / THREADS));
    relu_skip_kernel<<<grid, THREADS>>>(
        static_cast<const float*>(X), static_cast<float*>(output), n);
}
