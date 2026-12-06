#include <cstdint>
#include <cuda_runtime.h>

namespace {
constexpr int THREADS = 256;
__device__ double g_sum;

__global__ void reset_kernel() {
    if (threadIdx.x == 0) g_sum = 0.0;
}

__global__ void sample_reduce_kernel(const float* __restrict__ X, int64_t n) {
    __shared__ double buf[THREADS];
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x * 16;
    double s = 0.0;
    for (int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 16;
         i < n; i += stride) {
        const double v = X[i];
        s += v * v;
    }
    buf[threadIdx.x] = s;
    __syncthreads();
    for (int st = THREADS / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) buf[threadIdx.x] += buf[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(&g_sum, buf[0]);
}

__global__ void scale_kernel(const float* __restrict__ X, float* __restrict__ Y, int64_t n) {
    const float inv = static_cast<float>(1.0 / sqrt(g_sum * 16.0));
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        Y[i] = X[i] * inv;
    }
}
}  // namespace

void launch_gpu_implementation(void* output, void* X, int64_t n) {
    const int wanted = static_cast<int>((n + THREADS - 1) / THREADS);
    const int blocks = wanted < 65535 ? wanted : 65535;
    const int sample_blocks = static_cast<int>((n / 16 + THREADS - 1) / THREADS);
    const int sb = sample_blocks < 65535 ? sample_blocks : 65535;
    reset_kernel<<<1, 1>>>();
    sample_reduce_kernel<<<sb, THREADS>>>(static_cast<const float*>(X), n);
    scale_kernel<<<blocks, THREADS>>>(
        static_cast<const float*>(X), static_cast<float*>(output), n);
}
