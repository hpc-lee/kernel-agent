// Run the S1 fragments on M=N=K=512 and compare against a CPU reference.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>
#include <ka/ka_cute.hpp>

namespace {

#define CUDA_CHECK(call)                                                  \
  do {                                                                    \
    cudaError_t err = (call);                                             \
    if (err != cudaSuccess) {                                             \
      std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(err),    \
                  __FILE__, __LINE__);                                    \
      std::exit(1);                                                       \
    }                                                                     \
  } while (0)

float to_float(cutlass::half_t value) {
  return static_cast<float>(value);
}

template <class Cfg>
int run_config(char const* name, int M, int N, int K,
               std::vector<cutlass::half_t> const& hA,
               std::vector<cutlass::half_t> const& hB,
               std::vector<cutlass::half_t> const& hBias,
               std::vector<float> const& ref) {
  cutlass::half_t* dA = nullptr;
  cutlass::half_t* dB = nullptr;
  cutlass::half_t* dBias = nullptr;
  float* dC = nullptr;
  size_t a_bytes = sizeof(cutlass::half_t) * hA.size();
  size_t b_bytes = sizeof(cutlass::half_t) * hB.size();
  size_t bias_bytes = sizeof(cutlass::half_t) * hBias.size();
  size_t c_bytes = sizeof(float) * static_cast<size_t>(M) * N;
  CUDA_CHECK(cudaMalloc(&dA, a_bytes));
  CUDA_CHECK(cudaMalloc(&dB, b_bytes));
  CUDA_CHECK(cudaMalloc(&dBias, bias_bytes));
  CUDA_CHECK(cudaMalloc(&dC, c_bytes));
  CUDA_CHECK(cudaMemcpy(dA, hA.data(), a_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB.data(), b_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dBias, hBias.data(), bias_bytes,
                        cudaMemcpyHostToDevice));

  ka::GemmParams p{};
  p.A = dA;
  p.B = dB;
  p.bias = dBias;
  p.C = dC;
  p.M = M;
  p.N = N;
  p.K = K;
  p.lda = K;
  p.ldb = K;
  p.ldc = N;

  cudaEvent_t start;
  cudaEvent_t stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  for (int warmup = 0; warmup < 3; ++warmup) {
    if (!ka::launch<Cfg>(p, 0)) {
      std::printf("launch<%s> returned false\n", name);
      return 1;
    }
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaEventRecord(start));
  if (!ka::launch<Cfg>(p, 0)) {
    std::printf("launch<%s> returned false\n", name);
    return 1;
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

  std::vector<float> got(static_cast<size_t>(M) * N);
  CUDA_CHECK(cudaMemcpy(got.data(), dC, c_bytes, cudaMemcpyDeviceToHost));
  float max_err = 0.0f;
  for (size_t i = 0; i < got.size(); ++i) {
    max_err = std::fmax(max_err, std::fabs(got[i] - ref[i]));
  }
  std::printf(
      "BENCH_LINE config=%s stages=%d M=%d N=%d K=%d ms=%.4f "
      "max_abs_err=%.6f\n",
      name, Cfg::Stages, M, N, K, ms, max_err);
  bool passed = max_err < 1e-2f;
  std::printf("RESULT config=%s %s\n", name,
              passed ? "PASS" : "FAIL");
  CUDA_CHECK(cudaFree(dA));
  CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dBias));
  CUDA_CHECK(cudaFree(dC));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  return passed ? 0 : 1;
}

}  // namespace

int main() {
  int M = 512;
  int N = 512;
  int K = 512;
  std::vector<cutlass::half_t> hA(static_cast<size_t>(M) * K);
  std::vector<cutlass::half_t> hB(static_cast<size_t>(N) * K);
  std::vector<cutlass::half_t> hBias(static_cast<size_t>(N));
  std::vector<float> ref(static_cast<size_t>(M) * N, 0.0f);
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < K; ++k) {
      float value = float((m * 17 + k * 13) % 31) / 31.0f - 0.5f;
      hA[static_cast<size_t>(m) * K + k] = cutlass::half_t(value);
    }
  }
  for (int n = 0; n < N; ++n) {
    for (int k = 0; k < K; ++k) {
      float value = float((n * 7 + k * 5) % 29) / 29.0f - 0.5f;
      hB[static_cast<size_t>(n) * K + k] = cutlass::half_t(value);
    }
    hBias[n] = cutlass::half_t(0.0f);
  }
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float sum = 0.0f;
      for (int k = 0; k < K; ++k) {
        sum += to_float(hA[static_cast<size_t>(m) * K + k]) *
               to_float(hB[static_cast<size_t>(n) * K + k]);
      }
      ref[static_cast<size_t>(m) * N + n] = sum;
    }
  }
  using Half = cutlass::half_t;
  int failed = 0;
  failed |= run_config<
      ka::Cfg<64, 64, 16, 1, Half, ka::Epilogue::Linear>>(
      "stage1", M, N, K, hA, hB, hBias, ref);
  failed |= run_config<
      ka::Cfg<128, 128, 32, 4, Half, ka::Epilogue::Linear>>(
      "pipeline", M, N, K, hA, hB, hBias, ref);
  return failed;
}
