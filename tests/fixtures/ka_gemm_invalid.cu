// Runtime validation: invalid Cfg/parameters return false; a valid small
// launch returns true.
#include <ka/ka_cute.hpp>

int main() {
  using Half = cutlass::half_t;
  int bad = 0;

  ka::GemmParams empty{};
  if (ka::launch<
          ka::Cfg<15, 64, 16, 1, Half, ka::Epilogue::Linear>>(
          empty, 0)) {
    ++bad;
  }
  if (ka::launch<
          ka::Cfg<64, 64, 16, 0, Half, ka::Epilogue::Linear>>(
          empty, 0)) {
    ++bad;
  }
  if (ka::launch<
          ka::Cfg<64, 64, 32, 1, Half, ka::Epilogue::Linear>>(
          empty, 0)) {
    ++bad;
  }

  Half* a = nullptr;
  Half* b = nullptr;
  float* c = nullptr;
  cudaMalloc(&a, sizeof(Half) * 64 * 16);
  cudaMalloc(&b, sizeof(Half) * 64 * 16);
  cudaMalloc(&c, sizeof(float) * 64 * 64);
  ka::GemmParams p{};
  p.A = a;
  p.B = b;
  p.C = c;
  p.bias = nullptr;
  p.M = 64;
  p.N = 64;
  p.K = 16;
  p.lda = 16;
  p.ldb = 16;
  p.ldc = 64;
  if (!ka::launch<
          ka::Cfg<64, 64, 16, 1, Half, ka::Epilogue::Linear>>(p, 0)) {
    ++bad;
  }
  cudaDeviceSynchronize();

  p.M = 513;
  if (ka::launch<
          ka::Cfg<64, 64, 16, 1, Half, ka::Epilogue::Linear>>(p, 0)) {
    ++bad;
  }
  p.M = 64;
  p.lda = 511;
  if (ka::launch<
          ka::Cfg<64, 64, 16, 1, Half, ka::Epilogue::Linear>>(p, 0)) {
    ++bad;
  }
  p.lda = 16;
  p.ldc = 510;
  if (ka::launch<
          ka::Cfg<64, 64, 16, 1, Half, ka::Epilogue::Linear>>(p, 0)) {
    ++bad;
  }

  cudaFree(a);
  cudaFree(b);
  cudaFree(c);
  return bad == 0 ? 0 : 1;
}
