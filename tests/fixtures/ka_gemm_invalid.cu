// Runtime validation of invalid Cfg and parameters.
#include <ka/ka_cute.hpp>

int main() {
  ka::GemmParams p{};
  using Half = cutlass::half_t;
  int bad = 0;
  if (ka::launch<
          ka::Cfg<15, 64, 16, 1, Half, ka::Epilogue::Linear>>(p, 0)) {
    ++bad;
  }
  if (ka::launch<
          ka::Cfg<64, 64, 16, 0, Half, ka::Epilogue::Linear>>(p, 0)) {
    ++bad;
  }
  if (ka::launch<
          ka::Cfg<64, 64, 32, 1, Half, ka::Epilogue::Linear>>(p, 0)) {
    ++bad;
  }
  return bad == 0 ? 0 : 1;
}
