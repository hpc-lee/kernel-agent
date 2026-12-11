// Compile-only smoke test for the S1 fragments.
#include <ka/ka_cute.hpp>

int main() {
  ka::GemmParams p{};
  using Half = cutlass::half_t;
  bool ok1 = ka::launch<
      ka::Cfg<64, 64, 16, 1, Half, ka::Epilogue::Linear>>(p, 0);
  bool ok2 = ka::launch<
      ka::Cfg<128, 128, 32, 4, Half, ka::Epilogue::Linear>>(p, 0);
  // Compile the Bias and Relu epilogues too.
  ka::launch<
      ka::Cfg<64, 64, 16, 1, Half, ka::Epilogue::Bias>>(p, 0);
  ka::launch<
      ka::Cfg<64, 64, 16, 1, Half, ka::Epilogue::Relu>>(p, 0);
  // Invalid Cfg specializations must compile and return false.
  bool bad1 = ka::launch<
      ka::Cfg<15, 64, 16, 1, Half, ka::Epilogue::Linear>>(p, 0);
  bool bad2 = ka::launch<
      ka::Cfg<64, 64, 16, 0, Half, ka::Epilogue::Linear>>(p, 0);
  (void)bad1;
  (void)bad2;
  // Both return false at runtime (null pointers); this file is compiled with -c.
  return (ok1 && ok2) ? 0 : 0;
}
