// ka_cute.hpp - header-only CuTe GEMM fragments for S1.
//
// Adapted from the installed CUTLASS 3.5.1 tutorials:
//   examples/cute/tutorial/sgemm_sm80.cu  (cp.async multi-stage pipeline)
//   examples/cute/tutorial/sgemm_1.cu     (cooperative smem tiling)
// Only the tile sizes, the MMA/copy atoms, and the epilogue are parameterized.
// There is no DSL and no change to the host compiler pipeline.
#pragma once

#include <cstdio>
#include <type_traits>
#include <cuda_runtime.h>
#include <cutlass/half.h>
#include <cute/tensor.hpp>

namespace ka {

// KA-API-BEGIN
// ka::launch<ka::Cfg<TM, TN, TK, Stages, T, E>>(params, stream)
//   TM      CTA tile rows; must be a multiple of the 16-row MMA atom
//   TN      CTA tile columns; must be a multiple of the 8-column MMA atom
//   TK      CTA tile K; must be a multiple of the 16-deep MMA atom
//   Stages  1 = shared-memory tile, 2..6 = cp.async multi-stage pipeline
//   T       cutlass::half_t (S1 supports this type only)
//   E       ka::Epilogue::Linear | Bias | Relu
// GemmParams:
//   A (M,K) row-major half, B (N,K) row-major half (= B^T), C (M,N) row-major
//   float, bias (N) half, lda/ldb/ldc in elements.  Epilogue runs on fp32
//   accumulators.  launch returns false when the configuration is invalid for
//   this target (tile/atom divisibility, stage count, pointers, strides).
//   Tile sizes must divide M/N/K; lda/ldb are multiples of 8 (half), ldc is
//   a multiple of 4 (float).  No alpha/beta/batched/transpose support; B must
//   be (N,K) row-major.
// KA-API-END

enum class Epilogue { Linear, Bias, Relu };

struct GemmParams {
  void const* A;
  void const* B;
  void const* bias;
  void* C;
  int M, N, K;
  int lda, ldb, ldc;
};

template <int TM_, int TN_, int TK_, int Stages_, class T_, Epilogue E_>
struct Cfg {
  static constexpr int TM = TM_;
  static constexpr int TN = TN_;
  static constexpr int TK = TK_;
  static constexpr int Stages = Stages_;
  using element = T_;
  static constexpr Epilogue epilogue = E_;
};

namespace detail {

using Atom = cute::SM80_16x8x16_F32F16F16F32_TN;
using WarpLayout = cute::Layout<
    cute::Shape<cute::_2, cute::_2, cute::_1>>;
constexpr int kThreads = 128;  // 4 warps

CUTE_HOST_DEVICE auto tiled_mma() {
  return cute::make_tiled_mma(Atom{}, WarpLayout{});
}

CUTE_HOST_DEVICE auto tiled_copy() {
  using namespace cute;
  return make_tiled_copy(
      Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>,
                cutlass::half_t>{},
      Layout<Shape<_64, _2>>{},
      Layout<Shape<_1, _8>>{});
}

}  // namespace detail

template <class Cfg>
__global__ __launch_bounds__(detail::kThreads) void stage1_kernel(
    GemmParams p) {
  using namespace cute;
  using T = typename Cfg::element;
  constexpr int TM = Cfg::TM;
  constexpr int TN = Cfg::TN;
  constexpr int TK = Cfg::TK;

  auto prob_shape = make_shape(p.M, p.N, p.K);
  auto dA = make_stride(p.lda, Int<1>{});
  auto dB = make_stride(p.ldb, Int<1>{});
  auto dC = make_stride(p.ldc, Int<1>{});
  auto cta_tiler = make_shape(Int<TM>{}, Int<TN>{}, Int<TK>{});

  Tensor mA = make_tensor(
      make_gmem_ptr(reinterpret_cast<T const*>(p.A)),
      select<0, 2>(prob_shape), dA);
  Tensor mB = make_tensor(
      make_gmem_ptr(reinterpret_cast<T const*>(p.B)),
      select<1, 2>(prob_shape), dB);
  Tensor mC = make_tensor(
      make_gmem_ptr(reinterpret_cast<float*>(p.C)),
      select<0, 1>(prob_shape), dC);

  auto cta_coord = make_coord(blockIdx.x, blockIdx.y, _);
  Tensor gA = local_tile(mA, cta_tiler, cta_coord, Step<_1, X, _1>{});
  Tensor gB = local_tile(mB, cta_tiler, cta_coord, Step<X, _1, _1>{});
  Tensor gC = local_tile(mC, cta_tiler, cta_coord, Step<_1, _1, X>{});

  auto sA_layout = make_layout(make_shape(Int<TM>{}, Int<TK>{}),
                               make_stride(Int<TK>{}, Int<1>{}));
  auto sB_layout = make_layout(make_shape(Int<TN>{}, Int<TK>{}),
                               make_stride(Int<TK>{}, Int<1>{}));
  extern __shared__ __align__(128) char smem_raw[];
  T* smemA = reinterpret_cast<T*>(smem_raw);
  T* smemB = smemA + cosize(sA_layout);
  Tensor sA = make_tensor(make_smem_ptr(smemA), sA_layout);
  Tensor sB = make_tensor(make_smem_ptr(smemB), sB_layout);

  TiledCopy copy_op = detail::tiled_copy();
  ThrCopy thr_copy = copy_op.get_slice(threadIdx.x);
  Tensor tAgA = thr_copy.partition_S(gA);
  Tensor tAsA = thr_copy.partition_D(sA);
  Tensor tBgB = thr_copy.partition_S(gB);
  Tensor tBsB = thr_copy.partition_D(sB);

  TiledMMA mma = detail::tiled_mma();
  ThrMMA thr_mma = mma.get_slice(threadIdx.x);
  Tensor tCsA = thr_mma.partition_A(sA);
  Tensor tCsB = thr_mma.partition_B(sB);
  Tensor tCgC = thr_mma.partition_C(gC);
  Tensor tCrA = thr_mma.make_fragment_A(tCsA);
  Tensor tCrB = thr_mma.make_fragment_B(tCsB);
  Tensor tCrC = thr_mma.make_fragment_C(tCgC);
  clear(tCrC);

  int k_tiles = size<3>(tAgA);
  for (int kt = 0; kt < k_tiles; ++kt) {
    copy(copy_op, tAgA(_, _, _, kt), tAsA);
    copy(copy_op, tBgB(_, _, _, kt), tBsB);
    cp_async_fence();
    cp_async_wait<0>();
    __syncthreads();

    for (int kb = 0; kb < size<2>(tCrA); ++kb) {
      copy(tCsA(_, _, kb), tCrA(_, _, kb));
      copy(tCsB(_, _, kb), tCrB(_, _, kb));
    }
    for (int kb = 0; kb < size<2>(tCrA); ++kb) {
      gemm(mma, tCrA(_, _, kb), tCrB(_, _, kb), tCrC);
    }
    __syncthreads();
  }

  Tensor cC = make_identity_tensor(make_shape(p.M, p.N));
  Tensor gCc = local_tile(cC, cta_tiler, cta_coord, Step<_1, _1, X>{});
  Tensor tCcC = thr_mma.partition_C(gCc);
  for (int i = 0; i < size(tCrC); ++i) {
    float value = tCrC(i);
    if constexpr (Cfg::epilogue == Epilogue::Bias) {
      int n = int(get<1>(tCcC(i)));
      value += static_cast<float>(
          reinterpret_cast<T const*>(p.bias)[n]);
    }
    if constexpr (Cfg::epilogue == Epilogue::Relu) {
      value = value < 0.0f ? 0.0f : value;
    }
    tCgC(i) = value;
  }
}

template <class Cfg>
__global__ __launch_bounds__(detail::kThreads) void pipeline_kernel(
    GemmParams p) {
  using namespace cute;
  using T = typename Cfg::element;
  constexpr int TM = Cfg::TM;
  constexpr int TN = Cfg::TN;
  constexpr int TK = Cfg::TK;
  constexpr int Stages = Cfg::Stages;

  auto prob_shape = make_shape(p.M, p.N, p.K);
  auto dA = make_stride(p.lda, Int<1>{});
  auto dB = make_stride(p.ldb, Int<1>{});
  auto dC = make_stride(p.ldc, Int<1>{});
  auto cta_tiler = make_shape(Int<TM>{}, Int<TN>{}, Int<TK>{});

  Tensor mA = make_tensor(
      make_gmem_ptr(reinterpret_cast<T const*>(p.A)),
      select<0, 2>(prob_shape), dA);
  Tensor mB = make_tensor(
      make_gmem_ptr(reinterpret_cast<T const*>(p.B)),
      select<1, 2>(prob_shape), dB);
  Tensor mC = make_tensor(
      make_gmem_ptr(reinterpret_cast<float*>(p.C)),
      select<0, 1>(prob_shape), dC);

  auto cta_coord = make_coord(blockIdx.x, blockIdx.y, _);
  Tensor gA = local_tile(mA, cta_tiler, cta_coord, Step<_1, X, _1>{});
  Tensor gB = local_tile(mB, cta_tiler, cta_coord, Step<X, _1, _1>{});
  Tensor gC = local_tile(mC, cta_tiler, cta_coord, Step<_1, _1, X>{});

  auto sA_layout = make_layout(
      make_shape(Int<TM>{}, Int<TK>{}, Int<Stages>{}),
      make_stride(Int<TK>{}, Int<1>{}, Int<TM * TK>{}));
  auto sB_layout = make_layout(
      make_shape(Int<TN>{}, Int<TK>{}, Int<Stages>{}),
      make_stride(Int<TK>{}, Int<1>{}, Int<TN * TK>{}));
  extern __shared__ __align__(128) char smem_raw[];
  T* smemA = reinterpret_cast<T*>(smem_raw);
  T* smemB = smemA + cosize(sA_layout);
  Tensor sA = make_tensor(make_smem_ptr(smemA), sA_layout);
  Tensor sB = make_tensor(make_smem_ptr(smemB), sB_layout);

  TiledCopy copy_op = detail::tiled_copy();
  ThrCopy thr_copy = copy_op.get_slice(threadIdx.x);
  Tensor tAgA = thr_copy.partition_S(gA);
  Tensor tAsA = thr_copy.partition_D(sA);
  Tensor tBgB = thr_copy.partition_S(gB);
  Tensor tBsB = thr_copy.partition_D(sB);

  auto K_PIPE_MAX = size<3>(tAsA);
  int k_tile_count = size<3>(tAgA);
  int k_tile_next = 0;
  for (int k_pipe = 0; k_pipe < K_PIPE_MAX - 1; ++k_pipe) {
    copy(copy_op, tAgA(_, _, _, k_tile_next), tAsA(_, _, _, k_pipe));
    copy(copy_op, tBgB(_, _, _, k_tile_next), tBsB(_, _, _, k_pipe));
    cp_async_fence();
    --k_tile_count;
    if (k_tile_count > 0) {
      ++k_tile_next;
    }
  }

  TiledMMA mma = detail::tiled_mma();
  ThrMMA thr_mma = mma.get_slice(threadIdx.x);
  Tensor tCsA = thr_mma.partition_A(sA);
  Tensor tCsB = thr_mma.partition_B(sB);
  Tensor tCgC = thr_mma.partition_C(gC);
  Tensor tCrA = thr_mma.make_fragment_A(tCsA(_, _, _, 0));
  Tensor tCrB = thr_mma.make_fragment_B(tCsB(_, _, _, 0));
  Tensor tCrC = thr_mma.make_fragment_C(tCgC);
  clear(tCrC);

  int smem_pipe_read = 0;
  int smem_pipe_write = K_PIPE_MAX - 1;
  Tensor tCsA_p = tCsA(_, _, _, smem_pipe_read);
  Tensor tCsB_p = tCsB(_, _, _, smem_pipe_read);
  auto K_BLOCK_MAX = size<2>(tCrA);

  if (K_BLOCK_MAX > 1) {
    cp_async_wait<K_PIPE_MAX - 2>();
    __syncthreads();
    copy(tCsA_p(_, _, Int<0>{}), tCrA(_, _, Int<0>{}));
    copy(tCsB_p(_, _, Int<0>{}), tCrB(_, _, Int<0>{}));
  }

  while (k_tile_count > -(K_PIPE_MAX - 1)) {
    for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
      if (k_block == K_BLOCK_MAX - 1) {
        tCsA_p = tCsA(_, _, _, smem_pipe_read);
        tCsB_p = tCsB(_, _, _, smem_pipe_read);
        cp_async_wait<K_PIPE_MAX - 2>();
        __syncthreads();
      }
      auto k_block_next = (k_block + 1) % K_BLOCK_MAX;
      copy(tCsA_p(_, _, k_block_next), tCrA(_, _, k_block_next));
      copy(tCsB_p(_, _, k_block_next), tCrB(_, _, k_block_next));
      if (k_block == 0) {
        copy(copy_op, tAgA(_, _, _, k_tile_next),
             tAsA(_, _, _, smem_pipe_write));
        copy(copy_op, tBgB(_, _, _, k_tile_next),
             tBsB(_, _, _, smem_pipe_write));
        cp_async_fence();
        --k_tile_count;
        if (k_tile_count > 0) {
          ++k_tile_next;
        }
        smem_pipe_write = smem_pipe_read;
        ++smem_pipe_read;
        smem_pipe_read =
            smem_pipe_read == K_PIPE_MAX ? 0 : smem_pipe_read;
      }
      gemm(mma, tCrA(_, _, k_block), tCrB(_, _, k_block), tCrC);
    }
  }

  Tensor cC = make_identity_tensor(make_shape(p.M, p.N));
  Tensor gCc = local_tile(cC, cta_tiler, cta_coord, Step<_1, _1, X>{});
  Tensor tCcC = thr_mma.partition_C(gCc);
  for (int i = 0; i < size(tCrC); ++i) {
    float value = tCrC(i);
    if constexpr (Cfg::epilogue == Epilogue::Bias) {
      int n = int(get<1>(tCcC(i)));
      value += static_cast<float>(
          reinterpret_cast<T const*>(p.bias)[n]);
    }
    if constexpr (Cfg::epilogue == Epilogue::Relu) {
      value = value < 0.0f ? 0.0f : value;
    }
    tCgC(i) = value;
  }
}

template <class Cfg>
bool launch(GemmParams const& p, cudaStream_t stream) {
  using namespace cute;
  static_assert(
      std::is_same<typename Cfg::element, cutlass::half_t>::value,
      "ka S1 supports cutlass::half_t only");
  constexpr bool valid_stages = Cfg::Stages >= 1 && Cfg::Stages <= 6;
  constexpr bool valid_tile =
      Cfg::TM > 0 && Cfg::TN > 0 && Cfg::TK > 0 &&
      Cfg::TM % 16 == 0 && Cfg::TN % 8 == 0 && Cfg::TK % 16 == 0;
  if constexpr (!valid_stages) {
    std::fprintf(stderr, "ka: Stages must be in [1,6]\n");
    return false;
  } else if constexpr (!valid_tile) {
    std::fprintf(
        stderr,
        "ka: invalid tile, atom requires TM%%16==0, TN%%8==0, "
        "TK%%16==0\n");
    return false;
  } else if constexpr (detail::kThreads % 32 != 0) {
    std::fprintf(stderr, "ka: block size must be 32 * warps\n");
    return false;
  } else {
    if (p.A == nullptr || p.B == nullptr || p.C == nullptr ||
        p.M <= 0 || p.N <= 0 || p.K <= 0 ||
        p.lda < p.K || p.ldb < p.K || p.ldc < p.N ||
        p.lda % 8 != 0 || p.ldb % 8 != 0 || p.ldc % 4 != 0) {
      std::fprintf(stderr, "ka: invalid pointers or strides\n");
      return false;
    }
    if (p.M % Cfg::TM != 0 || p.N % Cfg::TN != 0 ||
        p.K % Cfg::TK != 0) {
      std::fprintf(
          stderr, "ka: M/N/K must be divisible by TM/TN/TK\n");
      return false;
    }
    dim3 block(detail::kThreads);
    dim3 grid(
        (p.M + Cfg::TM - 1) / Cfg::TM,
        (p.N + Cfg::TN - 1) / Cfg::TN);
    auto sA_layout = [&]() {
      if constexpr (Cfg::Stages == 1) {
        return make_layout(
            make_shape(Int<Cfg::TM>{}, Int<Cfg::TK>{}),
            make_stride(Int<Cfg::TK>{}, Int<1>{}));
      } else {
        return make_layout(
            make_shape(Int<Cfg::TM>{}, Int<Cfg::TK>{},
                       Int<Cfg::Stages>{}),
            make_stride(Int<Cfg::TK>{}, Int<1>{},
                        Int<Cfg::TM * Cfg::TK>{}));
      }
    }();
    auto sB_layout = [&]() {
      if constexpr (Cfg::Stages == 1) {
        return make_layout(
            make_shape(Int<Cfg::TN>{}, Int<Cfg::TK>{}),
            make_stride(Int<Cfg::TK>{}, Int<1>{}));
      } else {
        return make_layout(
            make_shape(Int<Cfg::TN>{}, Int<Cfg::TK>{},
                       Int<Cfg::Stages>{}),
            make_stride(Int<Cfg::TK>{}, Int<1>{},
                        Int<Cfg::TN * Cfg::TK>{}));
      }
    }();
    size_t smem_bytes =
        (size_t(cosize(sA_layout)) + size_t(cosize(sB_layout))) *
        sizeof(typename Cfg::element);
    if constexpr (Cfg::Stages == 1) {
      if (smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(
            stage1_kernel<Cfg>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            int(smem_bytes));
      }
      stage1_kernel<Cfg><<<grid, block, smem_bytes, stream>>>(p);
    } else {
      if (smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(
            pipeline_kernel<Cfg>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            int(smem_bytes));
      }
      pipeline_kernel<Cfg><<<grid, block, smem_bytes, stream>>>(p);
    }
    return cudaGetLastError() == cudaSuccess;
  }
}

}  // namespace ka
