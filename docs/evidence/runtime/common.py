"""Shared prelude for on-GPU Code Example checks.

Every harness is compiled as one translation unit: a standard prelude, the
verbatim Code Example from the knowledge base, then the per-document main().
The prelude deliberately pulls in every header any example may rely on; the
examples themselves must stay unchanged.
"""

PRELUDE = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_pipeline.h>
#include <cuda/pipeline>
#include <cuda/barrier>
#include <mma.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
using namespace nvcuda;

static int g_fail = 0;

static void report_maxdiff(const char* label, double maxdiff, double tol) {
    const bool ok = maxdiff <= tol;
    std::printf("%s: maxdiff=%.6g tol=%.6g %s\n",
                label, maxdiff, tol, ok ? "OK" : "BAD");
    if (!ok) g_fail = 1;
}

static int finish_check() {
    std::printf("RESULT: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail;
}

#define CUDA_CHECK(expr)                                                   \
    do {                                                                   \
        cudaError_t e_ = (expr);                                           \
        if (e_ != cudaSuccess) {                                           \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), \
                        __FILE__, __LINE__);                               \
            g_fail = 1;                                                    \
            return finish_check();                                         \
        }                                                                  \
    } while (0)
"""
