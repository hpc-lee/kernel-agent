# cp_async_pipelining

## Overview
- Target architecture: all
- Bottleneck type: memory latency / memory bandwidth (global→shared copy path)

## Principle

The traditional global→shared copy path is: global → register → shared. Every byte passes through the
register file, threads cannot continue computing until the data arrives, and memory latency is fully
exposed.

The `cp.async` instruction family introduced with sm_80 supports **direct asynchronous global→shared
copies** that completely bypass the register file:
- The copy is executed by a dedicated hardware engine and does not occupy thread instruction slots
- Combined with `commit_group` / `wait_group`, other work can proceed while waiting for the copies
- With a multi-stage pipeline, the data loading of stage k+1 fully overlaps the compute of stage k,
  effectively hiding hundreds of cycles of global memory latency

For A100/A40 (sm_80/86) and newer architectures, this is an essential technique for high-performance GEMM.

## Applicable Scenarios

- Iterative blocked algorithms (GEMM, convolution, attention) that load one tile from global to shared
  memory per round
- The kernel is currently memory-latency-bound: NCU shows high Memory Latency / low Compute throughput
- Regular access patterns (contiguous 4/8/16-byte accesses per thread)

## Implementation Notes

1. Confirm the target architecture is sm_80+; on sm_70 only the software-emulated version of
   `cuda::memcpy_async` is available
2. Inline PTX approach:
   - `cp.async.ca.shared.global [dst], [src], 16;` — 16-byte copy (sm_80+)
   - 4/8-byte copies use `cp.async.ca.shared.global [dst], [src], 4/8;`
3. `commit_group;` marks the boundary of a group of copies; `wait_group N;` waits until all but the
   "most recent N groups" of copies complete
4. Build a multi-stage pipeline (usually 3-5 stages):
   ```
   load(tile[0])
   for k in range(K_tiles):
       load(tile[k+stages])          # asynchronously load future tiles
       wait_group(stages-1)          # wait until the current tile is ready
       compute(tile[k])              # compute overlaps with loading
   ```
5. Prefer `cuda::pipeline` (from `<cuda/pipeline>`, provided by libcu++),
   which wraps `cp.async` + barrier into a type-safe API

### CuTe mapping
The call sequence is the same on every architecture; only the atom and the load primitive change. Read the row that matches the compile target - this section is not tied to one GPU.

| Target | Constructible atom (tf32 / fp16) | Load |
| --- | --- | --- |
| sm_80 / sm_86 / sm_89 | SM80_16x8x8_F32TF32TF32F32_TN / SM80_16x8x16_F32F16F16F32_TN | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread, then wait for the pipeline's remaining stages |
| sm_90a | SM90_64x128x8_F32TF32TF32_SS_TN{} / SM90_64x128x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>{} | SM90_TMA_LOAD{} — bulk tensor load with a per-stage mbarrier |
| sm_100a (CUTLASS 3.8+) | SM100_MMA_TF32_SS<float, float, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} / SM100_MMA_F16BF16_SS<half_t, half_t, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} | SM100_TMA_2SM_LOAD |
| sm_120 (CUTLASS 4.x) | SM120_16x8x32_TN<float_e2m1_t, float_e2m1_t, float>{} | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread |

- On every row: build the TiledMMA from the atom, form per-thread shared-memory views (partition_A / partition_B), size the register accumulator with partition_C, then issue the multiply-accumulate through CuTe's gemm.
- If the target has no tensor-core path at all, keep the scalar/vectorized form described above; do not force an atom onto it.
- Scope: this is the CuTe variant; the PTX description above remains authoritative for instruction semantics - do not mix the two.

## Code Example

```cuda
// Three-stage cp.async GEMM pipeline (sm_80+; compile with -arch=sm_80 or higher)
#include <cuda_pipeline.h>

constexpr int BM = 64, BN = 64, BK = 16, STAGES = 3, NT = 256;
constexpr int ROW_STRIDE = NT / BN;               // output rows computed per pass
constexpr int ROWS_PER_THREAD = BM / ROW_STRIDE;  // accumulators per thread

// Cooperative 16-byte cp.async copy of a [rows][cols] tile from a row-major
// matrix with leading dimension ld; cols and ld are multiples of 4 floats and
// the base pointers are 16-byte aligned.
__device__ __forceinline__ void cp_async_tile(float* dst, const float* src,
                                              int ld, int rows, int cols) {
    const int chunks_per_row = cols / 4;
    for (int i = threadIdx.x; i < rows * chunks_per_row; i += blockDim.x) {
        const int r = i / chunks_per_row;
        const int c = (i % chunks_per_row) * 4;
        __pipeline_memcpy_async(dst + r * cols + c, src + r * ld + c, 16);
    }
}

__global__ void __launch_bounds__(NT) gemm_cp_async_pipeline(
    const float* __restrict__ A, const float* __restrict__ B,
    float* __restrict__ C, int N, int K) {
    __shared__ __align__(16) float sA[STAGES][BM][BK];
    __shared__ __align__(16) float sB[STAGES][BK][BN];

    const int k_tiles = K / BK;  // M, N and K are assumed to be tile multiples

    // Prologue: STAGES-1 tiles in flight, one commit group per tile. Always
    // commit (even when the copy is skipped) so the group count stays fixed.
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_tiles) {
            cp_async_tile(&sA[s][0][0], A + blockIdx.y * BM * K + s * BK, K, BM, BK);
            cp_async_tile(&sB[s][0][0], B + s * BK * N + blockIdx.x * BN, N, BK, BN);
        }
        __pipeline_commit();
    }

    const int tx = threadIdx.x % BN;
    const int ty = threadIdx.x / BN;
    float acc[ROWS_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i) acc[i] = 0.0f;

    for (int k = 0; k < k_tiles; ++k) {
        // Refill the slot freed by the previous iteration; commit once per
        // iteration (an empty group completes immediately) in the drain too.
        const int next = k + STAGES - 1;
        if (next < k_tiles) {
            const int ns = next % STAGES;
            cp_async_tile(&sA[ns][0][0], A + blockIdx.y * BM * K + next * BK, K, BM, BK);
            cp_async_tile(&sB[ns][0][0], B + next * BK * N + blockIdx.x * BN, N, BK, BN);
        }
        __pipeline_commit();

        // Tile k is the oldest copy group in flight; the STAGES-1 newer
        // groups (including the drain's empty ones) may stay pending.
        __pipeline_wait_prior(STAGES - 1);
        __syncthreads();  // wait_prior is per-thread; sync exposes the tile to the block

        const int cs = k % STAGES;
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float b = sB[cs][kk][tx];
            #pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; ++i)
                acc[i] += sA[cs][ty + ROW_STRIDE * i][kk] * b;
        }

        __syncthreads();  // every read of stage cs is done; it can be refilled
    }

    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i)
        C[(blockIdx.y * BM + ty + ROW_STRIDE * i) * N + blockIdx.x * BN + tx] = acc[i];
}
```

## Caveats

- Copy sizes must be aligned to 4/8/16 bytes; otherwise fall back to ordinary loads
- `__syncthreads()` or a barrier is required to make the shared memory visible to the whole block
- Multi-stage pipelines increase shared memory usage (one buffer per stage); balance against occupancy
- `cp.async` copies may complete out of order; `wait_group` only guarantees ordering between groups
  (not within a group)
- Compilation requires `-arch=sm_80` or higher; compiling for below sm_80 fails
- Two canonical shapes. Form 1, single-buffer prefetch (RMSNorm): every
  thread issues its cp.async copies for the ENTIRE row up front and waits once; the next
  iteration's loads overlap this iteration's compute through the grid-stride loop, with no
  explicit multi-stage buffering. Form 2, fast path with checked fallback (depthwise conv):
  use 16-byte cp.async chunks ONLY when the tile lies entirely inside the input and
  the geometry is 16B-aligned; route the boundary case to ordinary guarded loads so
  zero-padding semantics survive.

## Runtime Pitfalls

- **Missing barrier after wait_prior** — __pipeline_wait_prior covers only the calling thread's copies, so without __syncthreads other warps read shared memory before their cp.async landed; tiles are partly stale and results vary run to run. Fix/check: barrier after the wait (or use an mbarrier stage handoff) before mma_compute.
- **Prefetch past the end of A/B** — when the K extent does not divide evenly, the k+STAGES prefetch issues cp.async beyond the allocation and the fault surfaces at the wait/sync as cudaErrorIllegalAddress (700). Fix/check: predicate the copy or use cp.async's zero-fill source-size for out-of-range rows.
- **Commit/wait group count mismatch** — issuing two commits per iteration (A and B separately) while waiting with the single-stage argument lets the consumer run before the current tile's copies finish, producing intermittent garbage. Fix/check: count commits per iteration and adjust wait_prior, or batch both copies into one commit.
- **Stage overwritten before consumption** — a ring smaller than the in-flight distance (or an accidental extra commit) lets the producer reuse a stage still being read, making results timing-dependent. Fix/check: keep STAGES at least the in-flight groups plus one and test several stage counts.
- **Dynamic smem opt-in missing** — multi-stage sA/sB buffers exceed the default per-block shared-memory limit and the launch fails with cudaErrorInvalidValue (1). Fix/check: call cudaFuncSetAttribute(cudaFuncAttributeMaxDynamicSharedMemorySize) and pass the exact STAGES*tile bytes.
- **Unsupported cp.async size or alignment** — cp.async requires 4/8/16-byte transfers with matching alignment; an odd slice or misaligned base falls back to slower loads or faults with cudaErrorMisalignedAddress (716). Fix/check: keep rows vector-aligned and split tails into supported sizes.
