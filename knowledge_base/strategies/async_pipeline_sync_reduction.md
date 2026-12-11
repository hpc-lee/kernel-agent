# async_pipeline_sync_reduction

## Overview
- Target architecture: all
- Bottleneck type: synchronization overhead (replacing __syncthreads() spin barriers with mbarrier phase synchronization)

## Principle

In producer-consumer kernels (warp specialization, asynchronous data pipelines), the traditional approach uses `__syncthreads()` as a whole-block barrier: every thread waits for the slowest thread, wasting cycles while spinning.

The memory barrier (mbarrier) and `cuda::pipeline` introduced with sm_80 provide finer-grained **phase synchronization**:
- **mbarrier**: a lightweight arrive-wait synchronization primitive with a count. Producers increment the count by arriving; consumers wait until the count reaches the expected value.
- **cuda::pipeline**: libcu++'s pipeline synchronization wrapper. It organizes the completion of asynchronous operations such as `cp.async` into pipeline stages, so a consumer only waits for the specific stage it needs instead of for all producers.

Compared with `__syncthreads()`, mbarrier/pipeline has the following advantages:
- Only the consumers that actually need the data block; producers can proceed to the next step
- Supports fine-grained, stage-level waiting (wait for the first N stages, not the whole block)
- In warp specialization, a consumer warpgroup waits precisely for the data it needs, while a producer warpgroup keeps loading without being blocked

## Applicable Scenarios

- Producer-consumer patterns (warp specialization, asynchronous data pipelines)
- Code currently using `__syncthreads()` for production-consumption synchronization with high sync overhead
- Multi-stage pipelined kernels using `cp.async`
- Memory-intensive tiled algorithms such as GEMM, attention, and convolution

## Implementation Notes

1. Confirm the target architecture is sm_80+ for hardware mbarrier support (cuda::pipeline works from CC 7.0 with the software-emulated memcpy_async path)
2. Use `cuda::pipeline` (from `<cuda/pipeline>`) or a barrier primitive:
   - High level: `cuda::pipeline` provides producer/consumer abstractions; recommended
   - Low level: `cuda::barrier` (from `<cuda/barrier>`) or inline PTX `mbarrier.init/arrive/try_wait`; the old `__mbarrier_*` awbarrier API is deprecated
3. Pipeline mode:
   - Producer threads call `pipeline.producer_acquire()` to get a stage, copy the data, then call `pipeline.producer_commit()`
   - Consumer threads call `pipeline.consumer_wait()` to wait for the data to be ready, then `pipeline.consumer_release()` when done
4. Mbarrier mode:
   - Initialize: `mbarrier.init` with the expected arrival count
   - Producer: `mbarrier.arrive`
   - Consumer: `mbarrier.try_wait.parity` on the phase the stage belongs to
5. Combine with `cp.async`: the async copies' completion is tracked by the mbarrier/pipeline
6. Use a multi-stage pipeline (2-4 stages) to balance latency hiding against resource usage
7. Note that per-thread waits (e.g., `__pipeline_wait_prior`) do not make other threads' shared memory writes visible; a block-level barrier or an mbarrier-protected stage hand-off is still needed for cross-thread visibility
8. Multi-stage pipelines can size their shared state with `cuda::pipeline_shared_state<cuda::thread_scope_block, Stages>`; keep 2-4 stages in flight so latency hiding is balanced against shared-memory use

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
#include <cuda_pipeline.h>

// Scenario: cp.async multi-stage pipeline using the low-level memcpy_async API
// in place of __syncthreads() spin barriers
//
// Original: two __syncthreads() per k-tile (one after the load, one after the compute)
// Optimized: each thread waits only until the copy groups it needs have completed;
//            one block-wide barrier per tile (instead of two) makes the tile visible to all threads

#define STAGES 4
#define TM 16
#define TN 16
#define TK 16

// __pipeline_memcpy_async accepts only 4, 8 or 16 bytes per call. A tile copy must be
// split into 16-byte (float4) chunks plus a 4-byte tail — passing the whole tile size
// (e.g. sizeof(float) * TM * TK = 1024) is illegal and fails at launch.
__device__ inline void copy_async_tile(float* dst, const float* src, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) __pipeline_memcpy_async(dst + i, src + i, 16);
    for (; i < n; ++i)         __pipeline_memcpy_async(dst + i, src + i, 4);
}

__global__ void pipelined_gemm(float* C, const float* A, const float* B,
                               int M, int N, int K) {
    extern __shared__ float smem[];

    // Multi-stage pipeline: several tiles of shared memory hold the stages.
    // The __pipeline_* primitives need no explicit initialization - state is
    // per-thread and starts empty. (There is no __pipeline_memcpy_async_init API;
    // the object-oriented interface is cuda::make_pipeline with a
    // cuda::pipeline_shared_state.)

    // Prefetch the first STAGES tiles
    #pragma unroll
    for (int s = 0; s < STAGES; s++) {
        copy_async_tile(smem + (s * 2) * TM * TK,     A + s * TK * M, TM * TK);
        copy_async_tile(smem + (s * 2 + 1) * TK * TN, B + s * TK * N, TK * TN);
        __pipeline_commit();
    }

    float acc = 0.0f;
    for (int k = 0; k < K / TK; k++) {
        // Issue the asynchronous load of the tile STAGES ahead
        if (k + STAGES < K / TK) {
            int next = (k + STAGES) % STAGES;
            copy_async_tile(smem + (next * 2) * TM * TK,     A + (k + STAGES) * TK * M, TM * TK);
            copy_async_tile(smem + (next * 2 + 1) * TK * TN, B + (k + STAGES) * TK * N, TK * TN);
            __pipeline_commit();
        }

        // Wait until this thread's copies for the current tile are complete
        __pipeline_wait_prior(STAGES - 1);

        // Copies issued by other threads must also be complete before the block reads
        // the tile: one __syncthreads() per tile instead of two
        __syncthreads();

        int cur = k % STAGES;
        float* sA = smem + (cur * 2) * TM * TK;
        float* sB = smem + (cur * 2 + 1) * TK * TN;
        for (int i = 0; i < TK; i++) {
            acc += sA[threadIdx.y * TK + i] * sB[i * TN + threadIdx.x];
        }

        // The stage is recycled once STAGES-1 newer groups are in flight; every reader
        // must be done before the next copy_async_tile overwrites it.
        __syncthreads();
    }

    // Write back: the block tile is TM x TN, one element per thread
    C[(blockIdx.y * TM + threadIdx.y) * N + blockIdx.x * TN + threadIdx.x] = acc;
}

// Host launch (illustrative): block = (TM, TN), grid = (N/TN, M/TM),
// dynamic smem = STAGES * (TM*TK + TK*TN) * sizeof(float) = 8 KB for these values.

// Low-level mbarrier usage example (sm_80+)
#include <cuda_awbarrier_primitives.h>

__device__ bool is_producer(int tid) { return tid < 32; }
__device__ void do_work() {}
__device__ void consume_data() {}

__device__ void mbarrier_example(__mbarrier_t* bar) {
    // Initialize once at the start of the kernel (expected arrivals = block size)
    if (threadIdx.x == 0) {
        __mbarrier_init(bar, blockDim.x);
    }
    __syncthreads();

    // Producer threads: do the work, then arrive
    if (is_producer(threadIdx.x)) {
        do_work();
        __mbarrier_arrive(bar);
    }

    // Every waiting thread must obtain a token by arriving. arrive_and_drop
    // also decrements the expected count of the next phase (fine for one-shot use).
    __mbarrier_token_t token = __mbarrier_arrive_and_drop(bar);

    // Consumers spin until the current phase completes (all arrivals counted)
    if (!is_producer(threadIdx.x)) {
        while (!__mbarrier_test_wait(bar, token)) {
            // optionally do useful work while spinning
        }
        consume_data();  // data is ready
    }
}
```

## Caveats

- mbarrier / cuda::pipeline-based hardware acceleration requires sm_80+; compile with `-arch=sm_80` or higher (cuda::pipeline-based memcpy_async itself works from CC 7.0 with software emulation)
- The expected count and the number of arrives must match exactly; a mismatch causes deadlock or premature completion
- `cuda::pipeline` is libcu++'s higher-level, safer wrapper; mbarrier is a low-level primitive that is flexible but error-prone
- The number of pipeline stages is a trade-off: more stages hide latency better but consume more shared memory
- Mind memory ordering and visibility: mbarrier guarantees the arrival ordering; data visibility relies on the release semantics of arrive and the acquire semantics of test_wait (per PTX ISA)
- In warp specialization, make sure the producer and consumer warpgroups properly synchronize their initialization state
- The gain depends on the share of the original synchronization overhead; if `__syncthreads()` is not a bottleneck, migrating to mbarrier/pipeline is not worthwhile

## Runtime Pitfalls

- **Expected-arrival count mismatch** — initializing the mbarrier with blockDim while producer lanes arrive twice (or some lanes never arrive) completes the phase early or never; consumers can read an unfinished tile or the kernel hangs (watchdog may report cudaErrorLaunchTimeout (702)). Fix/check: count exactly one arrival per participant, set expected to that sum, and test a partial final tile.
- **Per-thread wait mistaken for block visibility** — __pipeline_wait_prior orders only the calling thread's copies, so removing __syncthreads lets warps read shared cells written by other threads before their cp.async completed; results vary run to run. Fix/check: keep a block barrier or mbarrier handoff after the wait before consuming the tile.
- **Stage recycled while still in use** — the producer wraps the ring to a buffer its consumer has not released, overwriting live data; output becomes timing-dependent and nondeterministic. Fix/check: honor consumer_release/wait_prior accounting with one commit per stage and test several stage counts.
- **Arrive before the barrier is initialized** — threads reach arrive/test_wait before thread 0 runs __mbarrier_init, so the wait observes a garbage phase or spins forever. Fix/check: follow __mbarrier_init with a block-wide barrier before any arrival.
- **Multi-stage smem not opted in** — STAGES tile buffers exceed the default per-block shared-memory limit and the launch fails with cudaErrorInvalidValue (1). Fix/check: set cudaFuncAttributeMaxDynamicSharedMemorySize and pass the exact STAGES*tile byte count at launch.
- **Hardware mbarrier below sm_80** — a binary built only for newer SMs has no compatible code path on older devices (launch reports no kernel image), and the software-emulated memcpy_async path must be selected. Fix/check: build per-architecture and gate hardware mbarrier use on __CUDA_ARCH__ >= 800.
- `__pipeline_memcpy_async` only accepts 4, 8 or 16 bytes per call. Passing a whole tile
  size (e.g. `sizeof(float) * TM * TK`) fails at launch with `unspecified launch failure`
  (error 719) and no compile-time diagnostic — split the copy into 16-byte chunks.
