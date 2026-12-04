# mbarrier_pipeline_synchronization

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: sm_80+ (Ampere and newer)
- Bottleneck type: memory latency / synchronization overhead

## Principle

In tiled + pipelined kernels, the traditional approach uses `__syncthreads()`
to make shared memory data visible to the whole thread block. But `__syncthreads()` is a
**whole-block barrier** - it requires every warp in the block to arrive before any can
continue, which has two problems in a pipelined setting:

1. **Over-synchronization**: only some warps may be waiting for a given tile of data; the other
   warps could proceed, but `__syncthreads()` holds everyone back
2. **Synchronization instruction overhead**: `__syncthreads()` itself has latency that is not
   negligible in short loops

**mbarrier (memory barrier)** is a hardware primitive introduced with sm_80 that provides a
lighter-weight, finer-grained synchronization mechanism:
- An arrive/wait pattern based on a **phase counter**: producer threads `arrive`, consumer threads
  `wait`, with no whole-block rendezvous required
- **`cuda::pipeline`** (provided by libcu++) is a high-level wrapper around mbarrier that combines
  the asynchronous copies of `cp.async` with mbarrier synchronization into a type-safe pipeline API
- mbarrier supports warp-level or even thread-level fine-grained synchronization, reducing unnecessary waiting
- Used with `cp.async`, the `cp.async` operation automatically `arrive`s at the mbarrier when it
  completes; the consumer can use the data after `wait`, with no extra `__syncthreads()`

This greatly reduces the synchronization overhead of multi-stage pipelines and is the standard
synchronization method in modern high-performance GEMM and convolution kernels.

## Applicable Scenarios

- Kernels already using `cp.async` + multi-stage pipelines (see multi_stage_software_pipeline)
- Currently using `__syncthreads()` for pipeline stage synchronization and looking to cut synchronization overhead further
- sm_80+ architectures (Ampere, Ada Lovelace, Hopper, etc.)
- NCU shows a high `barrier` stall share, or `__syncthreads()` has become the bottleneck
- Producer-consumer patterns: some warps/threads load data while others compute

## Implementation Notes

1. **Confirm the target architecture is sm_80+**; architectures below sm_80 do not support mbarrier or `cp.async`.
2. **Choose the API level**:
   - **High level: `cuda::pipeline`** (recommended): from the `<cuda/pipeline>` header; type-safe and
     manages mbarrier automatically. Suitable for most scenarios.
   - **Low level: mbarrier PTX / intrinsics**: operate on `mbarrier.arrive` / `mbarrier.try_wait` directly;
     more flexible but error-prone. Suitable for special optimizations.
3. **Basic `cuda::pipeline` usage**:
   - `pipeline.producer_acquire()` acquires a producer-side token
   - issue the `cp.async` copy (or another asynchronous operation)
   - `pipeline.producer_commit()` commits the current stage
   - `pipeline.consumer_wait()` waits for the earliest outstanding stage to complete
   - `pipeline.consumer_release()` releases the consumer side
4. **Multi-stage pipelines**: the stage count is set through the pipeline's shared state
   (e.g., `cuda::pipeline_shared_state<cuda::thread_scope_block, 4>`), i.e., at most 4 stages
   in flight at once.
5. **Thread cluster / TMA extensions (sm_90+)**: on Hopper, mbarrier is further extended to
   support thread clusters and TMA (Tensor Memory Accelerator), but the core arrive/wait pattern
   is unchanged.

## Code Example

```cuda
// Example: multi-stage GEMM synchronization with cuda::pipeline + cp.async
#include <cuda/pipeline>
#include <cuda/barrier>
#include <cooperative_groups.h>

#define TILE_M 128
#define TILE_N 128
#define TILE_K 32
#define STAGES 4

// Simplified version: shows the core mbarrier / pipeline synchronization pattern
__global__ void gemm_mbarrier_pipeline(float* C, const float* A, const float* B,
                                       int M, int N, int K) {
    __shared__ float sA[STAGES][TILE_M][TILE_K];
    __shared__ float sB[STAGES][TILE_K][TILE_N];

    // One pipeline object per block, managing STAGES stages
    __shared__ cuda::pipeline_shared_state<cuda::thread_scope_block, STAGES> pipe_state;
    cuda::pipeline<cuda::thread_scope_block> pipe =
        cuda::make_pipeline(cooperative_groups::this_thread_block(), &pipe_state);

    int tid = threadIdx.x;
    int num_loading_threads = ...;  // number of threads responsible for loading

    // ===== Pipeline prologue: load the first STAGES tiles =====
    #pragma unroll
    for (int s = 0; s < STAGES; s++) {
        // Producer phase: acquire a token, issue cp.async, commit
        auto token = pipe.producer_acquire();
        if (tid < num_loading_threads) {
            cp_async_load_tile(sA[s], A, s * TILE_K);
            cp_async_load_tile(sB[s], B, s * TILE_K);
        }
        // cp.async arrive at the pipeline's mbarrier automatically on completion
        pipe.producer_commit();
    }

    int k_tiles = K / TILE_K;
    for (int k = 0; k < k_tiles; k++) {
        // ===== Consumer: wait for stage k to be ready =====
        // cuda::pipeline tracks the completion state of each stage internally via mbarrier
        auto token = pipe.consumer_wait();

        // Compute tile k (sA[k % STAGES], sB[k % STAGES] are ready)
        compute_tile(sA[k % STAGES], sB[k % STAGES]);

        // Release the consumer token (this stage's shared memory can be overwritten now)
        pipe.consumer_release();

        // ===== Producer: start loading stage k + STAGES =====
        if (k + STAGES < k_tiles) {
            auto ptoken = pipe.producer_acquire();
            if (tid < num_loading_threads) {
                int next_stage = (k + STAGES) % STAGES;
                cp_async_load_tile(sA[next_stage], A, (k + STAGES) * TILE_K);
                cp_async_load_tile(sB[next_stage], B, (k + STAGES) * TILE_K);
            }
            pipe.producer_commit();
        }
    }
}

// Example: direct low-level mbarrier usage
// The mbarrier object is 8-byte aligned storage in shared memory
__shared__ alignas(8) uint64_t bar;

__device__ void init_mbarrier(int expected_count) {
    // Shared-memory address of the mbarrier (32-bit)
    uint32_t bar_addr = __cvta_generic_to_shared(&bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(bar_addr), "r"(expected_count));
}

__device__ void producer_phase() {
    // The producer arrives after finishing its work (cp.async can also arrive
    // automatically on completion; here the arrive is explicit)
    uint32_t bar_addr = __cvta_generic_to_shared(&bar);
    asm volatile(
        "{\n"
        ".reg .b64 state;\n"
        "mbarrier.arrive.shared::cta.b64 state, [%0];\n"
        "}\n"
        :: "r"(bar_addr) : "memory");
}

__device__ void consumer_phase(int expected_parity) {
    // The consumer polls the mbarrier phase counter until the expected parity
    // is reached; while the phase is incomplete, the thread releases its
    // execution slot
    uint32_t bar_addr = __cvta_generic_to_shared(&bar);
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "waitLoop:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra waitLoop;\n"
        "}\n"
        :: "r"(bar_addr), "r"(expected_parity) : "memory");
}
```

## Caveats

- **Architecture limitation**: mbarrier is an sm_80+ feature; compilation requires `-arch=sm_80` or higher.
  Architectures below sm_80 fall back to a `__syncthreads()`-based scheme.
- **`cuda::pipeline` works with `cp.async`**: the pipeline API is designed for use with `cp.async`.
  If you are not doing asynchronous copies, a plain barrier may be simpler.
- **Scope**: mbarrier has different scopes (thread_block, thread_cluster, grid). The block scope is the
  most common; the cluster scope requires sm_90+ thread cluster support.
- **Correctness guarantees**:
  - The producer must `commit` only after all asynchronous operations are issued
  - The consumer must read shared memory only after `wait` returns
  - The consumer must `release` before the producer can overwrite that stage's data
- **Relationship to `__syncthreads`**: mbarrier is not a complete replacement for `__syncthreads`.
  Use `__syncthreads` where whole-block synchronization is needed (e.g., guaranteeing shared memory
  read/write ordering before and after compute); mbarrier is mainly for fine-grained synchronization
  between pipeline stages.
- **Performance tuning**: the number of stages (pipeline depth) must be tuned against the
  compute/load ratio. Too few stages under-hide latency; too many stages consume too much shared memory.

## Runtime Pitfalls

- **Mismatched expected arrival count** — If the count passed to `mbarrier.init` does not match the number of `arrive` operations (for example the set of loading threads changes), the phase either never completes and the consumer spins until cudaErrorLaunchTimeout (702), or completes early and the consumer reads a partial tile. Fix/check: derive the count from the actual participating threads and keep it constant across stages.
- **Barrier used before initialization is visible** — Initializing the mbarrier in one thread without a following `__syncthreads()` (or `fence.mbarrier_init`) lets other warps arrive or wait on an uninitialized barrier, causing lost arrivals, stalls, or undefined behavior. Fix/check: initialize once, then issue `__syncthreads()` before any arrive or wait.
- **Wrong phase parity tracking** — Reusing a stage without flipping the expected parity (or flipping it per loop iteration rather than per completed phase) makes `try_wait.parity` pass on stale data or block one phase too long, giving silent wrong results or a stall. Fix/check: keep one phase bit per stage and toggle it exactly once per completed wait.
- **Producer overwrites a stage still being consumed** — Issuing the next `cp.async` into a buffer before the consumer releases it races the load against the compute and produces nondeterministic tiles. Fix/check: release the consumer token only after all reads of that stage finish, and acquire producer-side before issuing the copy.
- **Commit before all copies are issued** — Calling `producer_commit()` before the last `cp.async` for a stage lets the mbarrier signal completion while part of the tile is still in flight, so compute runs on partial data. Fix/check: issue every copy for the stage, then commit exactly once.
- **mbarrier PTX on a pre-sm_80 target** — `mbarrier.*` and `cp.async` PTX do not assemble for older architectures, and a binary without an sm_80 image fails to launch on an older device (cudaErrorInvalidDeviceFunction (98) when launched through a function pointer). Fix/check: guard with `__CUDA_ARCH__ >= 800` and provide a `__syncthreads()` fallback path.

## References

- CUDA C++ Programming Guide §10.28 "Asynchronous Data Copies using cuda::pipeline" (§10.28.1 "Single-Stage", §10.28.2 "Multi-Stage")
- CUDA C++ Programming Guide §10.26 "Asynchronous Barrier" (`cuda::barrier` / mbarrier)
- PTX ISA: `mbarrier.init`, `mbarrier.arrive`, `mbarrier.try_wait`, `mbarrier.complete_tx` instructions
- libcu++ documentation: `cuda::pipeline`, `cuda::barrier`
- CUTLASS: `include/cute/arch/copy_sm80.hpp` (cp.async copy traits) and the pipeline iterator implementations
- NVIDIA Hopper Tuning Guide: Thread Block Clusters + TMA + mbarrier used together
