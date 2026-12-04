# mbarrier_pipeline_synchronization

## Overview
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

Source anchor: CUDA C++ Programming Guide §10.28 "Asynchronous Data Copies using cuda::pipeline". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/pipeline/sm90_pipeline.hpp`.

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
// Multi-stage cp.async pipeline synchronized with cuda::pipeline (mbarrier).
// Compile with -arch=sm_80 or higher (cp.async + mbarrier).
#include <cuda/pipeline>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

constexpr int STAGES = 4;    // pipeline depth (stages in flight)
constexpr int TILE   = 1024; // floats per stage

__global__ void staged_scale(float* __restrict__ out,
                             const float* __restrict__ in,
                             int num_tiles) {
    __shared__ __align__(16) float buf[STAGES][TILE];
    __shared__ cuda::pipeline_shared_state<cuda::thread_scope_block, STAGES> state;

    auto block = cg::this_thread_block();
    auto pipe  = cuda::make_pipeline(block, &state);

    // Prologue: submit the first STAGES tiles; every block thread participates.
    for (int s = 0; s < STAGES && s < num_tiles; ++s) {
        pipe.producer_acquire();
        cuda::memcpy_async(block, buf[s], in + s * TILE,
                           sizeof(float) * TILE, pipe);
        pipe.producer_commit();
    }

    for (int t = 0; t < num_tiles; ++t) {
        const int s = t % STAGES;

        // Waits on the stage mbarrier: all cp.async copies of this stage are
        // complete and visible to the block.
        pipe.consumer_wait();

        for (int i = threadIdx.x; i < TILE; i += blockDim.x)
            out[t * TILE + i] = buf[s][i] * 2.0f;

        // consumer_wait tracks copy completion only; this barrier ensures all
        // threads finished reading before the stage is refilled.
        __syncthreads();
        pipe.consumer_release();

        const int next = t + STAGES;
        if (next < num_tiles) {
            pipe.producer_acquire();
            cuda::memcpy_async(block, buf[next % STAGES], in + next * TILE,
                               sizeof(float) * TILE, pipe);
            pipe.producer_commit();
        }
    }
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
