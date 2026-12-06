# warp_specialization

## Overview
- Target architecture: sm_90+ (Hopper and Blackwell, paired with TMA and mbarrier; on sm_80 a software-simulated barrier pattern is possible)
- Bottleneck type: compute throughput / latency overlap (loads and compute contend for the same instruction slots in one warp)

## Principle

In a traditional GEMM pipeline, every warp both loads data from global memory (TMA / cp.async)
and performs Tensor Core computation. These two kinds of operations compete for the same warp's
instruction issue slots, and load latency slows down the compute rhythm.

**Warp specialization** splits the warps of a CTA into two groups:
- **Producer warps**: dedicated to moving data from global memory to shared memory via TMA
  (`cp.async.bulk.tensor`) or `cp.async`
- **Consumer warps**: dedicated to Tensor Core MMA computation (`mma.sync` or
  `wgmma.mma_async`)

The two groups synchronize through **mbarrier (memory barrier)**:
- When a producer finishes loading a tile, it performs `arrive` on the mbarrier
- A consumer waits until the mbarrier's arrive count reaches the threshold, then starts computing
- After finishing, the consumer notifies the producer to release the buffer (via another barrier
  set or tokens)

The core benefit of warp specialization is **complete overlap of compute and loads**: while the
consumers compute, the producers are already loading the next tile; the producers' load latency is
fully hidden behind the consumers' compute. At the same time, each group's code path is simpler
and shorter, which helps the compiler and the scheduler.

## Applicable Scenarios

- High-performance GEMM / convolution / attention on sm_90+ (H100/H200/B100/B200)
- Already using a multi-stage pipeline but still not fully hiding memory latency
- Instruction mix of loads and compute in the same warp leads to poor scheduling
- Works best with TMA (Tensor Memory Accelerator)
- Production Hopper/Blackwell GEMM kernels use this pattern by default

## Implementation Notes

1. Partition producer / consumer warps:
   - Producers: usually 1-2 warps (TMA has little software overhead; a few warps can saturate
     the bandwidth)
   - Consumers: all remaining warps do the compute
   - Total warps = producer_warps + consumer_warps
2. Synchronize with mbarrier (sm_80+):
   - `__mbarrier_init()` initializes the barrier with the expected arrival count
   - Producer: `__mbarrier_arrive()` to arrive
   - Consumer: `__mbarrier_test_wait()` or `mbarrier.try_wait()` to wait
   - Combine with the mbarrier completion notification of `cp.async.bulk.tensor`
3. Multi-stage buffers + ping-pong:
   - Allocate N buffer stages in shared memory (usually 3-5)
   - Producers fill in order; consumers consume in order
   - Each stage has its own mbarrier (or a phase bit)
4. Producer warp's job:
   - Issue asynchronous copies via TMA (`cp.async.bulk.tensor`)
   - Track each stage's state (filling / ready / consumed)
   - Manage the TMA descriptor (tensor map)
5. Consumer warp's job:
   - Wait on the mbarrier -> data ready -> run the MMA -> release the buffer
   - Internally, further warp tiling + register tiling can be applied
6. Early exit:
   - Once all data is loaded, the producer warps must leave barrier participation
     (`mbarrier.arrive_and_drop()`) so consumers can make progress
   - Consumers exit after processing all buffers

## Code Example

```cuda
// Warp-specialized producer/consumer pipeline. Warp 0 drives the cp.async
// copies; the remaining warps consume the stages. Stage readiness and buffer
// reuse are tracked by the pipeline mbarriers - no __syncthreads() is used in
// the role branches. Compile with -arch=sm_80 or higher (cp.async + mbarrier).
#include <cuda/pipeline>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

constexpr int STAGES           = 4;
constexpr int TILE             = 1024; // floats per stage
constexpr int PRODUCER_THREADS = 32;   // warp 0 produces, the rest consume

// Launch with a block size that is a multiple of 32 and > PRODUCER_THREADS.
// out[] receives one partial sum per consumer thread.
__global__ void warp_specialized_stream(const float* __restrict__ in,
                                        float* __restrict__ out,
                                        int num_tiles) {
    __shared__ __align__(16) float buf[STAGES][TILE];
    __shared__ cuda::pipeline_shared_state<cuda::thread_scope_block, STAGES> state;

    auto block = cg::this_thread_block();
    // Partition: PRODUCER_THREADS producers, blockDim.x - 32 consumers.
    auto pipe  = cuda::make_pipeline(block, &state, size_t(PRODUCER_THREADS));

    if (threadIdx.x < PRODUCER_THREADS) {
        auto producers = cg::tiled_partition<PRODUCER_THREADS>(block);
        for (int t = 0; t < num_tiles; ++t) {
            pipe.producer_acquire();   // wait until consumers released the stage
            cuda::memcpy_async(producers, buf[t % STAGES], in + t * TILE,
                               sizeof(float) * TILE, pipe);
            pipe.producer_commit();    // arrive on the stage mbarrier
        }
    } else {
        float total = 0.f;
        for (int t = 0; t < num_tiles; ++t) {
            pipe.consumer_wait();      // mbarrier phase wait: stage data ready
            const float* s = buf[t % STAGES];
            for (int i = threadIdx.x - PRODUCER_THREADS; i < TILE;
                 i += blockDim.x - PRODUCER_THREADS)
                total += s[i] * s[i];
            pipe.consumer_release();   // stage is free for the producer
        }
        out[threadIdx.x - PRODUCER_THREADS] = total;
    }
}
```

## Caveats

- **Architecture requirements**: the PTX mbarrier instructions require sm_80+; on sm_80 a
  `cuda::barrier`-based producer/consumer pattern can be simulated, but without the TMA-accelerated
  producer the gains are limited. TMA itself requires sm_90+.
- **Warp count ratio**: too many producer warps waste compute resources; too few starve the
  consumers; 1-2 producer warps are usually enough (TMA is a hardware engine with little
  software overhead)
- **Correct barrier counts**: the mbarrier's expected arrival count must exactly match the
  number of arriving threads, otherwise the wait hangs forever
- **Early exit handling**: after loading everything, producers must `arrive_and_drop`, otherwise
  consumers wait forever for an arrive that never comes
- **Shared memory management**: multi-stage buffers plus the producer/consumer shared memory
  layout is complex; plan carefully to avoid overflows and conflicts
- **TMA pairing**: warp specialization plus TMA (`cp.async.bulk.tensor`) is the "golden pair"
  for Hopper GEMM; the combination gives the best results
- Debugging is hard: the producer/consumer async interaction is complex; start from a proven
  warp-specialized pipeline instead of writing from scratch

## Runtime Pitfalls

- **Mismatched mbarrier arrival count** — if `__mbarrier_init` expects a count different from the threads or TMA transactions that actually arrive, consumers spin in `try_wait` until the launch fails with cudaErrorLaunchTimeout (702). Fix/check: initialize each stage barrier from the exact producer participation count and expected transaction bytes.
- **Producer exits without dropping out** — a producer that finishes loading without `mbarrier.arrive_and_drop()` leaves consumers waiting for an arrival that never happens, deadlocking the kernel. Fix/check: drop the barrier on producer exit and keep the final phase satisfiable.
- **Buffer overwritten before consumption** — with only a ready barrier and no empty/consumed barrier, the producer reuses a stage while consumers still read it, silently corrupting tile data. Fix/check: add the reverse barrier set and wait for a stage to be free before the next TMA issue.
- **`__syncthreads()` inside a role branch** — a block-wide barrier called only in the producer or consumer path deadlocks because the other warps never arrive. Fix/check: synchronize roles with mbarriers or named barriers, and keep `__syncthreads()` outside role branches.
- **Barrier phase not tracked** — reusing an mbarrier for the next iteration without flipping or parity-tracking the phase makes `try_wait` succeed immediately on the old phase, so consumers read an incomplete tile. Fix/check: track phase parity per stage or use `cuda::barrier`, whose wait handles the phase.
- **Uninitialized barrier** — issuing TMA or waiting before the initializing thread's `mbarrier.init` and the following `__syncthreads()` leaves the barrier undefined and the kernel hangs. Fix/check: initialize every stage barrier and block-sync before any producer issues a copy.

## References

- CUDA C++ Programming Guide §10.26 "Asynchronous Barrier"
  (`cuda::barrier` API, producer/consumer pattern examples)
- CUDA C++ Programming Guide §10.26.5 "Spatial Partitioning (also known as Warp Specialization)"
  (warp-specialized producer/consumer pattern)
- CUDA C++ Programming Guide §10.27 "Asynchronous Data Copies"
  (`memcpy_async` combined with asynchronous barriers)
- PTX ISA: the `mbarrier` instruction family (`mbarrier.init`, `mbarrier.arrive`,
  `mbarrier.test_wait`)
- PTX ISA: `cp.async.bulk.tensor` instructions (TMA tensor copies; can write the mbarrier directly)
- CUTLASS: `examples/48_hopper_warp_specialized_gemm/`
  (Hopper warp-specialized GEMM example)
- CUTLASS: `include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized.hpp`
  (sm_90 TMA warp-specialized GEMM kernel)
- Source anchor: CUDA C++ Programming Guide §10.26 "Asynchronous Barrier". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized.hpp`.
