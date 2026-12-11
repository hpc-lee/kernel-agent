# warp_specialization

## Overview
- Target architecture: sm_90a+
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
// Warp-specialized GEMM skeleton (sm_90+, mbarrier + TMA sketch)
// __mbarrier_t / __mbarrier_init / __mbarrier_arrive / __mbarrier_test_wait
// come from <cuda_awbarrier_primitives.h> (the C-like primitives interface to
// cuda::barrier, CUDA C++ Programming Guide §10.26.8)
#include <cuda_awbarrier_primitives.h>

#define NUM_STAGES 4
#define BLOCK_M 128
#define BLOCK_N 128
#define BLOCK_K 64
#define PRODUCER_WARPS 1
#define CONSUMER_WARPS 7

__global__ void warp_specialized_gemm(
    const half* __restrict__ A,
    const half* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
) {
    __shared__ half sA[NUM_STAGES][BLOCK_K][BLOCK_M];
    __shared__ half sB[NUM_STAGES][BLOCK_K][BLOCK_N];

    // one mbarrier per stage tracking data readiness
    __shared__ __mbarrier_t ready_bar[NUM_STAGES];

    int warp_id = threadIdx.x / 32;
    bool is_producer = (warp_id < PRODUCER_WARPS);
    bool is_consumer = !is_producer;

    // initialize the mbarriers
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int s = 0; s < NUM_STAGES; s++) {
            __mbarrier_init(&ready_bar[s], PRODUCER_WARPS * 32);
        }
    }
    __syncthreads();

    int k_tiles = (K + BLOCK_K - 1) / BLOCK_K;

    if (is_producer) {
        // === Producer warps: issue TMA loads ===
        int stage = 0;
        for (int k = 0; k < k_tiles; k++) {
            // Wait for the consumer to release this stage
            // (sketch: in practice another barrier set is needed)
            // wait_for_empty(stage);

            // Asynchronously load the A tile into sA[stage] via TMA
            // cp.async.bulk.tensor with mbarrier completion
            // asm volatile("cp.async.bulk.tensor...");
            // ... a real TMA operation needs a tensor map descriptor

            // The TMA hardware arrives on the ready barrier when done
            // (TMA can write the mbarrier directly; no software arrive needed)
            // __mbarrier_arrive(&ready_bar[stage]);

            stage = (stage + 1) % NUM_STAGES;
        }
        // leave barrier participation early
        if (threadIdx.x == 0) {
            #pragma unroll
            for (int s = 0; s < NUM_STAGES; s++) {
                // notify consumers that no more data is coming
            }
        }
    }

    if (is_consumer) {
        // === Consumer warps: dedicated Tensor Core computation ===
        int stage = 0;
        for (int k = 0; k < k_tiles; k++) {
            // wait for the current stage's data to be ready
            __mbarrier_token_t token = __mbarrier_arrive(&ready_bar[stage]);
            while (!__mbarrier_test_wait(&ready_bar[stage], token)) {
                // busy-wait or do other useful work
            }

            // __syncthreads() or block-level synchronization
            // run the MMA on sA[stage] / sB[stage]
            compute_mma(sA[stage], sB[stage], ...);

            // notify the producer that this stage is consumed (sketch)
            // signal_empty(stage);

            stage = (stage + 1) % NUM_STAGES;
        }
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
