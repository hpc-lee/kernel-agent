# sm90_gemm_cpasync_warpspecialized

## Overview
- Members (in application order): cp_async_pipelining -> async_pipeline_sync_reduction -> warp_specialization -> wgmma_async
- Target architecture: sm_90a
- Bottleneck type: compute throughput (Hopper GEMM with a cp.async producer and a warp-specialized wgmma consumer)

## Principle
This is the cp.async variant of the Hopper warp-specialized GEMM, used when TMA is not applicable (small tiles, unaligned strides, or a fallback path). The producer warpgroup issues `cp.async` (with per-tile predicates for M/N/K residue) from global memory into the rank-3 smem stages `(BLK_M, BLK_K, PIPE)`/`(BLK_N, BLK_K, PIPE)` with `PIPE = Stages` (`Stages >= 2`), and hands each stage over with `cp.async.mbarrier.arrive`: the barrier sees one arrival per producer thread after that thread's copies land (plain `cp.async` completes no transaction bytes, so `arrive.expect_tx` would hang the consumer). The pipeline uses mbarrier phase tracking (not the `__syncthreads`-based flow), so producer and consumer progress independently. The consumer warpgroup runs wgmma, but with an asymmetric operand path: the A operand is loaded from smem into registers; a register-level double buffer prefetches the next K-block into A fragments while the current one is consumed. The B operand is first transposed in shared memory into the layout wgmma's smem descriptor expects, because raw cp.async does not transpose, unlike TMA. MMAs are issued per warpgroup with `warpgroup_arrive`/`warpgroup_commit_batch` and `warpgroup_wait<2>` keeps two batches in flight while the consumer wait on the mbarrier gates each new stage.

Runtime traps for THIS combination — the failure rate here is the highest of the three sm_90a
GEMM variants, and the root causes sit in cp.async completion wiring and the smem transpose
path, not in tensor maps:
- **Never arm `expect_tx` for plain `cp.async`**: plain cp.async completes NO transaction
  bytes, so the barrier hangs forever (execution timeout). The completion signal is
  `cp.async.mbarrier.arrive`, and the full-barrier init count must equal the arriving producer
  threads. Alternatively use `__pipeline_commit()` + `__pipeline_wait_prior(0)` and then a
  plain `mbarrier_arrive` per thread, which needs no tx-count at all.
- **Two barrier sets with correct parity**: full-barrier init = PRODUCER_THREADS, empty-barrier
  init = CONSUMER_THREADS; per-barrier phase parity is `(r - 1) & 1` on the producer side and
  `(k / STAGES) & 1` on the consumer side, never a global counter — wrong init counts hang,
  wrong parity races.
- **cp.async group discipline**: issue ALL of a stage's copies, then the per-thread
  `cp.async.mbarrier.arrive` — interleaving the next stage's copies breaks the arrival-count
  accounting and lets the consumer read half-landed data.
- **The B-transpose needs a proxy fence**: the smem-to-smem transpose into the GMMA layout must
  be visible to the async proxy (`fence.proxy.async.shared::cta`) BEFORE `wgmma.mma_async`
  reads it through the smem descriptor — a missing fence is a stale-read race.
- **Release the PREVIOUS stage**: with `warpgroup_wait(2)`, stage `k`'s own batches may still
  read its descriptors — arrive on `empty_bar[(k-1) % STAGES]`, never stage `k`.
- **`setmaxnreg` paired and balanced**: producer `dec` / consumer `inc` deltas must match
  (multiples of 8) — an unbalanced exchange is a launch failure, a top signature here.

## Applicable Scenarios
- the target is sm_90a and TMA is not used for the A operand
- a warp-specialized producer/consumer pipeline is possible
- wgmma is available and the shared-memory operands fit
- K is large enough to amortize pipeline fill

## Implementation Notes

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
// sm_90a cp.async warp-specialized GEMM. 128x128x64 tile, Stages = 3
//   Producer warps (wg 0): cp.async gmem -> smem, mbarrier commit
//   Consumer warps (wg 1): ldmatrix A -> regs, transpose B in smem, wgmma
// Operands must be f16/bf16/tf32-sized for wgmma (there is no f32 wgmma operand
// layout); 3 stages x 3 arrays x 16 KB (f16) = 144 KB > 48 KB static cap, so
// dynamic smem + cudaFuncSetAttribute opt-in is required (see dynamic_smem_opt_in).
extern __shared__ __half smem_h[];
auto sA = reinterpret_cast<__half(*)[BLK_M][BLK_K]>(smem_h);                                     // A in native layout, read via ldmatrix
auto sB = reinterpret_cast<__half(*)[BLK_N][BLK_K]>(smem_h + STAGES*BLK_M*BLK_K);               // B as loaded from gmem
auto gmma_sB = reinterpret_cast<__half(*)[BLK_N][BLK_K]>(smem_h + 2*STAGES*BLK_M*BLK_K);        // B transposed in-place for GMMA

// TWO barrier sets (see sm90_gemm_tma_warpspecialized): one barrier cannot
// serve both producer->consumer and consumer->producer directions.
mbarrier full_bar[STAGES];    // init count = PRODUCER_THREADS (arrival-count based)
mbarrier empty_bar[STAGES];   // init count = CONSUMER_THREADS

// ---------------- PRODUCER ----------------------------------------------------
void producer_cpasync_loop() {
    for (int k = 0; k < K_TILES; ++k) {
        int s = k % STAGES, r = k / STAGES;

        // blocking acquire of the freed stage (skip while stages start empty)
        if (r >= 1) {
            unsigned par = (r - 1) & 1;
            while (!mbarrier_try_wait(empty_bar[s], par)) { }
        }

        cp_async_copy(sA[s], gA + k*BLK_K);   // 16B per thread, predicated
        cp_async_copy(sB[s], gB + k*BLK_K);   // [cp_async_pipelining]

        // Plain cp.async completes NO transaction bytes — arrive.expect_tx would
        // hang the consumer forever. The correct completion signal is
        // cp.async.mbarrier.arrive: the barrier sees one arrival per producer
        // thread AFTER that thread's copies land.
        cp_async_mbarrier_arrive(full_bar[s]);
    }
}

// ---------------- CONSUMER ----------------------------------------------------
void consumer_wgmma_loop() {
    __half rA[K_BLOCK_MAX][...];   // A fragments in registers (RmemA)
    float acc[M][N];
    for (int k = 0; k < K_TILES; ++k) {
        int st = k % STAGES;
        unsigned par = (k / STAGES) & 1;   // per-barrier parity, see tma_warpspecialized
        while (!mbarrier_try_wait(full_bar[st], par)) { }   // [mbarrier_pipeline_synchronization]

        for (int kb = 0; kb < K_BLOCK_MAX; ++kb) {
            ldmatrix(rA[(kb+1) % K_BLOCK_MAX], sA[st], (kb+1) % K_BLOCK_MAX);   // prefetch A
            transpose(sB[st] -> gmma_sB[st], kb);                              // smem->smem transpose of B
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");       // transpose visible to async proxy

            warpgroup_arrive();
            wgmma_mma_async(acc, reg_frag(rA[kb]), smem_desc(gmma_sB[st]), kb, scale);
            warpgroup_commit_batch();
        }
        // 4 batches per tile; wait(2) leaves tile k's last two kb-batches in flight,
        // so every batch of the PREVIOUS tile is drained — release stage (k-1), NOT
        // stage k (its own batches still read gmma_sB via descriptors).
        warpgroup_wait(2);   // [wgmma_async]
        if (k > 0) mbarrier_arrive(empty_bar[(k - 1) % STAGES]);
    }
    warpgroup_wait(0);
    mbarrier_arrive(empty_bar[(K_TILES - 1) % STAGES]);
}
```
