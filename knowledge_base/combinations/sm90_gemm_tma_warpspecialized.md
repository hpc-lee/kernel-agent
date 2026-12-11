# sm90_gemm_tma_warpspecialized

## Overview
- Members (in application order): tma_async_copy -> async_pipeline_sync_reduction -> warp_specialization -> wgmma_async -> register_blocking -> tma_swizzle_bank_conflicts
- Target architecture: sm_90a
- Bottleneck type: compute throughput (Hopper warp-specialized TMA GEMM mainloop)

## Principle
This is the Hopper mainline GEMM: the CTA is split into producer and consumer warp groups, and the two communicate only through mbarrier phase transitions, never `__syncthreads`. At kernel level there is one load warpgroup and the block is sized as `size(TiledMma) + 128` threads, so a 128x128x64 tile uses 8 warps: warpgroup 0 is the producer (warp 0 also handles epilogue loads, warps 1-3 idle on the load path) and warpgroup 1 is the consumer. Only one elected lane issues both TMA loads for A and B per stage, each against the same per-stage mbarrier (`producer_acquire` -> get barrier -> `tma_load` with the multicast mask), so a single phase flip signals that both operands of stage `k` are fully in shared memory. The smem layouts are rank-3 `(BLK_M, BLK_K, PIPE)`/`(BLK_N, BLK_K, PIPE)` with `PIPE = Stages` (Stages >= 2), and the swizzle pattern is baked into the smem layout atom that TMA writes directly, so the consumer's GMMA reads are bank-conflict-free with zero software overhead (`tma_swizzle_bank_conflicts`). The consumer warpgroup computes with `wgmma.mma_async`: A/B are smem descriptors, each `wgmma` call issues a warpgroup-level MMA, and the arrive/commit operations group all K-blocks of one stage into one GMMA batch. After `wgmma_commit` the consumer waits with one MMA batch in flight (`wgmma_wait(1)`) and releases the PREVIOUS stage, not the current one: the batch still in flight is this tile's and still reads sA/sB through the descriptors, so releasing the current stage would let the producer TMA-overwrite it mid-read  - the pipeline depth (Stages) and the in-flight-MMA count (1) jointly bound how many stages stay live.

Compile correctness traps for THIS combination — the skeleton is illustrative pseudocode whose
helper names do not exist in a naked kernel; start from a complete verified kernel and copy its
mbarrier / bulk-tensor PTX helpers verbatim:
1. **48 KB static smem cap.** `ptxas error: Entry function '...' uses too much shared data
   (..., 0xc000 max)` is the #1 compile failure here (0xc000 = 48 KB). sA+sB at typical tiling
   dwarf 48 KB. Use `extern __shared__` plus a host-side
   `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)` before
   launch (opt-in ceiling 227 KB on sm_90), or cut Stages/tile size.
2. **Launch-time `CUDA error: invalid argument`.** Three recurring causes: dynamic smem >48 KB
   launched without the opt-in above; the TMA descriptor not passed as
   `const __grid_constant__ CUtensorMap`; tensor-map dims/strides/boxDim inconsistent with the
   real global tensor. All three surface at run time, not compile time.
3. **mbarrier pairing.** TWO barrier sets are required: `full` (producer→consumer, init =
   producer thread count) and `empty` (consumer→producer, init = consumer thread count). One
   barrier per stage cannot serve both directions — arrivals from both sides destroy the
   per-phase accounting and the pipeline hangs.
4. **Descriptor consistency.** The load and store tensor maps must be encoded with the same
   swizzle mode; a mismatch writes results back in the wrong order with no CUDA error.
5. **`asm operand type size(8) ... constraint 'r'`.** A 64-bit operand (pointer, tensormap
   address) passed with an `"r"` constraint instead of `"l"`. This single mistake accounts for
   the largest number of inline-PTX compile failures in this kernel.
6. **Variable-length arrays cannot have static storage.** `extern __shared__ T name[]` is
   legal; `__shared__ T name[n]` with runtime `n` is not.
7. **`__grid_constant__` placement.** It must annotate the kernel PARAMETER itself
   (`const __grid_constant__ CUtensorMap tmap`), not a local variable or a by-pointer param.
8. **`expect_tx` byte accounting.** `mbarrier.arrive.expect_tx` must carry the exact combined
   transaction bytes the copies on that barrier will deliver. Under-counting completes the
   phase early (torn reads); over-counting hangs.
9. **128-byte alignment.** The TMA destination in shared memory must be `__align__(128)`, and
   the per-stage slices must preserve it (a stage stride that is not a multiple of 128 breaks
   every stage after the first).
10. **`setmaxnreg` balance.** Producer `dec` and consumer `inc` deltas must match and be
    multiples of 8; an unbalanced exchange fails at launch.

## Applicable Scenarios
- the target is sm_90a
- TMA multicast and swizzled tiles are available
- producer and consumer warpgroups can be dedicated
- a deep multi-stage pipeline fits in shared memory

## Implementation Notes

### CuTe mapping
The call sequence is the same on every architecture; only the atom and the load primitive change. Read the row that matches the compile target - this section is not tied to one GPU.

| Target | Constructible atom (tf32 / fp16) | Load |
| --- | --- | --- |
| sm_80 / sm_86 / sm_89 | SM80_16x8x8_F32TF32TF32F32_TN / SM80_16x8x16_F32F16F16F32_TN | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread, then wait for the pipeline's remaining stages |
| sm_90a | SM90_64x128x8_F32TF32TF32_SS_TN{} / SM90_64x128x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>{} | SM90_TMA_LOAD{} — bulk tensor load with a per-stage mbarrier |
| sm_100a (CUTLASS 3.8+) | SM100_MMA_TF32_SS<float, float, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} / SM100_MMA_F16BF16_SS<half_t, half_t, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} | SM100_TMA_2SM_LOAD |
| sm_120 (CUTLASS 4.x) | SM120_16x8x32_TN<float_e2m1_t, float_e2m1_t, float>{} | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread |

- On a target without TMA, the cp.async row is the load path; do not emulate TMA with inline PTX.
- On every row: build the TiledMMA from the atom, form per-thread shared-memory views (partition_A / partition_B), size the register accumulator with partition_C, then issue the multiply-accumulate through CuTe's gemm.
- If the target has no tensor-core path at all, keep the scalar/vectorized form described above; do not force an atom onto it.
- Scope: this is the CuTe variant; the PTX description above remains authoritative for instruction semantics - do not mix the two.

## Code Example

```cuda
// sm_90a GEMM, 128x128x64 CTA tile (8 warps: 4 producer / 4 consumer), Stages = 4
//   Producer warps (warpgroup 0)  [warp_specialization]
//   Consumer warps (warpgroup 1) run wgmma
// See "Compile Correctness" below: these arrays must move to dynamic smem with
// cudaFuncSetAttribute once they exceed 48 KB in total (they do at BLK_M=128,
// STAGES=4: 4*128*64*4B*2 = 256 KB). ptxas rejects >48 KB *static* smem.
__shared__ alignas(128) float sA[STAGES][BLK_M][BLK_K];   // TMA writes, swizzled layout
__shared__ alignas(128) float sB[STAGES][BLK_N][BLK_K];   // TMA writes, swizzled layout

// TWO barrier sets: one barrier per stage can
// NOT serve both directions — arrivals of producer and consumer on the same
// barrier destroy the per-phase accounting.
mbarrier full_bar[STAGES];    // producer->consumer: tx-complete ("data ready")
mbarrier empty_bar[STAGES];   // consumer->producer: "stage free"
// init (one thread, before any use, made visible with fence.proxy.async):
//   full_bar[s].count  = 1 (the single elected producer lane)
//   empty_bar[s].count = CONSUMER_THREADS (every consumer thread releases)

// ---------------- PRODUCER (warp 0, single elected lane) ---------------------
void producer_tma_loop() {
    TMA tma_a(descA), tma_b(descB);   // descriptors with swizzle + multicast masks
    for (int k = 0; k < K_TILES; ++k) {
        int s = k % STAGES, r = k / STAGES;   // r = this stage's pipeline round

        // ACQUIRE FIRST: the stage must have been released by the consumer (skip
        // while stages start empty). empty_bar[s] has completed r-1 consumer
        // release-phases; the parity of the awaited phase is (r-1)&1. The wait
        // MUST block (a single non-blocking try_wait "waits" for nothing and is
        // an overwrite race), and arrive.expect_tx must come AFTER the acquire —
        // arming an un-released phase corrupts the pairing this doc's item 3 lists.
        if (r >= 1) {
            unsigned par = (r - 1) & 1;
            while (!mbarrier_try_wait(empty_bar[s], par)) { }
        }

        mbarrier_arrive_expect_tx(full_bar[s], 1, tma_bytes_a + tma_bytes_b);  // arm + TMA tx count
        tma_a.copy_async(sA[s], gA + k*BLK_K, full_bar[s]);   // [tma_async_copy]
        tma_b.copy_async(sB[s], gB + k*BLK_K, full_bar[s]);
    }
}

// ---------------- CONSUMER (warpgroup 1) ---------------------------------------
void consumer_wgmma_loop() {
    float acc[128/32][128/8];   // register tile per thread [register_tiling_gemm]
    for (int k = 0; k < K_TILES; ++k) {
        int s = k % STAGES, r = k / STAGES;

        // [mbarrier_pipeline_synchronization] wait for A and B of this stage.
        // Parity is PER-BARRIER: full_bar[s] completes one phase per STAGES
        // iterations, so the awaited phase parity is (k/STAGES)&1 — NOT a single
        // global counter incremented every iteration (that runs ahead after the
        // first pipeline wrap and hangs or race-passes).
        unsigned par = r & 1;
        while (!mbarrier_try_wait(full_bar[s], par)) { }

        wgmma_desc descA = smem_desc(sA[s]);   // A/B read from smem descriptors
        wgmma_desc descB = smem_desc(sB[s]);
        warpgroup_fence();
        wgmma_arrive();                        // begin async batch
        for (int kb = 0; kb < BLK_K / MMA_K; ++kb) {   // 4 x wgmma 64x64x16
            wgmma_mma_async(acc, descA, descB, kb, scale_d = (kb == 0) ? ZERO : ONE);
        }
        wgmma_commit();                        // [wgmma_async]
        wgmma_wait(1);                         // drain to 1 batch: the PREVIOUS stage's batch is done

        // Release the PREVIOUS stage, not the current one: with wait(1) the one
        // batch still in flight is THIS tile's, still reading sA[s]/sB[s] through
        // the descriptors — releasing stage s now would let the producer TMA-
        // overwrite it mid-read. (Full drain wgmma_wait(0) + release s is the
        // simpler correct alternative, at some pipeline overlap cost.)
        if (k > 0) mbarrier_arrive(empty_bar[(k - 1) % STAGES]);
    }
    wgmma_wait(0);   // drain the final batch before its release
    mbarrier_arrive(empty_bar[(K_TILES - 1) % STAGES]);
}
```
