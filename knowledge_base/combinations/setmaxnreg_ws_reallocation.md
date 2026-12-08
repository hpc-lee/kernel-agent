# setmaxnreg_ws_reallocation

## Overview
- Members (in application order): setmaxnreg_register_reallocation -> warp_specialization -> wgmma_async
- Target architecture: sm_90a
- Applicable SM: sm_90a
- Bottleneck type: occupancy / register pressure (warp-specialized roles need different register budgets)

## Principle
`warp_specialization` first partitions the CTA into producer warps (dedicated to TMA/cp.async loads) and consumer warps (dedicated to Tensor Core math), synchronized through mbarriers; this role split is what makes the register budget asymmetric in the first place — producers only move data, consumers hold accumulators. `setmaxnreg_register_reallocation` is the resource-budget mechanism that exploits the split: the producer warpgroup releases surplus registers to the CTA pool with `setmaxnreg.dec` (e.g., down to 64), and the consumer warpgroup blocks on `setmaxnreg.inc` until it can raise its per-thread cap (e.g., to 192-256), so the same 64K register file per SM supports a much larger consumer accumulator tile without lowering occupancy. `wgmma_async` is the compute consumer for those registers: a single warpgroup-level `wgmma.mma_async` with a 64xN output tile needs many accumulator registers (an m64n256k16.f32 fragment alone holds 128 FP32 registers per thread), and its asynchronous commit/wait group model lets the accumulator-heavy consumer overlap MMA with the producer's loads. The ordering discipline is the critical link: the producer must execute `.dec` before the consumer's `.inc` so the pool has registers to hand out (`.inc` blocks until they are released), both instructions need `.aligned` warpgroup-uniform execution, the count must be a multiple of 8 in [24, 256], the kernel must be launched with `-maxrregcount=255`, and registers obtained by `.inc` have undefined contents and must be initialized before the first wgmma touches them.

## Applicable Scenarios
- an sm_90a warp-specialized kernel with producer and consumer warpgroups
- producer warps need few registers while consumer warps need many
- `setmaxnreg` is supported by the target architecture
- register reallocation can raise resident CTAs or avoid spills

## Code Example

```cuda
// Warp-specialized GEMM with dynamic register reallocation (sm_90a).
// Compile: -arch=sm_90a -maxrregcount=255
// Members: warp_specialization (producer/consumer warpgroups + mbarrier),
//          setmaxnreg_register_reallocation (dec/inc register pool),
//          wgmma_async (accumulator-heavy async Tensor Core MMA).
#define WG 128            // threads per warpgroup (4 warps)
#define PRODUCER_WGS 1    // warp_specialization: 1 producer warpgroup
#define CONSUMER_WGS 1    // 1 consumer warpgroup (2 WG total = 256 threads)

__global__ void gemm_ws_realloc(const half* A, const half* B, float* C, int M, int N, int K) {
    __shared__ half sA[STAGES][BLK_M][BLK_K];
    __shared__ half sB[STAGES][BLK_K][BLK_N];
    __shared__ mbarrier_t ready[STAGES], empty[STAGES];

    int wg = threadIdx.x / WG;
    bool is_producer = (wg < PRODUCER_WGS);

    if (is_producer) {
        // setmaxnreg: producer releases registers to the CTA pool (255 -> 64)
        asm volatile("setmaxnreg.dec.sync.aligned.u32 64;");

        // Producer role (warp_specialization): issue TMA/cp.async loads,
        // arrive on `ready`; wait for `empty` before overwriting a stage.
        for (int k = 0; k < K / BLK_K; k++) {
            wait_empty(&empty[k % STAGES]);
            tma_load(&sA[k % STAGES][0][0], A, k);   // async, arrives on ready[]
            tma_load(&sB[k % STAGES][0][0], B, k);
            mbarrier_arrive(&ready[k % STAGES]);
        }
    } else {
        // setmaxnreg: consumer blocks until the producer's dec freed registers,
        // then raises its cap (64 -> 224) for the wgmma accumulator tile
        asm volatile("setmaxnreg.inc.sync.aligned.u32 224;");

        // Consumer role: wait for data, run async warpgroup MMA, release stage
        float acc[128] = {0};   // wgmma_async: m64n256k16.f32 = 128 regs/thread
        for (int k = 0; k < K / BLK_K; k++) {
            mbarrier_wait(&ready[k % STAGES]);

            wgmma_fence();
            wgmma_mma_async(acc, sA[k % STAGES], sB[k % STAGES]);   // D += A*B
            wgmma_commit_group();   // wgmma_async: group commit / wait
            wgmma_wait_group(0);    // MUST drain before release: arriving on
                                    // empty[] while the batch still reads the
                                    // smem descriptors lets the producer
                                    // overwrite the stage mid-MMA. (The
                                    // overlap-preserving variant is
                                    // wgmma_wait_group(1) + a lagging
                                    // previous-stage release — see
                                    // sm90_gemm_tma_warpspecialized.md.)
            mbarrier_arrive(&empty[k % STAGES]);
        }
        wgmma_wait_group(0);
        epilogue_store(C, acc);   // 64x256 output tile from the accumulator
    }
}
```

## References
- CUTLASS `include/cutlass/arch/reg_reconfig.h` (`warpgroup_reg_dealloc/alloc`)
- Member strategy docs: strategies/setmaxnreg_register_reallocation.md, strategies/warp_specialization.md, strategies/wgmma_async.md
