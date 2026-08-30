# sm80_gemm_cpasync_multistage

## Composition
- Members (in application order): cp_async_pipelining -> multi_stage_software_pipeline -> mma_sync_instructions -> register_tiling_gemm -> double_buffering -> register_blocking
- Target architectures: sm_80
- Confidence: high

## How They Fit Together

This is the canonical Ampere GEMM mainloop: a single warpgroup of 128 threads performs both the loads and the math, and every stage of the pipeline is dimension-matched. The shared memory tile is 3-D `(BLK_M, BLK_K, PIPE)` / `(BLK_N, BLK_K, PIPE)` with `PIPE == Stages` (CUTLASS `sm80_mma_multistage.hpp`, `MainloopSm80CpAsync<Stages>`; `static_assert(Stages >= 2)`), so each `cp.async` prefetch targets a distinct stage buffer and the round-robin `smem_pipe_read/smem_pipe_write` indices advance modulo `Stages`. Synchronization is group-based, not barrier-based per tile: the prologue issues `Stages-1` copy groups (`cp_async_fence` after each), the main loop waits with `cp_async_wait<Stages-2>` plus one `__syncthreads()` only when switching the stage being read, and `cp_async_wait<0>` drains at the end. Inside one K-tile the A/B fragments are themselves double-buffered in registers: `K_BLOCK_MAX = size<2>(tCrA)` K-blocks are prefetched from shared memory into `tCrA/tCrB` register fragments (`copy(smem_tiled_copy_A, ...)`), so while `mma.sync` (via `cute::gemm(tiled_mma, accum, ...)`) consumes block `k_block`, block `k_block+1` is already being loaded from shared memory, which is the register-level `double_buffering` layer. Register tiling (`register_tiling_gemm`) and `register_blocking` are implicit in the `TiledMma` fragment layout: each thread owns a fixed `(MMA_M, MMA_K)`/`(MMA_N, MMA_K)` slice of every operand tile and a private accumulator register block, so operands are loaded once per K-tile and reused across the whole MxN accumulation. The K-tile size must be a multiple of the MMA atom's K (e.g. 64-element K-tile with m16n8k8 gives `K_BLOCK_MAX = 4`), which keeps the cp.async wait distance and the smem budget consistent across the pipeline.

## Skeleton Code

```cuda
// sm_80 GEMM mainloop, 128x128x64 CTA tile, BLK_K = 64, Stages = 4
// Register blocking: TiledMma m16n8k8, accumulators 128x128 fp32 per CTA
#define STAGES 4
#define BLK_M 128
#define BLK_N 128
#define BLK_K 64

__shared__ float sA[STAGES][BLK_M][BLK_K];   // (BLK_M, BLK_K, PIPE)   [multi_stage_software_pipeline]
__shared__ float sB[STAGES][BLK_N][BLK_K];   // (BLK_N, BLK_K, PIPE)

// --- prologue: cp.async prefetch of the first STAGES-1 K-tiles ---------- [cp_async_pipelining]
for (int p = 0; p < STAGES - 1; ++p) {
  cp_async_A(sA[p], gA + p * BLK_K);         // cp.async.ca.shared.global 16B per thread
  cp_async_B(sB[p], gB + p * BLK_K);
  cp_async_commit_group();
}

int pipe_read  = 0;
int pipe_write = STAGES - 1;

// register double-buffer of A/B fragments                          [double_buffering (regs)]
// K_BLOCK_MAX = BLK_K / MMA_K = 4 blocks of m16n8k8 in registers
float rA[K_BLOCK_MAX][...];   // per-thread A fragment (MMA_M x MMA_K)
float rB[K_BLOCK_MAX][...];   // per-thread B fragment (MMA_N x MMA_K)
float acc[M][N];              // per-thread accumulator block      [register_tiling_gemm]

// load first K-blocks from smem stage 0 into registers (prefetch)
for (int kb = 0; kb < K_BLOCK_MAX; ++kb) ldmatrix(rA[kb], sA[pipe_read], kb), ldmatrix(rB[kb], sB[pipe_read], kb);

for (int k = 0; k < K_TILES; ++k) {
  // --- wait for the tile we are about to consume -------------------------
  cp_async_wait_group(0, STAGES - 2);        // all but the newest STAGES-2 groups done
  __syncthreads();                            // make smem visible to all warps

  for (int kb = 0; kb < K_BLOCK_MAX; ++kb) {
    int kb_next = (kb + 1) % K_BLOCK_MAX;
    // prefetch next K-block into the idle register buffer (overlaps MMA below)
    ldmatrix(rA[kb_next], sA[pipe_read], kb_next);
    ldmatrix(rB[kb_next], sB[pipe_read], kb_next);

    if (kb == 0) {
      // --- start cp.async for K-tile k + STAGES - 1 into pipe_write ------
      cp_async_A(sA[pipe_write], gA + (k + STAGES - 1) * BLK_K);
      cp_async_B(sB[pipe_write], gB + (k + STAGES - 1) * BLK_K);
      cp_async_commit_group();
      pipe_write = pipe_read;
      pipe_read  = (pipe_read + 1) % STAGES;
    }

    // --- mma.sync: acc += rA[kb] * rB[kb] --------------------------------- [mma_sync_instructions]
    mma_sync_m16n8k8(acc, rA[kb], rB[kb], acc);
  }
}
cp_async_wait_group(0, 0);                    // drain remaining copies
__syncthreads();
```

## Source
- CUTLASS `include/cutlass/gemm/collective/sm80_mma_multistage.hpp` (CollectiveMma for `MainloopSm80CpAsync<Stages, ClusterShape>` / `MainloopSm80CpAsyncUnpredicated<Stages>`; `cp_async_wait<Stages-2>`, `K_BLOCK_MAX`, round-robin pipe indices)
- Member strategy docs: strategies/cp_async_pipelining.md, strategies/multi_stage_software_pipeline.md, strategies/mma_sync_instructions.md, strategies/register_tiling_gemm.md, strategies/double_buffering.md, strategies/register_blocking.md
