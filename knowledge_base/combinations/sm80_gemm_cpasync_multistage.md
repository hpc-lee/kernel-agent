# sm80_gemm_cpasync_multistage
## Overview
<!-- TODO: risk profile stats pending from user -->
- Members (in application order): cp_async_pipelining -> multi_stage_software_pipeline -> mma_sync_instructions -> register_tiling_gemm -> double_buffering -> register_blocking
- Target architecture: sm_80+ (Ampere and newer; cp.async hardware instructions require sm_80)
- Bottleneck type: compute throughput (GEMM mainloop on pre-Hopper GPUs: global-load serialization starves `mma.sync`)
## Principle
This is the canonical Ampere GEMM mainloop: a single warpgroup of 128 threads performs both the loads and the math, and every stage of the pipeline is dimension-matched. The shared memory tile is 3-D `(BLK_M, BLK_K, PIPE)` / `(BLK_N, BLK_K, PIPE)` with `PIPE == Stages` (CUTLASS `sm80_mma_multistage.hpp`, `MainloopSm80CpAsync<Stages>`; `static_assert(Stages >= 2)`), so each `cp.async` prefetch targets a distinct stage buffer and the round-robin `smem_pipe_read/smem_pipe_write` indices advance modulo `Stages`. Synchronization is group-based, not barrier-based per tile: the prologue issues `Stages-1` copy groups (`cp_async_fence` after each), the main loop waits with `cp_async_wait<Stages-2>` plus one `__syncthreads()` only when switching the stage being read, and `cp_async_wait<0>` drains at the end. Inside one K-tile the A/B fragments are themselves double-buffered in registers: `K_BLOCK_MAX = size<2>(tCrA)` K-blocks are prefetched from shared memory into `tCrA/tCrB` register fragments (`copy(smem_tiled_copy_A, ...)`), so while `mma.sync` (via `cute::gemm(tiled_mma, accum, ...)`) consumes block `k_block`, block `k_block+1` is already being loaded from shared memory, which is the register-level `double_buffering` layer. Register tiling (`register_tiling_gemm`) and `register_blocking` are implicit in the `TiledMma` fragment layout: each thread owns a fixed `(MMA_M, MMA_K)`/`(MMA_N, MMA_K)` slice of every operand tile and a private accumulator register block, so operands are loaded once per K-tile and reused across the whole MxN accumulation. The K-tile size must be a multiple of the MMA atom's K (e.g. a 64-element K-tile with the f16 `mma.sync.m16n8k16` atom gives `K_BLOCK_MAX = 4`; the k8 atom is the TF32 shape), which keeps the cp.async wait distance and the smem budget consistent across the pipeline.
## Applicable Scenarios
- GEMM / convolution mainloop with plain global loads feeding `mma.sync`/`wmma` (no cp.async pipeline yet)
- NCU shows high `long_scoreboard` stalls in the mainloop and tensor pipe underutilized
- Target is A100-class or the kernel must stay portable across sm_80+ (cannot use TMA/wgmma)
## Code Example
```cuda
// sm_80 GEMM mainloop, 128x128x64 CTA tile, BLK_K = 64, Stages = 4
// Register blocking: TiledMma m16n8k16 (f16 operands, f32 accum), 128x128 fp32 accumulators per CTA
#define STAGES 4
#define BLK_M 128
#define BLK_N 128
#define BLK_K 64
// 4 stages x 32 KB fp32 tiles x2 = 256 KB: exceeds the 48 KB STATIC cap AND sm_80's
// 164 KB dynamic maximum. The CUTLASS reference config is f16 (16 KB per tile):
// 4 stages x 16 KB x2 = 128 KB, which fits sm_80 dynamic smem (opt-in!). For fp32
// operands use STAGES=2 (128 KB) or halve BLK_K.
// Host: cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, BYTES)
extern __shared__ __half smem_h[];
auto sA = reinterpret_cast<__half(*)[BLK_M][BLK_K]>(smem_h); // [STAGES][BLK_M][BLK_K] (BLK_M, BLK_K, PIPE) [multi_stage_software_pipeline]
auto sB = reinterpret_cast<__half(*)[BLK_N][BLK_K]>(smem_h + STAGES*BLK_M*BLK_K); // [STAGES][BLK_N][BLK_K] (BLK_N, BLK_K, PIPE)
// --- prologue: cp.async prefetch of the first STAGES-1 K-tiles ---------- [cp_async_pipelining]
for (int p = 0; p < STAGES - 1; ++p) {
cp_async_A(sA[p], gA + p * BLK_K); // cp.async.ca.shared.global 16B per thread
cp_async_B(sB[p], gB + p * BLK_K);
cp_async_commit_group();
}
int pipe_read = 0;
int pipe_write = STAGES - 1;
// register double-buffer of A/B fragments [double_buffering (regs)]
// K_BLOCK_MAX = BLK_K / MMA_K = 4 blocks of m16n8k16 in registers
__half rA[K_BLOCK_MAX][...]; // per-thread A fragment (MMA_M x MMA_K), f16 operands
__half rB[K_BLOCK_MAX][...]; // per-thread B fragment (MMA_N x MMA_K)
float acc[M][N]; // per-thread accumulator block, f32 [register_tiling_gemm]
// load first K-blocks from smem stage 0 into registers (prefetch)
for (int kb = 0; kb < K_BLOCK_MAX; ++kb) ldmatrix(rA[kb], sA[pipe_read], kb), ldmatrix(rB[kb], sB[pipe_read], kb);
for (int k = 0; k < K_TILES; ++k) {
// --- wait for the tile we are about to consume -------------------------
__pipeline_wait_prior(STAGES - 2); // all but the newest STAGES-2 groups done (CUDA intrinsic; a 2-arg cp_async_wait_group(a,b) does not exist — CUTLASS spells it cute::cp_async_wait<STAGES-2>())
__syncthreads(); // make smem visible to all warps
for (int kb = 0; kb < K_BLOCK_MAX; ++kb) {
int kb_next = (kb + 1) % K_BLOCK_MAX;
// prefetch next K-block into the idle register buffer (overlaps MMA below)
ldmatrix(rA[kb_next], sA[pipe_read], kb_next);
ldmatrix(rB[kb_next], sB[pipe_read], kb_next);
if (kb == 0) {
// --- start cp.async for K-tile k + STAGES - 1 into pipe_write ------
// guard the tail: beyond the last tile the copies must not touch gmem,
// but the COMMIT still happens every iteration (group-count discipline
// keeps __pipeline_wait_prior's indexing consistent across iterations)
if (k + STAGES - 1 < K_TILES) {
cp_async_A(sA[pipe_write], gA + (k + STAGES - 1) * BLK_K);
cp_async_B(sB[pipe_write], gB + (k + STAGES - 1) * BLK_K);
}
cp_async_commit_group();
// do NOT advance pipe_read here: the kb>=1 ldmatrix prefetches above must
// still read THIS tile's stage; advancing early makes them read the next
// (not yet awaited) stage -> wrong MMA operands. Pointers advance after
// the tile is fully consumed (see end of loop).
}
// --- mma.sync: acc += rA[kb] * rB[kb] --------------------------------- [mma_sync_instructions]
mma_sync_m16n8k16(acc, rA[kb], rB[kb], acc);
}
// tile fully consumed: the just-read stage becomes the next write target
pipe_write = pipe_read;
pipe_read = (pipe_read + 1) % STAGES;
}
__pipeline_wait_prior(0); // drain remaining copies
__syncthreads();
```
## References
- CUTLASS `include/cutlass/gemm/collective/sm80_mma_multistage.hpp` (CollectiveMma for `MainloopSm80CpAsync<Stages, ClusterShape>` / `MainloopSm80CpAsyncUnpredicated<Stages>`; `cp_async_wait<Stages-2>`, `K_BLOCK_MAX`, round-robin pipe indices)
- Member strategy docs: strategies/cp_async_pipelining.md, strategies/multi_stage_software_pipeline.md, strategies/mma_sync_instructions.md, strategies/register_tiling_gemm.md, strategies/double_buffering.md, strategies/register_blocking.md
