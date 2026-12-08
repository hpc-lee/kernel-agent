# ampere_3xtf32_gemm

## Overview
- Members (in application order): tensor_core_precision_tuning -> mma_sync_instructions -> register_blocking -> multiple_accumulators
- Target architecture: all
- Bottleneck type: compute throughput (FP32 GEMM: tensor cores idle because full FP32 accuracy is required)

## Principle
3xTF32 emulates FP32 accuracy on Ampere tensor cores by splitting each FP32 operand into a big and a small TF32 part and running three TF32 MMAs whose cross terms recover the lost mantissa bits. The split is: `big = convert_to_tf32(fp32)`, `small = convert_to_tf32(fp32 - big)`; because each FP32 value now needs two TF32 slots, every A/B fragment is doubled, which is a register-budget cost that `register_blocking` must absorb. The MMA sequence for one output tile is exactly three `mma.sync` calls: `D = C; mma(SmallA, BigB); mma(BigA, SmallB); mma(BigA, BigB)` (a fourth, `SmallA x SmallB`, exists only in the k4xTF32 variant), all accumulating into the same FP32 register fragment  - `multiple_accumulators` comes in because the warp-level operator iterates an independent accumulator grid in serpentine order, keeping several `mma.sync` dependency chains in flight so the tensor core pipeline stays busy. The MMA ordering (small-big, big-small, big-big) maximizes register operand reuse: the serpentine N-visitation reuses the loaded B fragment across consecutive column iterations. Accuracy lands between 1xTF32 (which is just truncated FP32) and true FP32, at roughly 3x the TF32 MMA count; precision tuning (`tensor_core_precision_tuning`) is what selects this accuracy/throughput point.

The optimal INSTRUCTION path differs by arch, and the deciding constraint is **where the
hi/lo split can physically happen**:
- **sm_80/89/120 path**: operands travel gmem→smem→registers, and the split is performed IN
  REGISTERS during the register fill — the two TF32 fragments cost zero extra shared memory.
  `mma.sync` consumes register operands directly.
- **sm_90a wgmma path**: `wgmma.mma_async ... .f32.tf32` reads operands through smem
  descriptors (B always; A from smem or registers), and TMA is a pure mover — it cannot
  transform data. Consequence: the hi/lo split must be MATERIALIZED IN SMEM, i.e. 2x smem per
  A/B operand tile, or accept a smem→register split pass between the copy and the mma.
  At BLK 128x128x64 fp16 this doubles the stage footprint and cuts STAGES in half.
- **sm_100 tcgen05 path**: the same "split must exist in memory before the MMA" constraint
  applies with even less register freedom — tcgen05 reads operands from smem through
  descriptors and accumulates in TMEM.

## Applicable Scenarios
- FP32 GEMM on sm_80+ where FP32-level accuracy is required
- NCU shows the tensor pipe idle or the FP32 FMA pipe dominant while memory is not saturated
- the tolerance permits 3xTF32 decomposition but not plain TF32
- K is large enough to amortize the three MMA passes
- **`tf32` is not a declarable C++ type.** There is no `tf32` type in CUDA: a TF32 operand is
  just a float whose low 13 mantissa bits have been cleared. Code written as
  `void split_frag(const float*, tf32* big, tf32* small, int)` fails with
  `error: identifier "tf32" is undefined`; declare the buffers as `float*` and produce the
  TF32 copy with a bitmask, `__int_as_float(__float_as_int(x) & 0xFFFFE000)`.

## Code Example
```cuda
// Pseudocode: tf32 and mma_sync_m16n8k8 stand for the PTX tf32 type and
// mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 helper.
// sm_80 3xTF32 warp-level GEMM (per 64x64 warp tile, m16n8k8 mma.sync)
// tensor_core_precision_tuning: TF32 mode + big/small split for FP32 accuracy

// --- split one fp32 fragment into big + small tf32 fragments --------------------
// big   = convert_to_tf32(fp32)         // 19-bit mantissa rounded to 10 bits
// small = convert_to_tf32(fp32 - big)   // residual, again 10 bits
void split_frag(const float* f32, tf32* big, tf32* small, int n) {
  for (int i = 0; i < n; ++i) {
    big[i]   = round_to_tf32(f32[i]);
    small[i] = round_to_tf32(f32[i] - float(big[i]));
  }
}

// --- one warp-level output tile -----------------------------------------------
// A_frag, B_frag arrive as big/small halves; D is the fp32 accumulator block
void mma_3xtf32(float* D, const tf32* Abig, const tf32* Asmall,
                const tf32* Bbig, const tf32* Bsmall) {
  // 3x mma.sync, all accumulating into D          [mma_sync_instructions]
  mma_sync_m16n8k8(D, Asmall, Bbig,  D);   // smallA x bigB   (order chosen for
  mma_sync_m16n8k8(D, Abig,   Bsmall, D);  // bigA   x smallB  register reuse)
  mma_sync_m16n8k8(D, Abig,   Bbig,   D);  // bigA   x bigB
  // optional 4th (k4xTF32): mma_sync_m16n8k8(D, Asmall, Bsmall, D);
}

// --- serpentine iteration over the register tile --------------------------------
// MmaIterations::kRow x kColumn accumulator fragments, serpentine n order
for (int m = 0; m < ROW_TILES; ++m) {                 // [register_blocking]
  for (int n = 0; n < COL_TILES; ++n) {               // [multiple_accumulators]
    int n_serp = (m % 2) ? (COL_TILES - 1 - n) : n;   // reuse Rb across iterations
    mma_3xtf32(D[m][n_serp], Abig[m], Asmall[m], Bbig[n_serp], Bsmall[n_serp]);
  }
}
```

## References
- CUTLASS `examples/27_ampere_3xtf32_fast_accurate_tensorop_gemm/27_ampere_3xtf32_fast_accurate_tensorop_gemm.cu` (big/small split formulas, `Gemm_3xTF32` device GEMM)
- CUTLASS `include/cutlass/gemm/warp/mma_tensor_op_fast_f32.h` (`MmaTensorOpFastF32`, `TensorFloat32Op::k3xTF32/k4xTF32`, 3-call mma sequence, serpentine visitation, `ConvertAndPackAccurateF32`)
- Member strategy docs: strategies/tensor_core_precision_tuning.md, strategies/mma_sync_instructions.md, strategies/register_blocking.md, strategies/multiple_accumulators.md
