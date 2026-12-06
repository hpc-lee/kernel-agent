# setmaxnreg_ws_reallocation

## Overview
- Members (in application order): setmaxnreg_register_reallocation -> warp_specialization -> wgmma_async
- Target architecture: sm_90a
- Bottleneck type: occupancy / register pressure (warp-specialized roles need different register budgets)

## Principle
`warp_specialization` first partitions the CTA into producer warps (dedicated to TMA/cp.async loads) and consumer warps (dedicated to Tensor Core math), synchronized through mbarriers; this role split is what makes the register budget asymmetric in the first place — producers only move data, consumers hold accumulators. `setmaxnreg_register_reallocation` is the resource-budget mechanism that exploits the split: the producer warpgroup releases surplus registers to the CTA pool with `setmaxnreg.dec` (e.g., down to 64), and the consumer warpgroup blocks on `setmaxnreg.inc` until it can raise its per-thread cap (e.g., to 192-256), so the same 64K register file per SM supports a much larger consumer accumulator tile without lowering occupancy. `wgmma_async` is the compute consumer for those registers: a single warpgroup-level `wgmma.mma_async` with a 64xN output tile needs many accumulator registers (an m64n256k16.f32 fragment alone holds 128 FP32 registers per thread), and its asynchronous commit/wait group model lets the accumulator-heavy consumer overlap MMA with the producer's loads. The ordering discipline is the critical link: the producer must execute `.dec` before the consumer's `.inc` so the pool has registers to hand out (`.inc` blocks until they are released), both instructions need `.aligned` warpgroup-uniform execution, the count must be a multiple of 8 in [24, 256], the kernel must be launched with `-maxrregcount=255`, and registers obtained by `.inc` have undefined contents and must be initialized before the first wgmma touches them.

## Applicable Scenarios
- an sm_90a warp-specialized kernel with producer and consumer warpgroups
- producer warps need few registers while consumer warps need many
- `setmaxnreg` is supported by the target architecture
- register reallocation can raise resident CTAs or avoid spills

## Code Example

Upstream reference: NVIDIA CUTLASS, commit `dc45f979ae336a235da1676b311f35efeb30149a` (BSD-3-Clause).

- `include/cutlass/arch/reg_reconfig.h` — `warpgroup_reg_alloc` (line 81) and `warpgroup_reg_dealloc` (line 89).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/arch/reg_reconfig.h#L81
- `include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp` — producer warps deallocate (line 562) and MMA warps allocate (line 772) registers around the wgmma loop.
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp#L562
- `examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu` — the warp-specialized GEMM context in which the reallocation is applied.
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu

This technique requires the sm_90a target (Hopper). The project's verified workers are sm_86 (A40), which do not support it, so this document intentionally provides no local code example. The linked implementation is the reference for the full instruction, descriptor, and synchronization sequence.

## References
- CUTLASS `include/cutlass/arch/reg_reconfig.h` (`warpgroup_reg_dealloc/alloc`)
- Member strategy docs: strategies/setmaxnreg_register_reallocation.md, strategies/warp_specialization.md, strategies/wgmma_async.md
