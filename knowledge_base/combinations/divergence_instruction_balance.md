# divergence_instruction_balance

## Overview
<!-- TODO: risk profile stats pending from user -->
- Members (in application order): predicated_execution -> branch_reduction_techniques -> instruction_scheduling_optimization -> SIMD_operations
- Target architecture: all
- Bottleneck type: thread divergence (divergent branches waste issue slots and unbalance the instruction mix)

## Principle
Predication converts short divergent branches into predicated instructions; branch-reduction removes or reorders the remaining divergent control flow; instruction scheduling balances the resulting ALU/SFU/FMA mix; SIMD operations process multiple elements per instruction. Apply in that order so each step reduces the divergence or mix problem the next step sees.

CUTLASS's predicated operators live in `include/cutlass/functional.h`, and predicated tile loads in `include/cutlass/transform/threadblock/predicated_tile_iterator.h`.

## Applicable Scenarios
- warp-level branches take data-dependent paths
- NCU shows branch divergence, predication overhead, or uneven pipe utilization
- both sides of the branch can be expressed as predicated or branchless operations
- the divergent path is not dominated by memory latency

## Code Example
```cuda
// [predicated_execution] branchless ReLU: no divergent branch.
// [branch_reduction_techniques] fmaxf compiles to a predicated select.
// [SIMD_operations] float4 processes four elements per instruction.
// [instruction_scheduling_optimization] independent lanes hide the select latency.
__global__ void relu4(const float4* __restrict__ in,
                      float4* __restrict__ out, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = in[i];
    v.x = fmaxf(v.x, 0.f);
    v.y = fmaxf(v.y, 0.f);
    v.z = fmaxf(v.z, 0.f);
    v.w = fmaxf(v.w, 0.f);
    out[i] = v;
}
```

## References
- CUDA C Programming Guide: branch predication, instruction statistics; Nsight Compute Instruction Statistics / Source Counters.
- CUTLASS `include/cutlass/functional.h` (predicated and branchless operators)
- CUTLASS `include/cutlass/transform/threadblock/predicated_tile_iterator.h` (predicated loads)
- Member strategy docs: strategies/predicated_execution.md, strategies/branch_reduction_techniques.md, strategies/instruction_scheduling_optimization.md, strategies/SIMD_operations.md
