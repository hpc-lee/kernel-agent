# divergence_instruction_balance

## Composition
- Members (in application order): predicated_execution -> branch_reduction_techniques -> instruction_scheduling_optimization -> SIMD_operations
- Target architectures: all
- Confidence: medium

## How They Fit Together

Predication converts short divergent branches into predicated instructions; branch-reduction removes or reorders the remaining divergent control flow; instruction scheduling balances the resulting ALU/SFU/FMA mix; SIMD operations process multiple elements per instruction. Apply in that order so each step reduces the divergence or mix problem the next step sees.

## Skeleton Code

```cuda
// Predicated + vectorized elementwise path
float4 v = load4(ptr);
v.x = (v.x > 0.f) ? v.x : 0.f;  // predicated, no branch
v.y = (v.y > 0.f) ? v.y : 0.f;
store4(out, v);
```

## Source
- CUDA C Programming Guide: branch predication, instruction statistics; Nsight Compute Instruction Statistics / Source Counters.
