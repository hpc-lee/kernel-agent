# elementwise

## Overview
Techniques: vectorized_memory_access, memory_coalescing_optimization, grid_size_optimization, loop_unrolling, cache_access_hints
Elementwise and activation operators read one or more tensors and write one tensor of the same size. They are the clearest bandwidth-bound case: the target is one read plus one write per element, issued as wide, coalesced transactions, with enough threads to saturate DRAM.

## Priority Techniques
- `vectorized_memory_access`: float4 (or 128-bit) loads/stores for contiguous fp32; handle the tail with a scalar path. This is usually the single biggest win.
- `memory_coalescing_optimization`: consecutive threads must touch consecutive addresses; avoid one thread per row or strided access.
- `grid_size_optimization`: a grid-stride loop over a multiple of the SM count, or exactly ceil(N/block); cap block size at 256-512 for occupancy.
- `loop_unrolling`: unroll the vector loop by 2-4 to overlap loads with the arithmetic.
- `cache_access_hints`: streaming hints (`__ldcs`/`__stcs`) when the data is not reused, to avoid polluting L2.
- `fast_math_optimization` only when the harness tolerance accepts it; `expf`/`tanhf` approximations can break the scaled cases.

## Discriminating Signals
- DRAM throughput near 90%+ of SOL with low compute: the kernel is at the streaming ceiling; small gains only.
- Memory throughput below SOL with high `long_scoreboard`: not enough loads in flight; increase ILP or occupancy.
- Sectors per request above 4 for fp32 loads: uncoalesced access; fix the thread mapping.
- Tail/wave quantization: N not a multiple of the vector width or grid size; add a guarded tail.

## Common Failure Modes
- No tail handling: vectorized loads cross N when N is not a multiple of 4.
- In-place aliasing: reading an input that the same thread block overwrites (or overlapping in/out pointers).
- Assuming contiguous stride: non-contiguous tensors need the real strides or a fallback.
- Overflow/underflow in `expf` or `x*x` at large/small scales; the driver's scaled cases expose it.
- Narrowing fp32 operands to fp16/bf16 (or a TF32 single pass) on an fp32 harness; keep the harness dtype.
