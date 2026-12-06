# conv

## Overview
Techniques: shared_memory_tiling, register_blocking, vectorized_memory_access, cp_async_pipelining, memory_coalescing_optimization
Convolution variants (standard, transposed, depthwise, dilated, padded) share the same structure: each output reuses a tile of inputs and weights. Direct tiled kernels win when the tile fits shared memory; implicit GEMM wins when Cin/Cout are large enough for tensor cores.

## Priority Techniques
- `shared_memory_tiling`: load the input tile (including halo) and weight tile once per block; reuse across output positions.
- `register_blocking`: each thread accumulates several outputs (e.g., 4x4) to raise arithmetic intensity and amortize shared-memory reads.
- `vectorized_memory_access` + `memory_coalescing_optimization`: float4 loads on the contiguous (W) axis; avoid strided NCHW reads by threads.
- `cp_async_pipelining` / `hierarchical_tiling`: overlap the next tile's global loads with the current tile's compute for large channel counts.
- `tensor_core_utilization` only for fp16/bf16 inputs or a validated 3xTF32 path; on an fp32 harness a plain TF32 or FP16 path is a correctness risk.

## Discriminating Signals
- DRAM throughput near SOL with low shared-memory reuse: the tile is too small or the kernel re-reads weights per output.
- High `l1tex__data_bank_conflicts...`: pad the shared-memory tile (e.g., +1 column) or swizzle.
- Occupancy limited by `launch__shared_mem_per_block_allocated`: shrink the tile or use dynamic shared memory with the opt-in attribute.
- Tensor pipe busy but compute throughput low: wrong MMA shape or a layer too small for tensor cores; per-layer tiling may beat implicit GEMM.
- Low waves per SM on small batches: wave quantization and tail effects.

## Common Failure Modes
- Halo/boundary predicates off by one for padding, dilation or stride > 1.
- Transposed convolution: swapped input/output roles, wrong output size, or missing zero insertion.
- Depthwise convolution: channel-to-thread mapping that reads across channel planes.
- Forgetting `__syncthreads()` between tile load and reuse, or placing it inside divergent code.
- Narrowing fp32 operands to fp16/bf16 on an fp32 harness; keep the harness dtype (3xTF32 is the allowed compensated path).
