# shared_memory_tiled_swizzle

## Overview
<!-- TODO: risk profile stats pending from user -->
- Members (in application order): shared_memory_tiling -> bank_conflict_padding -> access_pattern_swizzling
- Target architecture: all
- Bottleneck type: shared-memory bandwidth (tile staging with bank conflicts)

## Principle
Shared-memory tiling creates the reuse; padding changes the row stride so a warp's accesses spread across banks; swizzling permutes the (row, column) mapping so both the load and the compute phases stay conflict-free. The pad/swizzle must match the tile shape and the vector width used by the tile loader.

CUTLASS encodes the layout and swizzle in `include/cute/swizzle.hpp` (`Swizzle`, `make_swizzle`) and `include/cute/arch/copy_sm90_tma.hpp` (TMA smem swizzle modes).

## Applicable Scenarios
- shared-memory tiles are the hot data path
- NCU shows bank conflicts or short-scoreboard stalls
- tile dimensions create stride-32 or diagonal conflicts
- padding alone cannot cover all access directions

## Code Example
```cuda
// Padded + XOR-swizzled shared tile
float tile[TILE_M][TILE_K + 1];
int swz(int r, int c) { return c ^ (r & (TILE_K - 1)); }
// load: tile[r][swz(r, c)] = gmem[...];
// use : value = tile[r][swz(r, c)];
```

## References
- CUDA C Programming Guide: Shared Memory, bank conflicts, TMA swizzle; CUTLASS: TMA swizzle and shared-memory layout utilities.
- CUTLASS `include/cute/swizzle.hpp` (`Swizzle`, `make_swizzle`)
- CUTLASS `include/cute/arch/copy_sm90_tma.hpp` (TMA smem swizzle modes)
- Member strategy docs: strategies/shared_memory_tiling.md, strategies/bank_conflict_padding.md, strategies/access_pattern_swizzling.md
