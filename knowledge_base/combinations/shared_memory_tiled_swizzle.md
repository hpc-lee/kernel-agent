# shared_memory_tiled_swizzle

## Composition
- Members (in application order): shared_memory_tiling -> bank_conflict_padding -> access_pattern_swizzling
- Target architectures: all
- Confidence: medium

## How They Fit Together

Shared-memory tiling creates the reuse; padding changes the row stride so a warp's accesses spread across banks; swizzling permutes the (row, column) mapping so both the load and the compute phases stay conflict-free. The pad/swizzle must match the tile shape and the vector width used by the tile loader.

## Skeleton Code

```cuda
// Padded + XOR-swizzled shared tile
float tile[TILE_M][TILE_K + 1];
int swz(int r, int c) { return c ^ (r & (TILE_K - 1)); }
// load: tile[r][swz(r, c)] = gmem[...];
// use : value = tile[r][swz(r, c)];
```

## Source
- CUDA C Programming Guide: Shared Memory, bank conflicts, TMA swizzle; CUTLASS: TMA swizzle and shared-memory layout utilities.
