# cache_blocking_prefetch

## Composition
- Members (in application order): cache_blocking_algorithms -> prefetching_strategies -> double_buffering
- Target architectures: all
- Confidence: medium

## How They Fit Together

Cache blocking creates a tile that fits L1/L2; prefetching issues the next tile's loads while the current tile computes; double buffering holds two tile buffers so the load of tile k+1 overlaps the math of tile k. Size the three together: the tile must fit the target cache level, the prefetch distance must cover memory latency, and the double buffer must not drop occupancy.

## Skeleton Code

```cuda
for (int k0 = 0; k0 < K; k0 += BK) {
  prefetch(tile_buf[(k0 / BK + 1) & 1], A, B, k0 + BK);
  compute(tile_buf[(k0 / BK) & 1]);
  __syncthreads();
}
```

## Source
- CUDA C Programming Guide: Device Memory Accesses, cache blocking; CUDA C Best Practices Guide: prefetching and loop unrolling.
