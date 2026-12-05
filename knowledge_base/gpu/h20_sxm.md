# NVIDIA H20 GPU (SXM5)

## Overview
- Architecture: Hopper (GH100)
- Compute capability: 9.0
- Compile target: sm_90a
- Form factor: SXM5 (8-GPU HGX board)
- China-market variant; H20-specific SM count, memory bandwidth, L2, and
  TFLOPS are not published

## Key Specifications
- Memory: 96 GB HBM3 per GPU
- TDP: 500 W per GPU (SXM5)
- GPU configuration: 8x NVIDIA HGX H20 per Dell PowerEdge XE9680, fully
  NVLink-interconnected

## Performance
H20-specific TFLOPS figures are not published; omitted.

## Architecture Limits
- Registers per SM: 64 K (255 per thread)
- Shared memory: 228 KB per SM (227 KB per block; above 48 KB requires dynamic
  shared-memory opt-in)
- Max threads per SM: 2048; max blocks per SM: 32; max warps per SM: 64
- Warp size: 32; max 1024 threads per block
- Constant memory: 64 KB

## SM Architecture Details
- Hopper SM: 128 FP32 cores, 64 FP64 cores, 64 INT32 cores, 4 fourth-generation
  Tensor cores, 16 SFUs, and 4 warp schedulers (generic GH100 architecture; not
  an H20-specific performance claim)
- Hopper features: TMA (cp.async.bulk), wgmma.mma_async, thread-block clusters,
  mbarrier-based synchronization, and the FP8 Transformer Engine
- Compile with `-arch=sm_90a` for the architecture-specific instructions

## Hardware Notes
- H20 SM count, memory bandwidth, L2 size, and TFLOPS are not published; omitted
  rather than estimated.
- The PCIe H20 variant is not included because no public NVIDIA or major
  server-vendor specification was found.
