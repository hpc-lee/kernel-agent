# NVIDIA H20 GPU (SXM5)

## Overview
- Architecture: Hopper (GH100), compute capability 9.0; compile target sm_90a
  (covers baseline sm_90 and adds wgmma/setmaxnreg/DSMEM)
- Form factor: SXM5 (8-GPU HGX board)
- China-market variant; NVIDIA has not published public H20 specifications

## Key Specifications
- Memory: 96 GB HBM3 per GPU
- TDP: 500 W per GPU (SXM5)
- GPU configuration: 8x NVIDIA HGX H20 per Dell PowerEdge XE9680, fully
  NVLink-interconnected

## What is intentionally not included
- H20 SM count, memory bandwidth, L2 size, and TFLOPS figures are not published.
  Those numbers are omitted rather than filled from third-party estimates.
- The PCIe H20 variant is not included because no public NVIDIA or major
  server-vendor specification was found.

## Architecture Facts (Hopper)
- Hopper SM: 128 FP32 cores, 64 FP64 cores, 64 INT32 cores, 4 fourth-generation
  Tensor cores, 16 SFUs, and 4 warp schedulers (generic GH100 architecture; not
  an H20-specific performance claim).
- Hopper features include TMA (cp.async.bulk), wgmma.mma_async, thread-block
  clusters, mbarrier-based synchronization, and the FP8 Transformer Engine.
- Compile with `-arch=sm_90a` for the architecture-specific instructions.
