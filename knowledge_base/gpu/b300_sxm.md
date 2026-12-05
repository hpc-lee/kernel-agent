# NVIDIA B300 GPU (Blackwell Ultra, SXM)

## Overview
- Architecture: Blackwell Ultra (GB300); compute capability not published;
  compile target sm_103a (verify with `nvcc` / `cudaDeviceProp`)
- Form factor: SXM (GB300 NVL72 / HGX B300)

## Key Specifications
- Memory: 279 GB HBM3E per GPU (GB300 NVL72)
- FP4 performance: 20 PFLOPS sparse per GPU (GB300 NVL72; 1.44 exaFLOPS per
  72-GPU rack)
- Rack configuration: 72 Blackwell Ultra GPUs per GB300 NVL72

## Not included
SM count, memory bandwidth, L2 size, TDP, dense FP4, FP8, INT8, FP64, and clock
figures are not published. Those values are omitted rather than filled from
third-party estimates.

## Hardware Notes
- Blackwell Ultra is tuned for FP4/FP8 inference; no full SM-level specification
  is published.
- The `sm_103a` compile target follows the a-variant policy and must be
  confirmed with the installed CUDA toolchain.
