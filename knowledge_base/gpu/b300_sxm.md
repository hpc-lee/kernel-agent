# NVIDIA B300 GPU (Blackwell Ultra, SXM)

## Overview
- Architecture: Blackwell Ultra (GB300)
- Form factor: SXM (GB300 NVL72 / HGX B300)
- Release: announced 2025-03-18 at GTC; systems expected in H2 2025
- Compute capability: not stated in the official Blackwell Ultra datasheet;
  verify with `cudaDeviceProp` / `nvcc`

## Key Specifications (official Blackwell Ultra datasheet)
- Memory: 279 GB HBM3E per GPU (GB300 NVL72)
- FP4 performance: 20 PFLOPS sparse per GPU (GB300 NVL72; 1.44 exaFLOPS per
  72-GPU rack)
- Rack configuration: 72 Blackwell Ultra GPUs per GB300 NVL72

## Not included
The official Blackwell Ultra datasheet does not publish the SM count, memory
bandwidth, L2 size, TDP, dense FP4, FP8, INT8, FP64, or clock figures. Those
values are omitted rather than filled from third-party estimates.

## Notes
- Blackwell Ultra is tuned for FP4/FP8 inference; the official datasheet does
  not provide a full SM-level specification.
- The `sm_103a` compute-capability label is not taken from the datasheet and is
  therefore not asserted here; confirm it with the installed CUDA toolchain.

## Source
- NVIDIA Blackwell Ultra Datasheet (GB300 NVL72)
- NVIDIA GTC 2025 Blackwell Ultra announcement (2025-03-18)
