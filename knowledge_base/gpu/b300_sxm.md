# NVIDIA B300 GPU (Blackwell Ultra, SXM)

## Overview
- Architecture: Blackwell Ultra (GB300)
- Compute capability: not published
- Compile target: sm_103a (verify with nvcc / cudaDeviceProp)
- Form factor: SXM (GB300 NVL72 / HGX B300)

## Key Specifications
- Memory: 279 GB HBM3E per GPU (GB300 NVL72)
- Rack configuration: 72 Blackwell Ultra GPUs per GB300 NVL72

## Performance
| Precision | Dense | With sparsity |
|---|---|---|
| FP4 (NVFP4) | not published | 20 PFLOPS |

Only FP4 sparse performance is published; other performance figures are omitted.

## Architecture Limits
Not published; verify with `cudaDeviceProp`.

## SM Architecture Details
Not published; no full SM-level specification is available.

## Hardware Notes
- SM count, memory bandwidth, L2 size, TDP, dense FP4, FP8, INT8, and clock
  figures are not published; omitted rather than estimated.
- FP64 is drastically cut on Blackwell Ultra: the GB300 NVL72 rack spec lists
  100 TFLOPS FP64 / FP64 Tensor Core for all 72 GPUs, i.e. roughly 1.4 TFLOPS
  per GPU (B200: 37 TFLOPS). Do not assume B200-class FP64 throughput.
- The `sm_103a` compile target follows the a-variant policy and must be
  confirmed with the installed CUDA toolchain.
