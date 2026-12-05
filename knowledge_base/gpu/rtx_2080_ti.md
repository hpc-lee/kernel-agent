# NVIDIA GeForce RTX 2080 Ti GPU

## Overview
- Architecture: Turing (TU102), sm_75
- 68 SMs, 4,352 CUDA cores, 544 second-generation Tensor cores, 68 RT cores
- Dual-slot PCIe card; launched 2018

## Key Specifications
- Memory: 11 GB GDDR6, 352-bit, 616 GB/s
- L2 cache: 5.5 MB
- TDP: 250 W (Founders Edition 260 W)
- Interconnect: PCIe Gen3 x16, 32 GB/s; NVLink 100 GB/s (2-way)

## Performance (TFLOPS)
| Precision | Dense | With sparsity |
|---|---|---|
| FP32 | 13.45 | - |
| FP64 | 0.42 | - |
| FP16 | 26.9 | - |
| FP16 Tensor Core (FP16 accumulate) | 107.6 | - |
| FP16 Tensor Core (FP32 accumulate) | 53.8 | - |
| INT8 (TOPS) | 215.2 | - |
| INT4 (TOPS) | 430.3 | - |

Turing Tensor cores do not support 2:4 structured sparsity (sm_80+). The
FP32-accumulate tensor rate is half the FP16-accumulate rate, which matters for
mixed-precision training comparisons.

## Architecture Limits (CUDA Programming Guide Table 27, sm_75)
- Registers per SM: 64 K (255 per thread)
- Shared memory: 64 KB per SM (64 KB per block; above 48 KB requires dynamic
  shared-memory opt-in)
- Max threads per SM: 1024; max blocks per SM: 16; max warps per SM: 32
- Warp size: 32; max 1024 threads per block
- Constant memory: 64 KB

## SM Architecture Details (Turing whitepaper, sm_75)
- 68 SMs (cut-down TU102); per SM: 64 FP32 cores, 64 INT32 cores, 2 FP64 cores
  (1/32 of the FP32 rate), 8 second-generation Tensor cores, 1 RT core,
  16 SFUs, and 4 warp schedulers
- Unified L1/shared-memory data cache: 96 KB per SM (maximum 64 KB shared)
- L2 cache: 5.5 MB
- Clock: 1350 MHz base / 1545 MHz boost (reference)

## Notes
- GeForce card: no ECC, no MIG, and no data-center vGPU support.
- NVLink is available for 2-way peer access at 100 GB/s; it is not a
  multi-GPU scale-out fabric like the SXM NVLink on V100/A100/H100.
- No TF32, BF16, or FP8 support (Ampere/Hopper/Ada respectively).
- No `cp.async` (sm_80+) and no TMA; global-to-shared copies go through registers.
- The 1024-thread/SM limit of sm_75 is half of sm_80/sm_90 and must be accounted
  for in occupancy calculations.

## Source
- NVIDIA GeForce RTX 2080 Ti specifications (official/reference table)
- NVIDIA Turing GPU Architecture Whitepaper
- CUDA C++ Programming Guide Table 27 (sm_75)
