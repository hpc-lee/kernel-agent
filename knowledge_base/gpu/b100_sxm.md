# NVIDIA B100 GPU

## Overview
- Architecture: Blackwell (GB100, dual-die), compute capability 10.0; compile
  target sm_100a (covers baseline sm_100 and adds tcgen05/TMEM)
- Fifth-generation Tensor cores (tcgen05)
- Form factor: SXM
- Release: announced 2024-03-18 at GTC; Blackwell products expected later in 2024

## Key Specifications
- Memory: 192 GB HBM3e, 8 TB/s bandwidth
- L2 cache: not officially disclosed
- TDP: up to 700 W
- Interconnect: NVLink 5, 1.8 TB/s bidirectional; PCIe Gen5

## Performance (TFLOPS, launch figures)
| Precision | Dense | With sparsity |
|---|---|---|
| FP4 | 7,000 | 14,000 |
| FP8 | 3,500 | 7,000 |
| FP64 | 30 | - |

FP16/BF16 figures are not published in the cited launch material and are
omitted rather than estimated.

## Architecture Limits (CUDA Programming Guide Table 27, sm_100)
- Registers per SM: 64 K (255 per thread; setmaxnreg range 24-256 on sm_100a)
- Shared memory: 228 KB per SM (227 KB per block)
- Max threads per SM: 2048; max blocks per SM: 32
- Warp size: 32; max 1024 threads per block
- Constant memory: 64 KB

## SM Architecture Details (CUDA Guide §20.9, sm_100)
- Per SM: 128 FP32 cores, 64 FP64 cores, 64 INT32 cores, 4 fifth-generation tensor cores (tcgen05), 16 SFUs, 4 warp schedulers
- Unified L1/shared-memory data cache: 256 KB per SM; smem carveout options: 0/8/16/32/64/100/132/164/196/228 KB
- Constant cache per SM: 8 KB working set (64 KB total constant memory)
- SM count: NVIDIA does not publish it for B100; third-party estimates conflict (132-148 per package). Query cudaDeviceProp.multiProcessorCount at runtime instead of assuming.

## Notes
- First generation with tcgen05.mma (TMEM tensor memory accumulators), FP4 native support, and second-generation Transformer Engine.
- Compile with -arch=sm_100a for tcgen05/TMEM; plain sm_100 does not expose architecture-specific instructions.
- B100 and B200 share the GB100 dual-die silicon; B100 is the lower-power (700 W) bin.
- NVIDIA does not publish a full B100 datasheet; the figures above come from GTC 2024 launch materials and OEM specifications.

## Source
- NVIDIA Blackwell Architecture Technical Brief (official PDF)
- NVIDIA GTC 2024 Blackwell announcement (2024-03-18)
- CUDA C++ Programming Guide Table 27 (sm_100); Blackwell Tuning Guide
