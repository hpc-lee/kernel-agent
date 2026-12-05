# NVIDIA H200 GPU (SXM5 141GB)

## Overview
- Architecture: Hopper (GH100), compute capability 9.0; compile target sm_90a
  (covers baseline sm_90 and adds wgmma/setmaxnreg/DSMEM)
- 132 SMs, 16,896 FP32 cores, 528 fourth-generation Tensor cores
- Form factor: SXM5 (HGX H200)
- Release: announced 2023-11-13 at SC23; shipping from Q2 2024
- Scope: SXM5 141 GB only. The NVL variant is out of scope.

## Key Specifications
- Memory: 141 GB HBM3e, 4.8 TB/s
- L2 cache: 50 MB
- TDP: up to 700 W (SXM5)
- Interconnect: NVLink 900 GB/s (SXM5 via HGX)

## Performance (TFLOPS, tensor figures with sparsity)
| Precision | SXM5 |
|---|---|
| FP64 | 34 |
| FP64 Tensor Core | 67 |
| FP32 | 67 |
| TF32 Tensor Core | 989 |
| BF16 Tensor Core | 1,979 |
| FP16 Tensor Core | 1,979 |
| FP8 Tensor Core | 3,958 |
| INT8 (TOPS) | 3,958 |

## Architecture Limits (CUDA Programming Guide Table 27, sm_90)
- Registers per SM: 64 K (255 per thread)
- Shared memory: 228 KB per SM (227 KB per block, above 48 KB needs dynamic opt-in)
- Max threads per SM: 2048; max blocks per SM: 32
- Warp size: 32; max 1024 threads per block
- Constant memory: 64 KB

## SM Architecture Details (CUDA Guide §20.8, sm_90)
- Per SM: 128 FP32 cores, 64 FP64 cores, 64 INT32 cores, 4 fourth-generation
  tensor cores (FP8 E4M3/E5M2 + Transformer Engine), 16 SFUs, 4 warp schedulers
- Unified L1/shared-memory data cache: 256 KB per SM (smem carveout 0-228 KB)
- Clock: 1830 MHz tensor-core boost / 1980 MHz FP64+FP32 boost

## Notes
- Compute silicon is identical to H100; the differentiators are 141 GB HBM3e
  (1.76x H100 SXM capacity) and 4.8 TB/s bandwidth (1.43x).
- Supports TMA, wgmma, clusters, and mbarrier; compile with `-arch=sm_90a`.

## Source
- NVIDIA H200 Tensor Core GPU Datasheet (SXM5)
- NVIDIA SC23 H200 announcement (2023-11-13)
- CUDA C++ Programming Guide Table 27 (sm_90)
