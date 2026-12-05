# NVIDIA H800 GPU (SXM5 80GB)

## Overview
- Architecture: Hopper (GH100), compute capability 9.0; compile target sm_90a
  (covers baseline sm_90 and adds wgmma/setmaxnreg/DSMEM); China-market variant
- 132 SMs, 16,896 FP32 cores, 528 fourth-generation Tensor cores
- Form factor: SXM5 (HGX H800)
- Release: 2023-03 (NVIDIA confirmed at GTC 2023)
- Scope: SXM5 80 GB only. The PCIe variant is out of scope.

## Key Specifications
- Memory: 80 GB HBM3, 3.35 TB/s
- L2 cache: 50 MB
- TDP: up to 700 W (SXM5)
- Interconnect: NVLink 400 GB/s (SXM5 via HGX)

## Performance (TFLOPS; tensor figures with sparsity)
| Precision | SXM5 |
|---|---|
| FP64 | 1 |
| FP64 Tensor Core | 1 |
| FP32 | 67 |
| TF32 Tensor Core | 989 |
| BF16 Tensor Core | 1,979 |
| FP16 Tensor Core | 1,979 |
| FP8 Tensor Core | 3,958 |
| INT8 (TOPS) | 3,958 |

## Architecture Limits (CUDA Programming Guide Table 27, sm_90)
- Registers per SM: 64 K (255 per thread)
- Shared memory: 228 KB per SM (227 KB per block)
- Max threads per SM: 2048; max blocks per SM: 32
- Warp size: 32; max 1024 threads per block
- Constant memory: 64 KB

## SM Architecture Details (CUDA Guide §20.8, sm_90)
- Per SM: 128 FP32 cores, 64 INT32 cores, 4 fourth-generation tensor cores
  (FP8 E4M3/E5M2 + Transformer Engine), 16 SFUs, 4 warp schedulers; the GH100
  SM also carries 64 FP64 lanes physically, but H800's FP64 throughput is
  restricted to 1 TFLOPS (SXM5)
- Unified L1/shared-memory data cache: 256 KB per SM (smem carveout 0-228 KB)
- Clock: 1830 MHz tensor-core boost / 1980 MHz FP64+FP32 boost

## Notes
- H800 is the restricted-export variant of H100 for the China market. Two
  restrictions: NVLink is cut to 400 GB/s (H100: 900 GB/s), and FP64 is cut to
  1 TFLOPS. FP32 and all tensor-core formats except FP64 keep H100-class
  throughput.
- Memory capacity and bandwidth are unchanged (80 GB HBM3, 3.35 TB/s).
- Optimization implication: H800 SXM5 behaves like H100 SXM5 for single-GPU
  tensor-core kernels; avoid FP64-heavy work.

## Source
- NVIDIA H800 datasheet (SXM5: FP64 1 TFLOPS, 80 GB HBM3, 3.35 TB/s, 700 W)
- NVIDIA GTC 2023 H800 confirmation (2023-03)
- CUDA C++ Programming Guide Table 27 (sm_90)
