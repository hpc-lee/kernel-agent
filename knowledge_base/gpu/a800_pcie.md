# NVIDIA A800 GPU (PCIe 80GB)

## Overview
- Architecture: Ampere (GA100), compute capability 8.0; compile target sm_80;
  same die as A100, China-market variant
- 108 SMs, 6,912 FP32 cores, 432 third-generation Tensor cores
- Form factor: PCIe
- Release: 2022-11 (NVIDIA confirmed; production in Q3 2022)
- Scope: PCIe 80 GB only. The SXM4 and 40 GB variants are out of scope.

## Key Specifications
- Memory: 80 GB HBM2e, 1,935 GB/s
- L2 cache: 40 MB
- TDP: 300 W (PCIe 80 GB)
- Interconnect: PCIe Gen4 x16, 64 GB/s; 2-way NVLink bridge, 400 GB/s

## Performance (TFLOPS)
| Precision | Dense | With sparsity |
|---|---|---|
| FP32 | 19.5 | - |
| FP64 | 9.7 | - |
| FP64 Tensor Core | 19.5 | - |
| TF32 Tensor Core | 156 | 312 |
| FP16 Tensor Core | 312 | 624 |
| BF16 Tensor Core | 312 | 624 |
| INT8 (TOPS) | 624 | 1,248 |

## Architecture Limits (CUDA Programming Guide Table 27, sm_80)
- Registers per SM: 64 K (255 per thread)
- Shared memory: 164 KB per SM (163 KB per block, above 48 KB needs dynamic opt-in)
- Max threads per SM: 2048; max blocks per SM: 32
- Warp size: 32; max 1024 threads per block
- Constant memory: 64 KB

## SM Architecture Details (CUDA Guide §20.7, sm_80)
- Per SM: 64 FP32 cores, 32 FP64 cores, 64 INT32 cores, 4 third-generation
  tensor cores, 16 SFUs, 4 warp schedulers
- Unified L1/shared-memory data cache: 192 KB per SM (configurable carveout)
- Clock: up to 1410 MHz boost

## Notes
- Same GA100 SM and 108-SM count as the SXM4 A800; the PCIe 80 GB card has
  1,935 GB/s instead of 2,039 GB/s and a 300 W TDP.
- 2-way NVLink bridge is available on the PCIe card (400 GB/s).
- No FP8 support (FP8 starts at sm_89).

## Source
- NVIDIA A800 OEM specifications (PCIe 80 GB)
- NVIDIA statement on A800 availability (2022-11, as reported by Reuters and
  Bloomberg)
- CUDA C++ Programming Guide Table 27 (sm_80)
