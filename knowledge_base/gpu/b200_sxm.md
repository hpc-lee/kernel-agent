# NVIDIA B200 GPU

## Overview
- Architecture: Blackwell (GB100, dual-die), compute capability 10.0; compile
  target sm_100a (covers baseline sm_100 and adds tcgen05/TMEM)
- 208 billion transistors
- Fifth-generation Tensor cores (tcgen05)
- Form factor: SXM
- Release: announced 2024-03-18 at GTC; shipping from late 2024

## Key Specifications
- Memory: up to 192 GB HBM3e (HGX/DGX B200 systems ship 180 GB), 8 TB/s bandwidth
- L2 cache: not officially disclosed
- TDP: up to 1000 W
- Interconnect: NVLink 5, 1.8 TB/s bidirectional; PCIe Gen5

## Performance (TFLOPS, dense / with sparsity)
| Precision | Dense | With sparsity |
|---|---|---|
| FP4 | 9,000 | 18,000 |
| FP8/FP6 | 4,500 | 9,000 |
| INT8 (TOPS) | 4,500 | 9,000 |
| FP16/BF16 | 2,200 | 4,500 |
| TF32 | 1,100 | 2,200 |
| FP32 | 75 | - |
| FP64 | 37 | - |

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
- SM count: NVIDIA does not publish it; query cudaDeviceProp.multiProcessorCount at runtime.

## Notes
- Same GB100 dual-die silicon as B100 with a higher power envelope (1000 W vs 700 W), hence higher clocks and throughput.
- tcgen05.mma with TMEM accumulators; TMEM is a scarce per-CTA resource (256 KB) that must be managed explicitly.
- The NVIDIA Blackwell Technical Brief Table 3 lists 7.7 TB/s for the 192 GB config; NVIDIA HGX/DGX B200 documentation quotes 8 TB/s. Both refer to the same HBM3e part.

## Source
- NVIDIA Blackwell Architecture Technical Brief (official PDF, per-GPU table)
- NVIDIA GTC 2024 Blackwell announcement (2024-03-18)
- NVIDIA HGX/DGX B200 documentation (180 GB, 8 TB/s)
- CUDA C++ Programming Guide Table 27 (sm_100); Blackwell Tuning Guide
