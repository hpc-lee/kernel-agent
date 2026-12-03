# GPU Hardware Information Index

Each file contains the hardware specification for one GPU model: datasheet-level
performance figures, per-SM architecture details, and the architecture limits from
the CUDA Programming Guide Table 27. The optimizer agent selects the matching file
by the target GPU and injects it into prompts.

| GPU | Compute Capability | SMs | Key notes |
|---|---|---|---|
| [A40](a40.md) | sm_86 | 84 | 48GB GDDR6 696GB/s, NVLink 112.5GB/s, no FP8 |
| [A100](a100.md) | sm_80 | 108 | 40/80GB HBM2e up to 2,039GB/s, 40MB L2 |
| [A800](a800.md) | sm_80 | 108 | China variant: NVLink 400GB/s, memory unchanged; SXM 400W / PCIe 300W |
| [H100](h100.md) | sm_90a | 132 SXM / 114 PCIe | 80GB HBM3 3.35TB/s, 50MB L2, TMA/wgmma; NVL 94GB |
| [H200](h200.md) | sm_90a | 132 | 141GB HBM3e 4.8TB/s, same compute class as H100 |
| [H800](h800.md) | sm_90a | 132 | China variant: SXM 80GB HBM3 3.35TB/s; NVLink 400GB/s; FP64 cut to 1 TFLOPS |
| [B100](b100.md) | sm_100a | not disclosed | 192GB HBM3e 8TB/s, 700W, tcgen05 |
| [B200](b200.md) | sm_100a | 148 (third-party) | 192GB HBM3e 8TB/s, 1000W, tcgen05 |

Notes:
- B100/B200 SM counts are not published by NVIDIA; 148 for B200 is a third-party
  consensus (2 dies x 74). Query cudaDeviceProp.multiProcessorCount at runtime.
- B200 bandwidth: NVIDIA HGX/DGX documents quote 8 TB/s; the Blackwell Technical
  Brief Table 3 lists 7.7 TB/s for the same 192 GB HBM3e part.
- Official sources archived in /data/lihl/cuda_docs/whitepapers/ (A100/A40/H100/H200
  datasheets, Ampere/Hopper whitepapers, Blackwell Architecture Technical Brief).
