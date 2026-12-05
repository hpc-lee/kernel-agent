# GPU Hardware Information Index

Each file contains the hardware specification for one GPU model: datasheet-level
performance figures, per-SM architecture details, and the architecture limits from
the CUDA Programming Guide Table 27. The optimizer agent selects the matching file
by the target GPU and injects it into prompts.

The file stem is the `GPU_MODEL` value (for example `a40`), and the
**Compute Capability** column is the corresponding `GPU_SM` (for example `sm_86`).
That pairing is the contract used by the shared-service preflight: when the runner
script leaves `GPU_MODEL`/`GPU_SM` empty, the service-reported card model is mapped
through this table; when the script supplies them, the supplied values are used.

Scope: NVIDIA data-center/compute GPUs from Volta (V100) onward. Consumer
GeForce and workstation-only Quadro/RTX parts (for example RTX 4090 or RTX A6000)
are not listed here; add a file if a target workload needs one.

| GPU | Compute Capability | SMs | Key notes |
|---|---|---|---|
| [V100](v100.md) | sm_70 | 80 | 16/32GB HBM2 900GB/s; V100S 1,134GB/s; first Tensor cores; no TF32/BF16/FP8 |
| [T4](t4.md) | sm_75 | 40 | 16GB GDDR6 320GB/s, 70W; INT8/INT4 inference; no FP8 |
| [A100](a100.md) | sm_80 | 108 | 40/80GB HBM2e up to 2,039GB/s, 40MB L2 |
| [A800](a800.md) | sm_80 | 108 | China variant: NVLink 400GB/s, memory unchanged; SXM 400W / PCIe 300W |
| [A30](a30.md) | sm_80 | 56 | 24GB HBM2 933GB/s, 165W; GA100 cut-down; no FP8 |
| [A40](a40.md) | sm_86 | 84 | 48GB GDDR6 696GB/s, NVLink 112.5GB/s, no FP8 |
| [A10](a10.md) | sm_86 | 72 | 24GB GDDR6 600GB/s, 150W; A10G variant; no FP8 |
| [L4](l4.md) | sm_89 | 58 | 24GB GDDR6 300GB/s, 72W; FP8; low-power inference |
| [L40](l40.md) | sm_89 | 142 | 48GB GDDR6 864GB/s, 300W; FP8; graphics + compute |
| [L40S](l40s.md) | sm_89 | 142 | 48GB GDDR6 864GB/s, 350W; FP8; higher clocks than L40 |
| [H100](h100.md) | sm_90a | 132 SXM / 114 PCIe | 80GB HBM3 3.35TB/s, 50MB L2, TMA/wgmma; NVL 94GB |
| [H200](h200.md) | sm_90a | 132 | 141GB HBM3e 4.8TB/s, same compute class as H100 |
| [H800](h800.md) | sm_90a | 132 | China variant: SXM 80GB HBM3 3.35TB/s; NVLink 400GB/s; FP64 cut to 1 TFLOPS |
| [H20](h20.md) | sm_90a | 78 (reported) | China variant: 96GB HBM3 4.0TB/s, 400W; compute cut; verify at runtime |
| [B100](b100.md) | sm_100a | not disclosed | 192GB HBM3e 8TB/s, 700W, tcgen05 |
| [B200](b200.md) | sm_100a | 148 (third-party) | 192GB HBM3e 8TB/s, 1000W, tcgen05 |
| [B300](b300.md) | sm_103a | up to 160 (reported) | Blackwell Ultra: 288GB HBM3E 8TB/s, up to 1,400W; FP4/FP8 |

Notes:
- V100 covers SXM2, PCIe, and V100S PCIe variants. H100 covers SXM5, NVL, and
  PCIe. A10 covers the AWS A10G variant.
- B100/B200 SM counts are not published by NVIDIA; 148 for B200 is a third-party
  consensus (2 dies x 74). Query `cudaDeviceProp.multiProcessorCount` at runtime.
- H20 and B300 SM counts are reported/third-party values; NVIDIA has not published
  full official specifications for those variants. Verify at runtime.
- B300 is compute capability 10.3 (`sm_103a`); B200 is 10.0 (`sm_100a`).
  `sm_100` SASS runs on `sm_103` via minor-version forward compatibility, not the
  reverse.
- B200 bandwidth: NVIDIA HGX/DGX documents quote 8 TB/s; the Blackwell Technical
  Brief Table 3 lists 7.7 TB/s for the same 192 GB HBM3e part.
- Official sources archived in /data/lihl/cuda_docs/whitepapers/ (A100/A40/H100/H200
  datasheets, Ampere/Hopper/Blackwell whitepapers, Blackwell Ultra datasheet).
