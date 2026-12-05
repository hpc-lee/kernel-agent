# GPU Hardware Information Index

Each file contains the hardware specification for one GPU model: datasheet-level
performance figures, per-SM architecture details, and the architecture limits from
the CUDA Programming Guide Table 27. The optimizer agent selects the matching file
by the target GPU and injects it into prompts.

The file stem is the `GPU_MODEL` value (for example `a100`), and the
**Compute Capability** column is the corresponding `GPU_SM` (for example `sm_80`).
That pairing is the contract used by the shared-service preflight: when the runner
script leaves `GPU_MODEL`/`GPU_SM` empty, the service-reported card model is mapped
through this table; when the script supplies them, the supplied values are used.

Scope: **SXM/HGX data-center GPUs only**, with at least **48 GB of per-GPU
memory**, used for training or LLM inference. The knowledge base contains the
SXM variants of A100/A800 (SXM4 80 GB), H100/H200/H800/H20 (SXM5), and the
SXM-only B100/B200/B300. PCIe/NVL variants, A100/A800 40 GB variants, all
PCIe-only cards (A40, L40, L40S, RTX A6000, RTX 6000 Ada, RTX PRO 6000), all
cards below 48 GB, GH200/GB200/GB300 superchips, mobile GPUs, and non-RTX GTX
parts are out of scope.

| GPU | Compute Capability | SMs | Key notes |
|---|---|---|---|
| [A100](a100.md) | sm_80 | 108 | 80GB SXM4 HBM2e 2,039GB/s; 40MB L2; PCIe/40GB excluded |
| [A800](a800.md) | sm_80 | 108 | 80GB SXM4 HBM2e 2,039GB/s; NVLink 400GB/s; PCIe/40GB excluded |
| [H100](h100.md) | sm_90a | 132 | 80GB SXM5 HBM3 3.35TB/s, 50MB L2, TMA/wgmma; NVL/PCIe excluded |
| [H200](h200.md) | sm_90a | 132 | 141GB SXM5 HBM3e 4.8TB/s; NVL excluded |
| [H800](h800.md) | sm_90a | 132 | China variant: 80GB SXM5 HBM3 3.35TB/s; NVLink 400GB/s; PCIe excluded |
| [H20](h20.md) | sm_90a | 78 (reported) | China variant: 96GB SXM5 HBM3 4.0TB/s, 400W; compute cut; PCIe excluded |
| [B100](b100.md) | sm_100a | not disclosed | SXM: 192GB HBM3e 8TB/s, 700W, tcgen05 |
| [B200](b200.md) | sm_100a | 148 (third-party) | SXM: 192GB HBM3e 8TB/s, 1000W, tcgen05 |
| [B300](b300.md) | sm_103a | up to 160 (reported) | SXM: 288GB HBM3E 8TB/s, up to 1,400W; FP4/FP8 |

Notes:
- The 48 GB rule is **per-GPU memory**. A16 is excluded despite 64 GB total
  because each of its four devices has only 16 GB. V100 (max 32 GB), T4 (16 GB),
  A30/A10 (24 GB), A2 (16 GB), and L4 (24 GB) were removed.
- For cards with both SXM and PCIe versions, only SXM/HGX is included:
  A100/A800 SXM4 80 GB; H100/H200/H800/H20 SXM5; B100/B200/B300 SXM. Their
  PCIe/NVL variants and the A100/A800 40 GB variants are out of scope.
- SXM/HGX is the performance-leading form factor and is intentionally preferred:
  higher power/clock headroom, higher HBM bandwidth, and NVLink scale-out
  (H100 SXM5: 3.35 TB/s vs H100 PCIe 2.0 TB/s; A100 SXM4: 2,039 GB/s vs PCIe
  1,935 GB/s; H100 SXM5 has 132 SMs vs 114 on the PCIe card). NVL variants trade
  clocks for memory capacity; PCIe cards are lower-power/easier to deploy but
  have a lower performance ceiling.
- PCIe-only cards (A40, L40, L40S, RTX A6000, RTX 6000 Ada, RTX PRO 6000) were
  removed: they have no SXM version and are not representative of SXM/HGX
  training performance. RTX cards are out of scope.
- H100/H200/H800/H20 are SXM5 only in this knowledge base. B300 covers the
  HGX B300 NVL8 / GB300 variants (SXM-based systems).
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
