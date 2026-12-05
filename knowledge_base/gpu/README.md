# GPU Hardware Information Index

Each file contains the hardware specification for one GPU model and one physical
form factor. The optimizer agent selects the matching file by the target GPU and
injects it into prompts.

The file stem is `<GPU_MODEL>_<GPU_FORM_FACTOR>` (for example `a100_sxm` and
`a100_pcie`). **Compute Capability** is the hardware capability reported by the
device (for example `9.0`). **Compile targets** are the `nvcc -arch` values that
are valid for that hardware; the `GPU_SM` resolved by the preflight is the chosen
compile target, not the hardware capability.

Scope: only GPUs with at least **48 GB of per-GPU memory**, used for training or
LLM inference. Both SXM and PCIe variants are retained for cards that have them;
NVL variants are grouped into the PCIe document (`h100_pcie.md`, `h200_pcie.md`).
B100/B200/B300 are SXM-only. A40/L40/L40S/RTX A6000/RTX 6000 Ada/RTX PRO 6000 are
PCIe-only. Cards below 48 GB, GH200/GB200/GB300 superchips, mobile GPUs, and
non-RTX GTX parts are out of scope.

Data sources: NVIDIA official datasheets/product pages/CUDA Programming Guide,
plus official Dell/HPE/Lenovo/Supermicro product guides for OEM-specific data.
Third-party leaks, media summaries, and derived values are not used in the
numeric tables; fields without an official or major-OEM source are marked
`not published` or omitted.

Release dates are maintained in this README only. The per-GPU documents contain
hardware information (architecture, compute capability, compile target, SM
resources, memory, performance, limits, and hardware caveats); source and
release metadata are intentionally not injected into prompts.

| GPU | Form factor | Compute Capability | Compile targets | SMs | Release | Key notes |
|---|---|---|---|---|---|---|
| [A100 SXM4 80GB](a100_sxm.md) | SXM4 | 8.0 | sm_80 | 108 | 2020-11 (80GB); 2020-05 (40GB) | 80GB HBM2e 2,039GB/s; NVLink 600GB/s |
| [A100 PCIe 80GB](a100_pcie.md) | PCIe | 8.0 | sm_80 | 108 | 2020-11 announced; H1 2021 systems | 80GB HBM2e 1,935GB/s; 2-way NVLink 600GB/s |
| [A800 SXM4 80GB](a800_sxm.md) | SXM4 | 8.0 | sm_80 | 108 | 2022-11 | China variant: 80GB HBM2e 2,039GB/s; NVLink 400GB/s |
| [A800 PCIe 80GB](a800_pcie.md) | PCIe | 8.0 | sm_80 | 108 | 2022-11 | China variant: 80GB HBM2e 1,935GB/s; 2-way NVLink 400GB/s |
| [A40](a40_pcie.md) | PCIe | 8.6 | sm_86 | 84 | 2020-10 announced; 2021 Q1 | 48GB GDDR6 696GB/s; NVLink 112.5GB/s; no FP8 |
| [RTX A6000](rtx_a6000_pcie.md) | PCIe | 8.6 | sm_86 | 84 | 2020-10 announced; 2020-12 | 48GB GDDR6 ECC 768GB/s; NVLink 112.5GB/s |
| [L40](l40_pcie.md) | PCIe | 8.9 | sm_89 | 142 | 2022-09 announced; 2022-12 | 48GB GDDR6 864GB/s, 300W; FP8 |
| [L40S](l40s_pcie.md) | PCIe | 8.9 | sm_89 | 142 | 2023-08 announced | 48GB GDDR6 864GB/s, 350W; FP8 |
| [RTX 6000 Ada](rtx_6000_ada_pcie.md) | PCIe | 8.9 | sm_89 | 142 | 2022-09 announced; 2022-12 | 48GB GDDR6 ECC 960GB/s, 300W; FP8 |
| [H100 SXM5](h100_sxm.md) | SXM5 | 9.0 | sm_90a | 132 | 2022-03 announced; 2022 Q3 | 80GB HBM3 3.35TB/s; NVLink 900GB/s |
| [H100 PCIe / NVL](h100_pcie.md) | PCIe | 9.0 | sm_90a | 114 (PCIe) | 2023 (PCIe); 2023-03 (NVL) | PCIe 80GB HBM2e 2.0TB/s; NVL 94GB HBM3 3.9TB/s |
| [H200 SXM5](h200_sxm.md) | SXM5 | 9.0 | sm_90a | 132 | 2023-11 announced; 2024 Q2 | 141GB HBM3e 4.8TB/s; NVLink 900GB/s |
| [H200 NVL](h200_pcie.md) | PCIe | 9.0 | sm_90a | 132 | 2024-11 | 141GB HBM3e 4.8TB/s, 600W; NVLink bridge |
| [H800 SXM5](h800_sxm.md) | SXM5 | 9.0 | sm_90a | 132 | 2023-03 | China variant: 80GB HBM3 3.35TB/s; NVLink 400GB/s; FP64 1TFLOPS |
| [H800 PCIe](h800_pcie.md) | PCIe | 9.0 | sm_90a | not published | 2023-03 | China variant: 80GB HBM2e 2.0TB/s; NVLink 400GB/s; FP64 0.8TFLOPS |
| [H20 SXM5](h20_sxm.md) | SXM5 | 9.0 | sm_90a | not published | not published | Dell XE9680: 96GB HBM3, 500W SXM5; no official SM/bandwidth/TFLOPS |
| [B100 SXM](b100_sxm.md) | SXM | 10.0 | sm_100a | not published | 2024-03 announced | 192GB HBM3e 8TB/s, 700W; tcgen05 |
| [B200 SXM](b200_sxm.md) | SXM | 10.0 | sm_100a | not published | 2024-03 announced; late 2024 | 192GB HBM3e 8TB/s, 1000W; tcgen05 |
| [B300 SXM](b300_sxm.md) | SXM | not published | sm_103a (verify with toolchain) | not published | 2025-03 announced; H2 2025 | 279GB HBM3E/GPU, 20 PFLOPS FP4 sparse (official datasheet); other fields omitted |
| [RTX PRO 6000](rtx_pro_6000_pcie.md) | PCIe | 12.0 | sm_120 | not published | 2025-03 announced | 96GB GDDR7 ECC 1,792GB/s, 600W; 4,000 AI TOPS; no NVLink |

Notes:
- **Compute capability vs compile target**: H100/H200/H800/H20 are compute
  capability 9.0. We use `sm_90a` as the compile target: it covers the baseline
  `sm_90` instruction set and adds Hopper-specific wgmma, setmaxnreg, and DSMEM.
  `sm_90a` is architecture-specific and not forward-compatible to later
  architectures (for example sm_100/sm_103). B100/B200 use `sm_100a` similarly
  (covers baseline sm_100 and adds tcgen05/TMEM). B300 uses `sm_103a` by the
  a-variant policy, but its compute capability is not stated in the official
  datasheet; verify the target with the installed CUDA toolchain.
- `GPU_SM` resolved by the preflight is the chosen compile target. The runner
  script does not set it; the preflight maps the model to the a-variant target,
  compares the device-reported `compute_cap` (for example `9.0`) with the numeric
  base of `GPU_SM` (for example `sm_90a` -> 9.0), and checks that nvcc supports
  the exact target. H100 and H800 both resolve to `sm_90a`; the optional
  `GPU_MODEL=h100` override changes the hardware document, not the SM.
- The 48 GB rule is **per-GPU memory**. A16 is excluded despite 64 GB total
  because each of its four devices has only 16 GB. V100 (max 32 GB), T4 (16 GB),
  A30/A10 (24 GB), A2 (16 GB), and L4 (24 GB) were removed.
- A100/A800 40 GB variants are excluded; only 80 GB SXM4/PCIe variants are
  retained.
- NVL is a PCIe form-factor variant, not a third category: H100 NVL is in
  `h100_pcie.md`, H200 NVL is in `h200_pcie.md`.
- H20 has no public NVIDIA datasheet. Only Dell's official PowerEdge XE9680
  specification is used (96GB HBM3, 500W SXM5, fully NVLink-interconnected); H20
  SM count, bandwidth, L2, and TFLOPS are intentionally omitted. The PCIe H20
  variant is not included because no official NVIDIA or major-server-vendor
  specification was found.
- B300's official Blackwell Ultra datasheet gives 279GB HBM3E/GPU, 20 PFLOPS FP4
  sparse, and the 72-GPU GB300 NVL72 configuration. Other B300 fields are
  omitted until an official source is available.
- H100 PCIe has 114 SMs; H100 NVL is a PCIe form-factor variant with 94GB HBM3.
- Official sources archived in /data/lihl/cuda_docs/whitepapers/ (A100/A40/H100/H200
  datasheets, Ampere/Hopper/Blackwell whitepapers, Blackwell Ultra datasheet).
