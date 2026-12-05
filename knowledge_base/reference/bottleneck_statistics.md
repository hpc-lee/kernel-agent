# Bottleneck statistics: NCU metrics → bottleneck classification

Script-managed: regenerated wholesale by kernelbench-bench/
gen_bottleneck_statistics.py from run history; manual edits are
overwritten. Do not edit.

This document is the data-side counterpart of
`src/agents/bottleneck_rules.py` (the runtime rules): thresholds,
profiles and backtest evidence live here for reference and for the next
distillation round; the code is the consumer. Source:
~73k replayed NCU samples (66,891 uncommitted attempts + 6,327 committed
versions, glm-5.3 max campaigns, H800, 2026-10-24/25).

## 1. Strong signatures (BIND rules)

Applied to the dominant kernel's metrics; inside these validated
regions the runtime rules bind the LLM's bottleneck choice
(`classify` -> `strong`), outside them the rules only produce ranked
candidates.

| rule | threshold | verdict | validated recall | backtest evidence |
| ------------------ | --------------------------------------------------- | -------------------------- | ---------------- | --------------------------------------------------- |
| DRAM saturation | DRAM >= 82% (85 for reduction/scan) | memory_bandwidth_saturated | 99% | positive median DRAM 87; all other classes P75 < 53 |
| four-low signature | SM < 26 and MemSOL < 51 and DRAM < 11 and Occ <= 31 | insufficient_parallelism | 52% | the typical fix family is grid/block restructuring |
| barrier stall | #1 stall, >= 17%, >= 1.3x runner-up | synchronization_bound | ~46% | positive median StBar 26.5; other classes P75 <= 13 |

## 2. Bottleneck median profiles (committed versions)

What each bottleneck's NCU profile looked like at the moment of a
committed (winning) diagnosis — the calibration base for every
threshold above and for the `profiler_signals` text in
optimization_database.json.

n = commit 版本数; 中位数 (P25-P75).

| 瓶颈 | n | SM% | MemSOL% | DRAM% | Occ% | Reg | TC% | L1% | L2% | Sec/req | StMem% | StWait% | StBar% | Dur(ms) |
| --------------------------------- | --- | ------------ | ------------ | ------------ | ------------ | -------------- | ---------- | ------------ | ------------ | ----------- | ------------ | ------------ | ------------ | --------------- |
| instruction_mix_suboptimal | 843 | 56.1 (48-68) | 56.5 (43-68) | 10.7 (5-22) | 30.6 (25-49) | 80.0 (63-128) | 2.8 (1-8) | 53.6 (18-75) | 88.4 (74-94) | 5.8 (3-13) | 13.6 (7-23) | 19.0 (15-24) | 5.6 (2-11) | 1.54 (0.5-4.5) |
| compute_throughput_saturated | 841 | 57.1 (39-79) | 57.6 (35-72) | 4.3 (1-18) | 38.5 (24-87) | 64.0 (32-123) | 0.9 (0-4) | 75.3 (37-90) | 88.5 (73-98) | 4.4 (2-12) | 16.0 (8-28) | 16.7 (11-22) | 1.2 (0-7) | 3.69 (0.7-64.7) |
| memory_latency_bound | 802 | 42.7 (29-54) | 60.4 (45-71) | 20.7 (8-42) | 24.9 (19-48) | 96.0 (55-128) | 1.6 (1-4) | 40.8 (11-72) | 80.4 (58-91) | 7.1 (3-16) | 35.0 (24-54) | 14.6 (10-19) | 3.5 (0-9) | 1.58 (0.4-4.4) |
| low_occupancy_register_pressure | 567 | 47.6 (35-58) | 57.9 (43-70) | 13.6 (5-26) | 24.8 (19-37) | 124.0 (64-128) | 3.2 (1-8) | 49.9 (17-74) | 85.3 (70-93) | 7.8 (4-16) | 18.0 (10-34) | 18.8 (13-24) | 6.1 (2-12) | 1.89 (0.6-5.3) |
| high_level_inefficiency | 512 | 51.5 (39-63) | 65.5 (53-78) | 13.8 (6-29) | 30.3 (24-49) | 80.0 (55-128) | 1.9 (1-5) | 51.1 (8-73) | 84.5 (68-94) | 7.9 (4-16) | 17.4 (10-34) | 16.3 (12-22) | 6.8 (3-13) | 1.08 (0.4-2.6) |
| memory_bank_conflicts | 466 | 47.6 (36-60) | 67.2 (54-79) | 9.1 (3-22) | 25.0 (23-49) | 90.0 (51-128) | 2.3 (1-7) | 50.1 (17-76) | 88.1 (74-94) | 8.0 (4-16) | 16.4 (8-29) | 17.5 (11-23) | 5.6 (2-10) | 2.46 (0.9-8.3) |
| low_occupancy_shared_memory | 451 | 46.4 (34-57) | 58.9 (47-70) | 14.1 (6-27) | 24.6 (18-31) | 113.0 (72-128) | 2.3 (1-7) | 42.8 (12-69) | 83.7 (73-93) | 7.8 (3-16) | 19.2 (10-32) | 19.0 (14-25) | 6.2 (2-12) | 1.83 (0.6-4.7) |
| api_overhead_dominant | 407 | 42.4 (14-64) | 52.3 (25-71) | 6.5 (1-21) | 24.9 (12-59) | 64.0 (32-126) | 0.9 (0-3) | 63.5 (17-87) | 79.0 (59-95) | 6.6 (2-16) | 19.5 (10-40) | 13.8 (7-20) | 3.7 (0-12) | 0.73 (0.2-6.5) |
| shared_memory_bandwidth_saturated | 339 | 52.7 (41-61) | 76.7 (66-86) | 13.0 (7-23) | 26.4 (24-48) | 91.0 (64-128) | 3.1 (2-8) | 55.2 (17-76) | 86.2 (76-93) | 7.0 (4-15) | 16.1 (10-26) | 15.8 (11-19) | 6.1 (2-11) | 1.29 (0.6-2.9) |
| insufficient_parallelism | 301 | 7.5 (1-26) | 17.6 (7-51) | 0.7 (0-11) | 12.5 (12-31) | 48.0 (34-96) | 0.1 (0-1) | 52.0 (4-88) | 83.8 (50-97) | 11.7 (3-16) | 41.7 (19-79) | 10.8 (4-19) | 3.2 (0-12) | 0.33 (0.1-7.8) |
| hybrid_bound | 203 | 61.2 (54-69) | 65.2 (58-71) | 16.6 (9-27) | 25.0 (19-42) | 96.0 (64-149) | 2.4 (2-5) | 41.3 (13-73) | 84.3 (74-94) | 6.8 (1-13) | 13.8 (8-22) | 17.5 (13-22) | 8.0 (3-16) | 0.73 (0.3-2.0) |
| dependency_latency_bound | 181 | 50.9 (41-61) | 56.0 (42-66) | 14.3 (5-24) | 24.6 (14-33) | 126.0 (80-154) | 4.4 (1-12) | 38.6 (8-62) | 86.6 (72-93) | 6.7 (3-16) | 10.2 (5-17) | 23.8 (19-29) | 5.6 (3-10) | 1.63 (0.5-3.6) |
| synchronization_bound | 163 | 42.7 (30-57) | 52.8 (27-64) | 10.2 (3-24) | 24.9 (19-49) | 90.5 (63-128) | 1.3 (1-3) | 44.6 (13-68) | 87.4 (69-95) | 5.5 (2-14) | 15.2 (8-23) | 14.8 (10-18) | 26.5 (17-40) | 1.22 (0.4-3.4) |
| cache_inefficient | 107 | 42.7 (25-56) | 67.2 (52-80) | 32.8 (14-53) | 37.1 (24-62) | 64.0 (34-128) | 1.5 (0-4) | 40.1 (11-71) | 68.8 (47-90) | 10.8 (5-19) | 33.4 (15-58) | 13.7 (6-21) | 6.1 (1-11) | 2.00 (0.5-6.4) |
| memory_bandwidth_saturated | 76 | 34.5 (17-50) | 87.1 (83-90) | 87.0 (82-90) | 61.7 (36-92) | 32.5 (28-64) | 0.0 (0-2) | 8.6 (0-50) | 35.2 (6-51) | 12.6 (2-16) | 67.9 (26-86) | 6.3 (3-11) | 1.4 (0-17) | 1.36 (0.7-3.3) |
| l2_bandwidth_saturated | 30 | 47.7 (32-61) | 74.6 (66-82) | 16.8 (10-33) | 24.9 (19-49) | 109.5 (62-128) | 2.7 (1-6) | 40.7 (2-62) | 86.7 (80-97) | 9.9 (3-17) | 17.3 (12-35) | 16.5 (11-21) | 7.9 (1-14) | 0.65 (0.4-1.8) |
| wave_quantization | 15 | 37.1 (33-51) | 68.4 (56-86) | 45.1 (24-86) | 52.1 (23-79) | 48.0 (32-91) | 1.2 (0-3) | 48.7 (0-75) | 51.5 (3-69) | 4.9 (3-16) | 38.4 (13-74) | 10.6 (5-15) | 3.3 (0-10) | 0.19 (0.1-1.5) |
| transfer_bandwidth_limited | 9 | 59.9 (33-82) | 59.9 (19-70) | 3.7 (1-22) | 70.6 (16-94) | 40.0 (32-169) | 1.0 (0-2) | 73.0 (41-87) | 83.6 (75-99) | 1.5 (0-9) | 11.3 (9-21) | 11.7 (9-21) | 0.0 (0-15) | 1.16 (0.4-56.0) |
| thread_divergence_high | 5 | 59.4 (44-83) | 81.0 (64-89) | 31.0 (6-82) | 60.2 (23-84) | 48.0 (31-159) | 0.6 (0-3) | 83.5 (20-89) | 59.8 (49-99) | 5.8 (5-8) | 21.0 (7-35) | 17.0 (13-23) | 0.0 (0-8) | 0.96 (0.4-5.6) |

## 3. Operator-type diagnosis mix

Diagnosis share per operator type (145k labelled diagnosis samples) —
the `_TYPE_PRIORS` source. The operator type is classified once
(Stage 1 STEP 1) and shifts both thresholds and priors.

- **convolution**: instruction_mix_suboptimal 18%, compute_throughput_saturated 14%, memory_latency_bound 11%, low_occupancy_register_pressure 10%, high_level_inefficiency 9%, memory_bank_conflicts 9%
- **elementwise**: memory_latency_bound 67%, instruction_mix_suboptimal 33%
- **gemm**: compute_throughput_saturated 14%, memory_latency_bound 12%, api_overhead_dominant 12%, low_occupancy_register_pressure 10%, instruction_mix_suboptimal 9%, low_occupancy_shared_memory 7%
- **reduction**: memory_latency_bound 16%, insufficient_parallelism 13%, high_level_inefficiency 12%, low_occupancy_register_pressure 8%, instruction_mix_suboptimal 8%, memory_bandwidth_saturated 8%
- **scan**: insufficient_parallelism 24%, memory_latency_bound 17%, memory_bank_conflicts 10%, high_level_inefficiency 9%, low_occupancy_shared_memory 7%, dependency_latency_bound 7%
- **transpose**: memory_latency_bound 26%, low_occupancy_register_pressure 18%, compute_throughput_saturated 18%, high_level_inefficiency 9%, low_occupancy_shared_memory 6%, instruction_mix_suboptimal 6%

## 4. Signature-relief × speedup quadrants

Cross-checking "the diagnosis's signature metric eased" against "e2e
improved": easing alone was NOT a win in roughly half the attempts —
the basis of the verification gate ("dominant-kernel Duration < 0.95x
is the effectiveness bar"; memory_bandwidth_saturated exception: wins
there shrank data volume, DRAM% did not fall).

fixed = 该瓶颈核心指标 base->new 朝预期方向变化 >5%; up = e2e speedup > 1.02x.

| 瓶颈 | 特征指标 | 消除&升 | 消除&降 | 未消&升 | 未消&降 | 判对率 |
| --------------------------------- | ------------- | ------- | ------- | ------- | ------- | ------ |
| memory_latency_bound | stall_mem | 0 | 3649 | 0 | 5171 | 59% |
| low_occupancy_register_pressure | occ | 0 | 2085 | 0 | 4980 | 70% |
| instruction_mix_suboptimal | sm | 0 | 618 | 0 | 5686 | 90% |
| compute_throughput_saturated | sm | 0 | 652 | 0 | 5565 | 90% |
| low_occupancy_shared_memory | occ | 0 | 1565 | 0 | 4001 | 72% |
| high_level_inefficiency | dur_ns | 0 | 1166 | 0 | 3842 | 77% |
| shared_memory_bandwidth_saturated | stall_smem | 0 | 2305 | 0 | 2466 | 52% |
| memory_bank_conflicts | bank_conf | 0 | 2401 | 0 | 2114 | 47% |
| hybrid_bound | dur_ns | 0 | 833 | 0 | 3053 | 79% |
| dependency_latency_bound | stall_wait | 0 | 1218 | 0 | 1892 | 61% |
| synchronization_bound | stall_barrier | 0 | 1610 | 0 | 1052 | 40% |
| memory_bandwidth_saturated | dram | 0 | 640 | 0 | 1690 | 73% |
| api_overhead_dominant | dur_ns | 0 | 683 | 0 | 1327 | 66% |
| cache_inefficient | l1_hit | 0 | 441 | 0 | 1485 | 77% |
| insufficient_parallelism | grid | 0 | 358 | 0 | 1131 | 76% |
| wave_quantization | waves | 0 | 94 | 0 | 422 | 82% |
| l2_bandwidth_saturated | l2_hit | 0 | 23 | 0 | 37 | 62% |

Backtest ceiling (decision-tree CV over the same features): the full
19-label mapping from NCU metrics alone is information-bounded at ~28%
top-1 — which is why these rules ADVISE the LLM in the fuzzy region
(ranked candidates) instead of deciding, and why the reverse direction
(bottleneck => signature) does not hold for 75-80% of samples.
Operator type was tested as a way past this ceiling and rejected
(2026-10-25, same samples): adding op_type as a feature leaves the
ceiling unchanged (27.9% -> 27.9%), and per-type trees score BELOW the
global tree (weighted 26.0% — splitting shrinks each tree's data while
the type's information is already carried by the NCU metrics
themselves). The only per-type trees that beat the global one are
elementwise (42%, n=114) and transpose (46%, n=455) — under 1% of
samples. Hence the current granularity: type enters only as 3
threshold bucketings (DRAM 85 for reduction/scan; StMem 34 for
reduction; gemm/conv low-occupancy demotion) and the _TYPE_PRIORS
reference text for the LLM — not as a classifier input, and the
first-round memo=None gap is deliberately left unfilled.

## 5. Launcher-path statistics (non-kernel route)

The Stage 0.5 route (non-kernel share >= 40%) never sees NCU; its
signals are the measured split. Source: launcher_analysis_samples.csv
(4,166 launcher rounds) joined with technique_outcomes.csv — the data
behind the share-prior sections in database.py's launcher prompt and the
escalation rule.

| band | technique | n | commit% | median speedup |
| ------- | ----------------------------- | ---- | --------------- | -------------- |
| 40-60% | kernel_fusion | 218 | 50% | 1.33x |
| 40-60% | asynchronous_execution | 155 | 43% | 1.16x |
| 40-60% | stream_ordered_allocation | 63 | 43% | 1.61x |
| 40-60% | cuda_graphs | 279 | 24% | 1.30x |
| 40-60% | programmatic_dependent_launch | 130 | 22% | 1.18x |
| 40-60% | persistent_kernels | 216 | 21% | 1.22x |
| 40-60% | api_overhead_stack | 319 | 14% | 1.08x |
| 40-60% | async_sync_elimination | 799 | 12% | 1.06x |
| 60-80% | kernel_fusion | 62 | 71% | 1.81x |
| 60-80% | stream_ordered_allocation | 27 | 70% | 2.29x |
| 60-80% | asynchronous_execution | 51 | 39% | 1.22x |
| 60-80% | programmatic_dependent_launch | 48 | 25% | 1.13x |
| 60-80% | persistent_kernels | 65 | 22% | 1.57x |
| 60-80% | cuda_graphs | 89 | 20% | 1.56x |
| 60-80% | api_overhead_stack | 113 | 12% | 1.09x |
| 60-80% | async_sync_elimination | 364 | 9% | 1.05x |
| 80-100% | stream_ordered_allocation | 45 | 24% | 1.31x |
| 80-100% | kernel_fusion | 162 | 20% | 1.32x |
| 80-100% | api_overhead_stack | 145 | 14% | 1.06x |
| 80-100% | programmatic_dependent_launch | 88 | 12% | 1.10x |
| 80-100% | cuda_graphs | 174 | 11% | 1.11x |
| 80-100% | asynchronous_execution | 222 | 11% | 1.09x |
| 80-100% | async_sync_elimination | 367 | 8% | 1.04x |
| 80-100% | persistent_kernels | 226 | 8% | 1.06x |
| 40-60% | **overall** | 2179 | **22.2%** | 1.14x |
| 60-80% | **overall** | 819 | **21.1%** | 1.38x |
| 80-100% | **overall** | 1429 | **11.8%** | 1.10x |

Diagnosis mix across bands: api_overhead_dominant 97-98% vs
transfer_bandwidth_limited 2-3% in every band (n=4,166) — the A/B
classification carries no share-band signal; the measured signal is on
the technique side.

Share-drop after commit (n=420 with a next-step measurement): MEDIAN 0
points for every launcher technique — committed gains did NOT come from
lowering the non-kernel share itself; do not promise share reduction as
the mechanism.

Failure modes (n=3926): compile_fail 42%, cuda_runtime_error 28%,
numerics_fail 25% — call-structure rewrites are compile/runtime-fragile;
async_sync_elimination additionally carries 39% numerics-fail and 12%
timeout-hang (it changes semantics, not just structure).

## 6. Early-stop statistics (sufficiency checks)

47,849 sufficiency-judgment moments (sufficiency_samples.csv): the
drought x dominant-kernel-DRAM joint distribution behind
_check_sufficient's drought-dram prior. Drought = validated
uncommitted attempts since the last commit (failures do not count);
DRAM% is the dominant kernel's, so the stop-side cells carry the
single-kernel caveat — the prompt conditions them on the per-kernel
split.

Later-commit rate after a NO veto (the rows the prompt's
drought-dram prior is calibrated on; % of runs in that cell
that still committed afterwards, median further gain):

| drought \ DRAM | <70 | 70-82 | 82-90 | 90+ |
| -------------- | ------------- | ------------ | ------------ | ----------- |
| 11-20 | 72% (n=812) | 64% (n=53) | 49% (n=131) | 25% (n=59) |
| 21-60 | 64% (n=17001) | 56% (n=1329) | 42% (n=2615) | 32% (n=740) |
| 61-100 | 52% (n=6107) | 45% (n=714) | 31% (n=1274) | 22% (n=341) |
| 100+ | 35% (n=4900) | 27% (n=551) | 24% (n=1204) | 17% (n=227) |

Action-grade endpoints distilled into the prompt:

- MUST-CONTINUE: DRAM < 70 and drought < 60 -> 64% still committed
  (median gain 1.2x). Uncontaminated by the single-kernel caveat
  (dominant kernel unsaturated => operator unsaturated).
- SAFE-YES: DRAM >= 90 and drought >= 60 -> 68% never committed
  again — but CONDITIONED on the per-kernel split: the DRAM
  reading covers the dominant kernel only.

Launcher share and achieved total speedup showed NO
discriminative power on later commits (48-58% and 28-57%
non-monotonic across bands) — deliberately not in the prompt.

Verdict quality (for reference): only 248 YES in 47.8k checks
(0.5%); 6.9% of them were followed by a further commit (median
1.028x) — the stop side is already conservative; the prior
sharpens both endpoints rather than shifting the balance.
