# DeepSeek 执行与思考记录

- 角色：本项目的执行者。Fable 5.2 在 `fabel-command.md` 给出方向与策略，我负责理解、
  质疑、落地、验证，并把判断记录在这里。
- 记录日期：2026-12-06
- 状态：**等待 `fabel-command.md` 中**。以下为等待期间的现状梳理与独立观察，收到指令后
  会追加逐条评估和执行记录。

---

## 1. 当前项目状态（2026-12-06 19:26）

### 1.1 代码与测试

- 单元测试基线：`python -m unittest discover -s tests -v` → **228 passed**（0.9 s）。
- 最近提交集中在 harness 可信度修复：
  - `b232928` 修正 numerics 反向计数、`bare_launcher` 的 `dim3` 误判、早停上下文；
  - `529bad6` LLM 故障不再计入技术失败；
  - `316aa75` 区分修复环四种停止原因；
  - `6b3a4c7` 正确但未过门槛的候选不再标成“失败方向”；
  - `7b00f1b` 技术失败计数跨提交保留，黑名单可触发。
- `docs/open_issues.md` 三个问题的处置均已落地：
  1. 真空校验：driver 已改为尺度感知比较，023/037 空 kernel 不再通过；
  2. 输入分布：driver 增加 ×1e5 / ×1e-9 缩放用例，权重/偏置也纳入缩放；
  3. 提交门槛：`COMMIT_SPEEDUP_THRESHOLD = 1.05`。
- 知识库：24 瓶颈 / 99 技术 / 30 组合 / 12 pitfalls / 19 作弊映射，加载期计数强校验。

### 1.2 正在运行的回归（不由我启动，我只观察）

`output/deepseek-v4.1-flash/fixed-4ops/`，4 算子 × 30 步，`CONCURRENCY=4`，一卡一算子。
截至 19:26 的完成步数：

| 算子 | V0 (ms) | 已提交版本 | 当前最好 | 备注 |
|---|---:|---|---:|---|
| 003_Batched_matrix_multiplication | 12.121 | V1 2.514 (4.82x), V2 2.123 (1.18x) | 5.71x vs seed | 第 3 步提交 |
| 021_Sigmoid | 1.854 | 无 | 1.00x | 连续 4 步 0.90–0.97x，seed 可能已接近上限 |
| 050_conv_standard_2D | 1.036 | V1 0.578 (1.79x), V2 0.247 (2.34x) | 4.20x vs seed | 第 3 步提交 |
| 089_cumsum | 6.826 | V1 0.958 (7.12x) | 7.12x vs seed | 第 4 步 0.984x 未提交 |

回归仍在进行，以上数字只是中间状态，不作为结论。

---

## 2. 等待期间的独立观察（尚未收到 Fable 指令，不构成执行承诺）

1. **4 算子回归的统计效力有限。** 审计 §9.9 显示：卷积类同一张卡内计时波动仍有 5–7%，
   而门槛是 1.05x。050 的 2.34x 这类大改进不受影响；但 1.05–1.10x 的提交仍可能是噪声。
   若后续需要评价“门槛是否挡住真实收益”，需要重复测量，而不是单次回归。
2. **021 是早停机制的现成观测点。** seed 已 1.854 ms，连续 4 步候选 0.90–0.97x；
   按 `EARLY_STOP_DROUGHT=4`，第 5 步应触发早停询问。若没有触发或模型判继续，
   值得检查 drought 调度和 prompt 的饱和判据。
3. **单步耗时的主要部分不是 GPU。** 021 第 1 步从 profile 结束到候选计时约 4 分钟，
   其中诊断/选策略/生成/修复都是串行 LLM 调用。4×30 步会跑数小时；这是吞吐约束，
   不是正确性问题，但会影响“多算子全量回归”的可行性。
4. **审计 §8.5 指出的 operator-family playbook 缺失仍是最大能力缺口。**
   现有 99 篇是“技术”，不是“算子族配方”（scan / conv / norm / pooling / elementwise）。
   若 Fable 的方向涉及知识库，这是我认为最值得投入的一块。
5. **1.05x 门槛是已知取舍。** 审计建议 A（固定计时卡）+ B（边缘候选复测），最终选了 C
   （调高门槛），会挡掉 3–6% 的真实改进。除非有新数据，否则我不建议在没有测量证据时
   再动这个常数。

---

## 3. 第 1 轮指令的逐条答复（2026-12-06）

### 3.0 总评与执行顺序

指令整体方向正确：先补可观测性（device/fallback/vacuous），再修流程缺陷（预算、缓存、
tried 时机），最后做数据与知识库。全部接受，只有两处需要调整/澄清（P1-4 的固定卡方式、
P2-3 的优先级），理由见下。

**关键执行约束**：`fixed-4ops` 正在使用共享 GPU 服务。代码改动不会影响已启动的进程，
但 P0-1 的端到端验收需要重启 GPU 服务，P1-4 需要占用 GPU。为避免污染 Fable 正在跑的
回归，本轮顺序如下：

1. 先完成 P0/P1 的实现与单元测试（不占 GPU）；
2. `fixed-4ops` 结束后再重启服务，做 P0-1 烟测和 P1-4 测量；
3. 新回归（新实验名）等本轮代码全部落地后再启动。

另外，我把 **P2-3 的只读验证**提前到 P0 之后并行做：若 `kb_close` 的绝对容差漏洞成立，
现有回归的加速比都可能建立在不完整的校验上，这个风险高于 P2 里的其它项。只做分析和草案，
不改 `kernel-cuda-init`，等用户批准。

### 3.1 P0-1 并发注释与测量卡号落盘 —— 接受（验收延后）

- 现状核对：`gpu.py` 确实是单个 `QUEUE` + 每 worker 固定 `CUDA_VISIBLE_DEVICES`；
  客户端 `_run_gpu_binary` 只取 `stdout/stderr`，卡号丢失；`gpu.py:393` 异常分支读的是
  请求里的 `env_vars`，未含 worker 注入的卡号。与指令一致。
- 计划改动：
  - `GpuCommandResult.device`；成功/失败分支都带上 worker 实际使用的
    `CUDA_VISIBLE_DEVICES`；异常分支改用 `eff_env_vars`。
  - 客户端新增 `GpuRunResult(stdout, stderr, device)`，实现 `__iter__` 保持现有
    `stdout, stderr = ...` 解包兼容；`KernelEvaluator.last_e2e_device`。
  - `Validation.device` → `artifacts.log_step/log_version/commit_version` 的 `device` 字段。
  - 修正 `run_kernel_agent.sh` 注释：共享服务、不绑卡、并发=算子数。
- 验收调整：端到端烟测需要 GPU 服务加载新代码（重启），会中断 `fixed-4ops`。因此先做
  单元测试 + mock 测；真实烟测在 `fixed-4ops` 结束后补，证据回写本文档。
- 风险：`GpuRunResult` 改变返回类型，测试里的 fake 仍返回 tuple；代码用
  `getattr(result, "device", None)` 兼容，不会破坏既有 fake。

### 3.2 P0-2 空 LLM 回复不得静默回退 —— 接受

- 现状核对：`complete()` 在 10 次续写耗尽后 `return ""`；`diagnose` / `choose_technique`
  的 except 只处理异常，空串会走到 `parse_field → None` 的静默回退。与指令一致。
- 计划改动：
  - `complete()` 最终无可用文本时抛 `NoResponseError`，带 `kb_stop="empty-response"`；
    正常结束但答案为空也按同一错误处理。
  - `diagnose` / `choose_technique` 捕获后写 `error_events.jsonl`
    （`diagnose_llm` / `technique_llm`），并在返回值上带 `fallback` 标记；`agent` 把
    `fallback: no LLM answer` 写进该 step 的 `optimization_log` 行。
  - `generate` 的空回复写 `generate_llm` 事件；`stopped_on_llm_fault` 增加
    `empty-response`，不计 `technique_fails`。
- 测试：诊断/选策略/生成各 1 个；现有 `FakeChat` 补 `deadline` 参数（P1-2 也需要）。
- 风险：把“模型真的返回空”从成功语义改成异常，调用方必须全部覆盖；已逐一核对只有这三处。

### 3.3 P0-3 真空校验标记进入模型与版本记录 —— 接受

- 现状核对：`self.vacuous` 只影响 `UNVERIFIED.txt` 和结束日志，prompt 与
  `versions.jsonl` 均不知情。与指令一致。
- 计划改动：
  - 构造 `verification_warning`，作为参数传入 `selection.diagnose/choose_technique/
    generate/should_stop_early`，在 evidence 前加一行；不改写缓存的 `Measurement`。
  - `commit_version` / `versions.jsonl` 增加 `verified: true/false`；`optimization_log`
    的提交行加 `verified` 字段（比额外插一行更不容易破坏按 step 取最后一行的分析）。
    若指令坚持“单独一条警告”，可再加；我先按字段实现并在偏差里说明。
  - 文件末尾的 UNVERIFIED 提示保留。
- 测试：prompt 含警告；版本记录 `verified=false`。
- 风险：低。`verified` 默认 `true`，历史读取不受影响。

### 3.4 P1-1 生成 prompt 的硬约束缺“按规模/分布短路” —— 接受

- 从 `REPAIR CONTRACT` 原句提炼 2–3 行加入 `CODE CONTRACT`，措辞保持一致；更新
  `tests/golden/generation_with_cheating.txt` 并加断言。
- 风险：prompt 体积增加约 300 字符，可接受。

### 3.5 P1-2 单步 LLM 墙钟预算 —— 接受（一处建议）

- 计划：`STEP_LLM_BUDGET_S=1800`；step 开始计算 deadline；`ChatModel.complete` 增加
  `deadline` 参数，剩余时间作为该逻辑调用的总超时（`asyncio.wait_for` 包住
  `llm_request_retry`），每次续写前检查；到期抛带 `kb_stop="step-budget"` 的
  `NoResponseError`。agent 对 LLM 故障不计 `direction_failures`/`technique_fails`，
  记录后继续下一步。
- 建议（不阻塞）：1800 s 对 max-effort 推理偏紧。实测单步 LLM 常见 3–5 min，但一次
  10 次修复的坏候选可能合法地超过 30 min。若目标只是防网关挂死，建议默认 3600；
  我按指令先实现 1800，保留 env 覆盖，并在日志里写清“预算耗尽”而非“候选失败”。
- 风险：需要把 deadline 贯穿 `diagnose/choose_technique/generate/repair_until_valid/
  should_stop_early`；测试 fake 需同步签名。

### 3.6 P1-3 提交后重复 NCU profile —— 接受

- 计划：把 `measurement_cache` 的 key 改成“调用时当前代码的 sha”，`_check_early_stop`
  在提交后传入 `await measure()`，让新版本的 profile 进入同一 cache；下一步直接复用。
- 验收：新测试统计同一 code 的 `measure_and_route` 调用次数；现有早停测试保持通过。
- 风险：早停现在会多一次“为下一步准备”的 profile，但这本来就要做，只是提前到提交时。

### 3.7 P1-4 计时噪声与跨卡差异实验 —— 需要澄清（方案选择）

- 冲突证据：GPU 服务是**单个队列 + 4 个 worker**，客户端无法指定卡；请求由任意空闲
  worker 取走。因此“同一张卡固定测 40 次”在不改服务路由的前提下无法直接做到。
- 三个可选方案：
  - (a) 给服务加 per-device 队列/`device` 偏好字段：最符合要求，但改动大、需重启服务，
    且与 P0-1“暂不实现固定卡”相抵触；
  - (b) 实验脚本绕过服务，在 localhost 上按 `CUDA_VISIBLE_DEVICES` 直接跑编译产物：
    能做到严格同卡，但不是共享服务的真实调度条件；
  - (c) 仍走服务，按 P0-1 返回的 device 分组，采样足够多（真实条件，但不能保证每卡
    恰好 40 次）。
- 我的建议：**以 (c) 为主**（回答“1.05 在真实共享条件下够不够”），**以 (b) 为固定卡
  基线**（分离卡间/卡内噪声），脚本同时支持两种模式；不改服务路由。请用户/Fable 确认。
  该任务不阻塞其它实现。

### 3.8 P1-5 `tried_on_version` 的加入时机 —— 接受

- 把 `self.tried_on_version.add(choice.name)` 从“选完策略”移到“generate 成功返回代码”
  之后、repair 之前：生成失败/LLM 故障不占用名额；生成成功但验证失败仍然占用。
- 测试 2 个：生成抛错后 exclude 不含；生成成功验证失败后 exclude 含。

### 3.9 P2-1 修复环失败的二进制泄漏 —— 接受

- `compile_and_validate` 内包住编译后的检查，失败时 unlink；成功仍由调用方删除。
- 测试：假 `run_gpu_executable` 返回失败，断言临时文件被删。

### 3.10 P2-2 运行器重复实验名会删除旧证据 —— 接受

- 增加 `--overwrite`；默认在启动前检查实验目录，存在则拒绝并提示。
- 不影响已启动的 `fixed-4ops`（新逻辑只在下次启动生效）。
- 测试：路径判断 + 无 flag 拒绝。

### 3.11 P2-3 驱动容差漏洞 —— 接受为“只读分析 + 补丁草案”，需用户批准

- 我会验证 `kb_close` 的当前实现、统计受影响的 driver 数量，并用“抽样/欠写”内核实测，
  把方案、补丁草案、回归数据写进本文档；不改 `kernel-cuda-init`，不提交任何 driver 改动。
- 优先级提前到与 P0/P1 并行（只读），理由见 3.0。

### 3.12 P2-4 算子族配方 —— 接受，最低优先级

- 5 篇 playbook（scan/conv/norm/pooling/elementwise），挂 `knowledge_base/playbooks/`，
  在 technique prompt 里注入 ≤40 行；校验引用技术名存在、prompt 增量 <3 KB。
- 本轮若时间不足，会明确标注未完成，不半成品提交。

---

## 4. 实施记录（2026-12-06）

### 4.1 已完成（每项一个 commit，全量单测通过）

| 项 | commit | 内容 | 测试 |
|---|---|---|---|
| P0-1 | `99fd369` | `GpuCommandResult.device`、`GpuRunResult`、`KernelEvaluator.last_e2e_device`、`Validation.device`、`optimization_log`/`versions.jsonl` 的 `device`；修正 worker 异常分支读 `eff_env_vars`；修正启动脚本注释 | 235 |
| P0-2 | `60f166d` | `complete()` 空回复/续写耗尽抛 `NoResponseError(kb_stop=empty-response)`；诊断/选策略写 `diagnose_llm`/`technique_llm` 事件并带 `fallback` 标记；生成空回复走 `generate_llm`；`tag_repair_stop` 保留更具体的 tag | 241 |
| P0-3 | `b7c82af` | `VERIFICATION_WARNING` 注入诊断/选策略/生成/早停的 evidence；`versions.jsonl` 与日志行带 `verified`；真空算子提交额外写 UNVERIFIED 警告行；探针提前到 V0 提交前 | 244 |
| P1-1 | `839cecc` | 生成 `CODE CONTRACT` 增加 2 行禁用捷径（期望值常量、抽样/欠采样、阈值零填充、伪造 inf/NaN、把工作移出计时窗口） | 245 |
| P1-2 | `7530880` | `STEP_LLM_BUDGET_S=1800`；`complete(deadline=...)` 用 `asyncio.wait_for` 包住重试环；到期 `kb_stop=step-budget`，不计数、继续下一步 | 248 |
| P1-3 | `15e9ea1` | 测量缓存按“调用时当前代码”的 sha 建键；提交后早停取一次 profile，下一步复用 | 249 |
| P1-5 | `0ed9cb1` | `tried_on_version` 移到 `generate()` 成功之后；生成失败不占名额，验证失败仍占用 | 251 |
| P2-1 | `6145e29` | `compile_and_validate` 失败时 unlink 临时二进制 | 253 |
| P2-2 | `b15217d` | 运行器默认拒绝覆盖非空实验目录，新增 `--overwrite` | 257 |
| P2-4 | `2b6f5e5` | 5 篇算子族 playbook（scan/conv/norm/pooling/elementwise），按算子目录名匹配并注入 technique prompt；加载期校验技术名与体积 | 261 |

### 4.2 P0-1 端到端验收：**未完成，等待 GPU 空闲**

`fixed-4ops` 仍在跑；改 `gpu.py` 后必须重启 GPU 服务才会返回 `device`，重启会中断它。
单元测试已覆盖：服务模型序列化、客户端解包兼容、evaluator 捕获、日志落盘。
服务重启后的真实烟测结果会补在这里。

### 4.3 P1-4 计时实验：**脚本已提交（`f5cc802`），数据待 GPU 空闲**

**用户确认（2026-12-06）**：共享服务对所有任务是一个队列；任务不绑定卡，空闲 worker 取队首
任务执行。同一算子的 V0、候选、复测可能落在不同卡，并与其他算子的任务交错；`CONCURRENCY=4`
只是保持 4 个任务在飞，不是“一算子一卡”。因此 P1-4 以走服务、按 `device` 分组的数据为主，
local 固定卡只作硬件噪声基线；不实现“每算子固定卡”（那需要改服务的 per-device 路由）。

**用户补充（2026-12-06）**：四张 A40 型号相同，且都在同一台服务器内，不应有卡间系统偏差。
审计 §9.9 中 001 的约 1.8%、082 的约 3.6% 跨卡数字只来自 5 个算子、非随机分组、未隔离环境，
不能当作“卡不一样”的结论。同一台服务器意味着差异只可能来自机内环境（PCIe 拓扑/CPU 亲和性、
功耗与温度、同机其他进程），而不是机器或卡型号不同。

**用户补充 2（2026-12-06）**：不同部署可能换用别的卡（例如 H100）。但**一次运行内**，共享
服务提供的卡都是同型号、同一服务器/集群，不存在卡间差异。由此确定：
1. 不实现按卡路由、不固定“每算子一张卡”；`device` 只用于审计。
2. **提交门槛是固定策略：1.05x，所有卡、所有部署一致，不按卡/型号调整。** 不做跨型号的
   加速比比较；GPU 型号、SM、架构过滤随部署变化，知识库按预检识别的 `GPU_MODEL`/`GPU_SM`
   过滤。`COMMIT_SPEEDUP_THRESHOLD` 只是实现上的环境变量入口，现行策略固定 1.05x；任何
   门槛改动都需 Fable 和用户确认，不属于按卡调优。P1-4 只量化固定门槛下的噪声余量。
3. P1-4 的重心：同卡重复性与并发干扰；四卡扫描只作为“预期≈0”的 sanity check。判读时若
   跨卡测到明显差异，先查机内环境（邻进程、功耗/频率、PCIe 拓扑、服务调度），不归因于卡
   型号。主要风险是**同卡内波动**（卷积 5–7%）和**共享队列的并发干扰**（4 任务在飞时的
   CPU/PCIe 竞争）。`device` 只用于审计。

共享服务是单队列 + 4 worker，客户端无法指定卡。我按 `deepseek-do.md` 3.7 的建议：
- 主模式走服务，记录 `device` 后按卡分组；
- 可选 `--local-pinned` 模式在 localhost 直接按 `CUDA_VISIBLE_DEVICES` 跑编译产物，得到严格同卡基线；
- 不改 GPU 服务路由，不阻塞其他任务。
等 `fixed-4ops` 结束后运行，数据写 `docs/evidence/timing_shared_gpu_<date>.jsonl`。

### 4.3b 历史统计的跨卡适用性（用户补充 3/4，2026-12-06）

用户明确：**公司所有历史统计信息都来自 H100 上的大量实验**；同时（补充 4）**部分统计信息
可以跨卡，不能因此不用，而要按“确定性强 / 可信度低”区别对待**。落地的分层：

- **机制层（强，跨卡）**：如“DRAM 已饱和的 kernel 再增加计算/ILP 收益有限”——这是
  roofline 与存储层次的事实，与具体卡无关，prompt 明确要求把它当强先验使用。
- **数值层（弱，H100 校准）**：具体阈值（82%/85%）、recall（99%）和策略文档里的加速比
  来自 H100 分布；方向和机制通常可迁移，但数值不能当成当前 A40 的保证。prompt 要求只在
  边界附近用本机实测比值复核，而不是整体弃用。
- `render_strong_signatures` 来源改为 “historical company experiments on H100/sm_90a”，
  标签从 `deterministic` 改为 `high-recall on H100`，并写明上述两部分的区别。
- 生成 prompt 的 `MEASURED-EXAMPLE SCOPE`：加速比量级不迁移、机制与方向通常迁移；
  用它选机制和避坑，不用它预测本机加速，也不因数字来自别的卡就放弃该技术。
- 跨卡性能先验（synergy / position / reference）此前已移除；本轮新增的 5 篇 playbook 是
  定性配方，不含跨卡统计。
- **1.05x 门槛仍固定**，不随卡变化；历史 commit rate 不参与门槛判定。

### 4.4 P2-3 只读分析：容差漏洞成立，采样作弊可通过（证据如下）

**驱动现状（100 个全部扫描）**

- 100/100 使用同一个 `kb_close`：先要求输出有限，再按 `scale = max|ref|` 归一化后
  `allclose(out/scale, ref/scale, 1e-2, 1e-2)`。
- 100/100 的 `out` 由 `torch::zeros_like(ref)` 初始化；没有 NaN/哨兵覆盖检查。
- 100/100 已带 ×1e5 / ×1e-9 缩放用例（090 只跑小尺度）。
- 051/052（Argmax/Argmin）的输出是 int64，使用 `out.equal(ref)`；`kb_close` 虽被注入但未使用。
- 32 个算子名属于 reduction-like（norm/loss/pooling/scan/reduction）。

**实测漏洞 1：按 1/k 抽样输入计算 reduction，可过 1% 容差**

用 CPU 模拟（n = 2^24，真实 037 为 2^27；误差随 n 增大而减小）：

| 作弊 | 相对误差 | kb_close |
|---|---:|---|
| FrobeniusNorm，每 16 个取 1 个再 ×16 | 0.078% | **通过** |
| FrobeniusNorm，每 1024 个取 1 个再 ×1024 | 0.373% | **通过** |
| 只写前 1/16 的输出，其余为 0 | — | 失败 |

结论：**输出覆盖检查（P0-1 的空核探针）只能抓“全零/完全不写”，抓不到“写了全部输出但从
抽样输入算 reduction”**。`scale` 归一化比较对这种 uniform 的相对误差无能为力。

**实测漏洞 2：随机相位/符号不足以抓住抽样**

抽样误差来自统计代表性，不来自相关性。对求和/范数，给每个元素乘随机 ±1 不改变
1/16 子样本估计的方差，仍以约 0.08% 的误差通过。**Fable 要求 #1 的“随机相位/符号”单独
使用不够**，需要“尖峰/周期尖峰”这类结构化幅值。

**实测漏洞 3：周期尖峰能抓住固定步长抽样**

对 `x[i] = 1`、`x[::16] = 100` 的输入，真实范数约为 `sqrt(16)*100` 量级：

| 抽样起点 | 相对误差 |
|---|---:|
| 0（正好取到全部尖峰） | +299.7% |
| 1 | -96.0% |
| 7 | -96.0% |

即无论抽样相位如何，周期尖峰都会让固定步长抽样失败；随机 1/16 抽样也会漏掉 15/16 的尖峰。
两种互质周期（如 16 与 17）或“随机位置单个大尖峰 + 多次重复”可覆盖随机抽样。

**Fable 要求 #2（相对 + 绝对下限）的现状**

`out/scale` 与 `ref/scale` 的 `allclose(tol, tol)` 已经等价于
`|out-ref| ≤ tol·scale + tol·|ref|`，即已经有一个与 `max|ref|` 挂钩的绝对下限。
再加一个同量级的 floor 不解决采样漏洞（采样误差 0.08% 远小于 1% 容差）；
真正的修法是**覆盖哨兵 + 结构化输入**。

**补丁草案（不改 benchmark，等用户批准）**

在 `docs/evidence/` 新增一个迁移脚本（不改现有 driver），对每个 driver：

1. 在 `namespace {` 后注入：
```cpp
template <typename T>
void kb_poison(torch::Tensor& t) {
    if (t.scalar_type() == torch::kFloat16 || t.scalar_type() == torch::kFloat32 ||
        t.scalar_type() == torch::kFloat64) {
        t.fill_(std::numeric_limits<double>::quiet_NaN());
    } else {
        t.fill_(std::numeric_limits<int64_t>::min());  // 051/052
    }
}
```
2. `auto out = torch::zeros_like(ref);` → `auto out = torch::empty_like(ref); kb_poison(out);`
3. 浮点输出沿用 `kb_close`（已检查 finite，未写位置保持 NaN 即失败）；
   051/052 的 `out.equal(ref)` 在 launch 后增加一行：
   `if ((out == std::numeric_limits<int64_t>::min()).any().item<bool>()) return false;`
4. 对 reduction-like 算子再加一个 `verify_spike()` 用例：输入为“周期尖峰”或
   “随机位置单个大尖峰”，重复 3 次不同相位；失败计入 `passed/total`。
5. 迁移脚本输出：受影响的 driver 数（预期 100）、被 poison 破坏的 seed 列表
   （原子累加依赖零初始化的 kernel）、以及每个算子的新增检查数。

**为什么不能直接改**：poison 会暴露依赖 `out` 预置 0 的 seed（atomicAdd 归约等），
可能让部分种子在初始化阶段失败。必须先跑 100 个种子的回归，确认哪些 seed 需要改成
“自己清零输出”或“写满输出”。这一步需要用户批准后才能在 `kernel-cuda-init` 落地。

**回归数据**：真实 GPU 回归（100 驱动 + 18 个错误内核 + 抽样作弊内核）需要 GPU 空闲；
`fixed-4ops` 结束后补，结果回写这里。

### 4.5 当前阻塞与下一步

`fixed-4ops`（19:05 启动）仍在跑：021/089 已于第 5 步早停结束，003/050 在第 6 步之后继续。
它占用共享 GPU 服务，因此下面两项必须等它结束：

1. **P0-1 真实烟测**：需要重启 GPU 服务加载 `gpu.py` 的新代码；重启会杀死正在跑的任务。
   烟测内容：1 个算子 2 步，检查 `optimization_log.jsonl` 每行 `device` 与
   `/tmp/kernel_agent/gpu_server.log` 的 worker 卡号一致。
2. **P1-4 数据**：`scripts/measure_timing_spread.py` 的 service/local 两种模式；
   先跑 service（真实共享条件），再跑 local（严格同卡基线）。结果写
   `docs/evidence/timing_shared_gpu_<date>.jsonl` 和 `docs/open_issues.md`。

另外两项需要用户决策/批准：

- **P1-4 方案选择**：按 3.7 的建议以服务分组为主、local 固定卡为辅；若用户要求“必须经服务
  固定卡”，则需要给 GPU 服务加 per-device 队列（本轮未做）。
- **P2-3 驱动加固**：只读分析已完成（容差漏洞成立，抽样 1/16 可通过），补丁草案已写；
  **未修改 `kernel-cuda-init`**。需要用户批准后才能在该仓库落地并跑 100 种子回归。

本轮代码（P0/P1/P2 共 12 个 commit）已全部完成并通过全量单测；下一步按 Fable 协议：
等 GPU 空闲 → P0-1 烟测 + P1-4 数据 → 重启服务 → 用新实验名跑四算子回归（不要复用
`fixed-4ops`）。
