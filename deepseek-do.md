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

指令整体方向正确：先补可观测性（fallback/vacuous；device 部分后按用户决定撤销），再修流程
缺陷（预算、缓存、tried 时机），最后做数据与知识库。P1-4 计时实验按用户决定取消；P2-3 的
优先级提前做只读验证，理由见下。

**关键执行约束**：共享编译/GPU 服务是单队列、多 worker，所有任务共用，不独占；任何实验、
任何算子任务都可以随时提交进同一个队列。代码改动不影响已启动的进程。P0-1 的 device 功能
已按用户决定撤销，不需要重启服务。

另外，我把 **P2-3 的只读验证**提前到 P0 之后并行做：若 `kb_close` 的绝对容差漏洞成立，
现有回归的加速比都可能建立在不完整的校验上，这个风险高于 P2 里的其它项。只做分析和草案，
不改 `kernel-cuda-init`，等用户批准。

### 3.1 P0-1 并发注释与测量卡号落盘 —— 最终全部撤销

- 现状核对：`gpu.py` 确实是单个 `QUEUE` + 每 worker 固定 `CUDA_VISIBLE_DEVICES`；
  客户端只取 `stdout/stderr`。原指令要求把 worker 卡号落盘。
- 实现与回退：按指令先实现了 `GpuCommandResult.device`、`GpuRunResult`、
  `KernelEvaluator.last_e2e_device`、`Validation.device` 及两份日志的 `device` 字段
  （commit `99fd369`）。随后用户明确：**不关注具体哪张卡执行，只要共享服务队列能处理
  提交的任务即可；GPU 服务是一个整体，device 不需要**。因此该功能已整体撤销
  （服务端、客户端、日志、测试全部回退）。启动脚本里“任务进单队列、不绑定卡”的
  注释也被用户要求删除——这是显而易见的服务语义，不需要写在脚本里。
- 不再需要为 device 重启服务，也没有端到端烟测项。
- 注：Fable 于 20:25 更新 `fabel-command.md`（commit `43a8186`），P0-1 改为「不记录卡号」，
  但仍写「保留要求：脚本注释与实际调度一致」。用户随后明确该注释都不用写，故按用户口径
  全部删除。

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

### 3.7 P1-4 计时噪声与跨卡差异实验 —— 按用户决定取消

- 用户口径：同型号卡在同一服务器内执行同一份代码基本一致，差异不会很大；不需要专门的
  计时噪声/跨卡差异测量，也不关注具体哪张卡执行。
- 因此该数据任务取消：不提交计时测量、不新增脚本；1.05x 门槛保持固定，不做按卡调优。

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
| P0-1 | `99fd369`（已整体撤销） | device 字段/落盘及并发语义注释按用户决定全部撤销 | 255 |
| P0-2 | `60f166d` | `complete()` 空回复/续写耗尽抛 `NoResponseError(kb_stop=empty-response)`；诊断/选策略写 `diagnose_llm`/`technique_llm` 事件并带 `fallback` 标记；生成空回复走 `generate_llm`；`tag_repair_stop` 保留更具体的 tag | 241 |
| P0-3 | `b7c82af` | `VERIFICATION_WARNING` 注入诊断/选策略/生成/早停的 evidence；`versions.jsonl` 与日志行带 `verified`；真空算子提交额外写 UNVERIFIED 警告行；探针提前到 V0 提交前 | 244 |
| P1-1 | `839cecc` | 生成 `CODE CONTRACT` 增加 2 行禁用捷径（期望值常量、抽样/欠采样、阈值零填充、伪造 inf/NaN、把工作移出计时窗口） | 245 |
| P1-2 | `7530880` | `STEP_LLM_BUDGET_S=1800`；`complete(deadline=...)` 用 `asyncio.wait_for` 包住重试环；到期 `kb_stop=step-budget`，不计数、继续下一步 | 248 |
| P1-3 | `15e9ea1` | 测量缓存按“调用时当前代码”的 sha 建键；提交后早停取一次 profile，下一步复用 | 249 |
| P1-5 | `0ed9cb1` | `tried_on_version` 移到 `generate()` 成功之后；生成失败不占名额，验证失败仍占用 | 251 |
| P2-1 | `6145e29` | `compile_and_validate` 失败时 unlink 临时二进制 | 253 |
| P2-2 | `b15217d` | 运行器默认拒绝覆盖非空实验目录，新增 `--overwrite` | 257 |
| P2-4 | `2b6f5e5` | 5 篇算子族 playbook（scan/conv/norm/pooling/elementwise），按算子目录名匹配并注入 technique prompt；加载期校验技术名与体积 | 261 |
| P2-3 | `50a1a72`（kernel-cuda-init） | 100 个 driver 输出毒值覆盖；25 个 reduction-like 算子加 3 个尖峰用例；051/052 哨兵检查；相对+绝对下限由现有 `kb_close` 提供 | 100/100 seeds |

### 4.2 P0-1 device 功能：**已撤销，无需验收**

用户 2026-12-06 明确：不关注具体哪张卡执行，只要共享服务队列能处理提交的任务；
GPU 服务是一个整体，device 都不需要。因此 `99fd369` 中的 device 功能（服务字段、
客户端返回类型、evaluator/Validation、日志字段及 7 个测试）已全部回退；启动脚本里
“任务进单队列、不绑定卡”的注释也按用户要求删除。无需重启服务，无需端到端烟测。

### 4.3 P1-4 计时实验：**按用户决定取消**

用户 2026-12-06 明确：同型号卡在同一服务器内执行同一份代码基本一致，差异不会很大；
不需要专门的计时噪声/跨卡差异测量。原 `scripts/measure_timing_spread.py`（`f5cc802`）
已删除，不再产出 `docs/evidence/timing_shared_gpu_*.jsonl`。

仍然成立的背景：
- 共享服务是单队列 + 多 worker，任务不绑定卡；任何实验/算子任务都可随时提交。
- 四张 A40 型号相同、同一台服务器，不应有卡间系统偏差。
- **提交门槛固定 1.05x**，所有卡/部署一致，不按卡调优。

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

**已执行（用户批准，2026-12-06）**

Fable 原文要求「先出方案与影响面，不要直接改」；用户 2026-12-06 直接批准执行
（“P2-3 驱动容差漏洞 去执行吧”），故已按下面的方案落地并提交。

迁移脚本 `docs/evidence/harden_outputs.py` 对 100 个 driver 落地（benchmark 提交
`50a1a72`）：

1. 每个 driver 的 `verify()` 输出改为 `torch::empty_like(ref)` + `kb_poison(out)`：
   浮点填 NaN，051/052 填 INT64_MIN；未写位置保持毒值，`kb_close` 的 `isfinite`
   直接拒绝。
2. 051/052 在 `out.equal(ref)` 前增加哨兵检查。
3. 25 个 reduction-like 算子（norm/loss/pooling/scan/reduction）各加 3 个尖峰用例：
   每 16 个元素一个尖峰（相位随 trial 变化）+ 每个 trial 一个随机位置的极端尖峰；
   053_Min 用负尖峰。固定步长抽样会因命中/漏掉尖峰而大幅偏高或偏低，随机抽样在
   多数 trial 漏掉极端尖峰。
4. 相对+绝对下限：现有 `kb_close` 已按 `max|ref|` 归一化并带 `atol`，未再加独立 floor。

**验证数据**

- 100 seed 回归（`docs/evidence/check_seeds.py --concurrency 4`）：
  **100 pass / 0 fail / 0 error / 0 missing**，无需修改 seed。
- 037 抽样作弊（每 16 个取 1 个再 ×16）：原驱动 `4/4` 通过；加固后 `4/7`，
  三个尖峰用例全部失败（maxdiff 85.38 / 0.71 / 85.38）。
- 019 ReLU「负值不写、依赖输出预置 0」：原驱动 `4/4` 通过；加固后 `1/4`，
  未写位置为 NaN 被 `isfinite` 抓住。
- 注：Fable 提到的「18 个错误内核」fixtures 不在本仓库，未找到对应文件；本次用上述
  两类代表性作弊内核替代，并跑了完整的 100 seed 回归。

### 4.5 当前状态与下一步

`fixed-4ops` 已于 20:55 结束（exit 0）。最终结果：

- 003_BMM：V5，1.764816 ms，6.87x vs seed，第 13 步早停；
- 050_conv：V4，0.178576 ms，5.80x vs seed，第 7 步早停；
- 021_Sigmoid：无提交，1.92 ms，0.97x vs seed，第 5 步早停；
- 089_cumsum：无提交，0.968688 ms，7.05x vs seed，第 5 步早停。

用户 2026-12-06 明确：
- 不关注具体哪张卡执行，GPU 服务是一个整体，device 功能不需要 → device 代码已整体撤销；
- 同型号卡执行同一份代码基本一致、差异不会很大 → P1-4 计时测量取消，脚本已删除。

当前状态：

1. **P0-1**：device 功能与并发注释均已撤销，无遗留改动、无烟测项。
2. **P2-3**：已执行并提交（benchmark `50a1a72`），100/100 seeds 通过。
3. **新回归**：`round1-4ops` 正在进行，和 `fixed-4ops` 共用同一个共享服务队列；等它结束后
   按 Fable 协议补最终报告。

### 4.6 知识库 Code Example 去 vendor 化（用户要求，2026-12-06）

扫描 99 篇策略 + 30 篇组合：Code Example 里真正调用 vendor 库的只有 2 篇。

- `tma_swizzle_bank_conflicts`：CuTe/CUTLASS → 纯 CUDA（`cuTensorMapEncodeTiled` +
  `CU_TENSOR_MAP_SWIZZLE_128B` + inline PTX 的 mbarrier / `cp.async.bulk.tensor`）；
  Implementation Notes/Caveats/Runtime Pitfalls 里“用 CuTe 包装”的表述改为纯 CUDA；
  该文档现在满足注入条件（`include_code_example=True`）。
- `work_distribution_optimization`：Thrust 排序 → 纯 CUDA 两遍计数排序（atomic 计数 +
  exclusive 前缀和 + scatter）；顺手修正了示例里非法的 `__device__ static` 计数器；
  Implementation Notes 中 thrust/cub 的建议改为 CUDA atomic/前缀和。该文档属于通用模式，
  仍不满足注入条件，但文件本身已无 vendor 调用。

新增语料级测试 `test_code_examples_are_native_cuda`：任何策略/组合的 Code Example
（去掉注释后）出现 vendor token 即失败。全量单测 **257 项通过**，`validate_knowledge.py`
计数不变（策略 99、组合 30）。

### 4.7 知识库审计遗留问题的处理（2026-12-06）

按用户要求处理 `knowledge_base_audit.md` 中仍未关闭的问题，提交 `dd43ae4`：

1. **注入文本中的 vendor 名称**：65 篇策略的 `Source anchor` 行从
   Principle 移到 References；所有注入区（Principle / Implementation Notes /
   Code Example / Caveats / Runtime Pitfalls / Applicable Scenarios）已无
   CUTLASS/CuTe/cuBLAS/cuDNN/cuSPARSE/cuFFT/Thrust/CUB 字样。深层 GEMM 组合里
   的 CUTLASS 类名、头文件路径和 API 名改为通用 CUDA 描述，出处保留在 References。
   新增 `test_generation_excerpts_are_vendor_free`；`test_code_examples_are_native_cuda`
   改为连注释一起检查（注释里的 vendor 名同样会诱导模型）。
2. **组合挂载与自身瓶颈不一致**：`two_stage_reduction` 从
   `high_level_inefficiency` 移除（两级归约不解决“无效工作”）；
   `contiguous_tensor_reduction` / `splitk_reduction` / `streamk_load_balanced`
   的 Overview 扩写，覆盖实际挂载的内存带宽、LSU、atomic contention 等瓶颈。
3. **空组合**：新增 5 个配方并挂载——
   `instruction_footprint_trim`（instruction_cache_bound）、
   `spill_free_kernel`（local_memory_spill）、
   `fence_light_sync`（memory_fence_bound）、
   `latency_chain_break`（dependency_latency_bound）、
   `dead_work_elimination`（high_level_inefficiency）。24 个瓶颈现在都至少有一个组合。
4. **重复描述**：26 条跨瓶颈重复的 technique 描述改为按瓶颈定制；JSON 中已无完全
   相同的 description。
5. **近似重复策略**：`kernel_fusion` / `mbarrier_pipeline_synchronization` /
   `register_tiling_gemm` 已在前一阶段合并删除，测试
   `test_near_duplicate_strategies_are_merged` 固化该状态。
6. **warp_specialization 架构覆盖**：Overview 改为 “Hopper and Blackwell”；
   架构过滤本就按 sm_90 通用族把该策略带到 sm_103a/sm_120。
7. **计数与验证**：组合 35 篇、挂载 45 处；`validate_knowledge.py` 通过，
   全量单测 **258 项通过**。

### 4.8 Code Example 编译与静态验证（2026-12-06）

用户要求处理完审计问题后验证 Code Example 是否正确。新增
`docs/evidence/verify_code_examples.py`：把每篇 Code Example 作为独立 CUDA TU
（补齐 `cuda_runtime.h`/`cuda.h`/`cuda_fp16.h`/`cuda/pipeline`/`cooperative_groups`
等公共头文件），用本地 nvcc 11.8、`-arch=sm_86` 编译；结果写入
`docs/evidence/code_examples_verified.jsonl`。分类：

- `compiled`：语法/API 编译通过；
- `fragment`：含 `...`/pseudocode/概念标记，按设计不完整；
- `arch_skipped`：目标 sm_90+，本地 sm_86 工具链无法编译；
- `snippet`：仅缺驱动/内核上下文，不是代码本身的语法错误；
- `compile_error`：真实编译错误。

最终 134 篇的结果：**73 compiled / 30 fragment / 27 arch_skipped / 4 snippet /
0 real compile error**。另手动验证了 4 篇被保守跳过的文档：
`adaptive_block_sizing`、`shared_memory_blocking`、`cooperative_groups` 在 sm_86
通过；`dynamic_parallelism` 需要 `-rdc=true`（CDP 的独立编译）。

第一轮 14 个编译错误中，9 个是真实问题，已修：

- `atomic_optimization`：warp 聚合的 `__shfl_sync` 改为全 warp 参与、按 peer mask
  累加；histogram 的 `int*`/`float*` 类型不一致修正。
- `l2_cache_persistence`：`cudaStreamSetAttribute` 需要 `cudaStreamAttrValue`
  联合体，不能直接传 `cudaAccessPolicyWindow*`。
- `unified_memory_optimization`：`cudaMemAdvise`/`cudaMemPrefetchAsync` 改回
  CUDA 11 的 `int device` / `cudaCpuDeviceId` 形式，兼容性更好。
- `warp_level_synchronization`：补 `cooperative_groups/reduce.h`；`reduce_block`
  改为 `__device__` 且 `__shared__` 放进函数内。
- `workload_balancing`：动态任务池改为自包含 kernel（`g_next_block` + 每 block
  取一次任务）。
- `workload_restructuring`：AoS/SoA kernel 补 `dt` 参数；循环顺序示例包进
  `__device__` 函数。
- `shared_memory_optimization`：before/after 大小改成两个合法 kernel
  （before 用 128 KB 动态 smem，after 用 8 KB 静态 half tile）。
- `register_blocking`：原示例只加载 A、不加载 B；补上 A/B 两个共享 tile 的
  协作加载和 K 尾部保护。
- `multiple_accumulators`：补四路累加的尾部循环，并修正 `i` 的作用域。

另有 2 篇（`algorithmic_register_reduction`、`ampere_3xtf32_gemm`）本身是
伪代码/片段，已显式标注 `Pseudocode`。

静态审查还修正了本地无法编译的 sm_90+ 高风险示例：

- TMA PTX 改为 `cp.async.bulk.tensor.2d.shared::cluster.global.tile.
  mbarrier::complete_tx::bytes`；mbarrier 的 init/expect_tx/wait 统一用 32 位
  shared 地址；TMA descriptor 的 dims/box 顺序与 rank-1 stride 更正。
- `tcgen05.alloc` 的目标地址改为 shared 地址；cluster 启动改用
  `cudaLaunchKernelExC` 并逐字段设置 `clusterDim`。
- DSMEM 示例补全为 `cg::cluster_group::map_shared_rank` + `cluster.sync()`；
  TF32 WMMA 使用 `wmma::precision::tf32` 并显式 `__float_to_tf32`。
- warp scan 的 `lane_id()` 修正；warp vote 保持全 lane 收敛；async pipeline
  和 async-sync-elimination 改用 `cuda::pipeline`；多播 mask 按 2x2 cluster
  的行/列 rank 修正；GEMM 伪代码的满/空 barrier 分离。

**限制**：本轮是编译 + 静态审查，没有把所有示例搬到 GPU 上跑数值对比；
`fragment`/`arch_skipped` 的示例仍需后续逐篇补全或用 sm_90+ 机器做运行验证。
`round1-4ops` 仍在共享队列中运行，尚未出最终报告。

### 4.9 Code Example GPU 运行验证（2026-12-06）

用户要求把 Code Example 真正放到 GPU 上执行。新增
`docs/evidence/runtime/`：

- `run_examples.py`：提取每篇 Code Example，拼接逐篇驱动（分配输入、按注释给定
  launch 配置、CPU 参考实现、`maxdiff` 比对），编译为 sm_86 可执行文件后提交到
  共享 GPU 服务（localhost:2002，不绕过队列）。
- `harnesses.py`：每篇的 `main()` 驱动；`common.py` 是公共头文件与报告宏。
- `summarize.py`：合并编译状态与运行结果，生成
  `code_examples_runtime_summary.{json,md}`。

结果（A40 / sm_86，共享 GPU 队列）：**75 篇运行通过，0 失败**；其余为
**30 fragment / 24 arch_skipped / 4 snippet / 1 resource_skipped**（共 134 篇）。
`adaptive_block_sizing`、`shared_memory_blocking`、`cooperative_groups` 三篇
被编译脚本保守地按 `sm_90+` 文本跳过，但示例本身只用 sm_86 特性，已手工加入
allowlist 并实际运行通过。`shared_memory_optimization` 的 before 内核需要
2×128×128×4 = 128 KiB 动态共享内存，超过 A40 单 block 99 KiB 的 opt-in 上限，
因此整篇标记 resource_skipped（after 内核单独可跑，但不能验证 before/after 对比）。

运行验证抓到并修复的真实示例错误：

1. `algorithmic_optimization`：Winograd F(2,3) 的 4 点窗口从 `t` 开始，却把结果写到
   `y[2t]`；相邻输出对必须从 `x[2t]` 开始。原来只有第一对输出正确。
2. `cache_aware_algorithms`：转置读共享内存写成 `tile[ty+i][tx]`（与写入相同），
   没有取转置；改为 `tile[tx][ty+i]`。
3. `tail_effect_mitigation`：
   - Plan B 的尾部启动线程数 `((tail_N+31)/32)*32` 可超过 1024，已按 device 上限
     截断并拆成多 block；
   - Plan B 的 `main_kernel` 原为单次索引，`main_N` 超过一个 wave 时覆盖不全，改为
     grid-stride；
   - Plan C 每个线程 `atomicAdd` 领取 64 元素，却只写 `base + (idx & 63)` 一个元素，
     实际只处理 1/64；改为一个 warp 领取一个 packet、32 个 lane 消费全部 64 个元素。
4. `atomic_optimization`：histogram 在 bin 越界时跳过 warp 集合操作，导致
   `__match_any_sync(full)` / `__shfl_sync(full)` 在非全 lane 参与时语义未定义；
   改为所有 lane 都参与，越界 lane 向 bin 0 贡献 0。新增越界数据子测试验证。
5. `cooperative_groups`：Poisson Jacobi 在同一个 iteration 内先读邻居、后原地写
   `u[idx]`，块间存在读写竞争；在“读完”和“写回”之间增加一次 `grid.sync()`。
6. `workload_balancing`：注释推荐的 `cudaMemsetToSymbol` 在 CUDA Runtime 中不存在；
   改为 `cudaMemcpyToSymbol(g_next_block, &zero, sizeof(int))`。

其余 2 个失败是驱动自身问题，不是示例错误：`read_only_cache_optimization` 与
`texture_memory_usage` 的 `constant_cache`/`ldg_demo` 启动线程数少于 N，
补足 grid 后通过；`workload_balancing` 的 balanced stencil 参考实现误用了已覆盖的
输出缓冲，修正参考实现后通过。

限制：fragment 本身不是完整程序；24 篇 sm_90+ 示例在 A40 上无法执行，仍停留在
编译/静态审查；4 篇 snippet 只有 driver 调用，缺少 kernel 定义。运行验证只覆盖
功能正确性（与 CPU 参考对比），不覆盖性能或 NCU 指标。

### 4.10 sm_90+ 示例改为上游开源参考（2026-12-06）

用户要求：sm_86 不支持的策略不再给本地代码示例，改为指向开源仓库中的实现。
按此把 24 篇 `arch_skipped` 文档的 Code Example 全部替换为上游参考：

- 23 篇指向 NVIDIA CUTLASS，固定本地 checkout 的 commit
  `dc45f979ae336a235da1676b311f35efeb30149a`（BSD-3-Clause），逐篇给出
  头文件/示例路径、符号名、行号和 GitHub 链接：TMA（`copy_sm90_tma.hpp`）、
  TMA swizzle（`copy_traits_sm90_tma.hpp`）、wgmma（`mma_sm90_gmma.hpp`）、
  tcgen05/TMEM（`mma_sm100_umma.hpp`、`tmem_allocator_sm100.hpp`）、
  cluster（`cluster_sm90.hpp`、`cluster_launch.hpp`）、setmaxnreg
  （`reg_reconfig.h`）、PDL（`grid_dependency_control.h`），以及 sm90/sm100
  GEMM kernel/collective 与 examples 48/55/62/63/70/72c/73/92。
- `dynamic_parallelism` 指向 NVIDIA cuda-samples 的
  `cdpSimpleQuicksort` / `cdpSimplePrint`（固定 commit）。
  这篇是特例：CDP1 本身支持 sm_35+，sm_86 可以运行；但它原来只有伪代码片段，
  从未通过运行验证，因此同样改为上游参考，并在正文中说明这一点。

用户确认：参考材料（链接、commit、文件路径）不要进生成 prompt；prompt 里要保留的
是组合策略的实现思路和 API/指令名称。这两部分本来就在 `## Principle`（组合文档）
和 `## Implementation Notes`（策略文档）中，属于注入范围；`## Code Example` 里的
上游参考只供人工查阅，不注入。

配套改动：

- `_needs_code_example` 识别 `Upstream reference` 标记，这类文档不再把
  Code Example 注入生成 prompt（人工阅读保留，模型提示保持无 vendor 名称）。
- `test_code_examples_are_native_cuda` 跳过上游参考文档；
  `test_complex_strategy_keeps_code_example_from_prompt` 改为
  `test_sm90_upstream_reference_is_not_injected`，并新增
  `test_upstream_reference_stays_out_of_the_prompt`，断言 prompt 保留
  实现/API 说明但不含参考材料。
- 重新运行编译核对与 runtime 汇总，刷新 evidence 中的状态和原因说明。
- 259 个单元测试通过，`validate_knowledge.py` 通过。

### 4.11 round1-4ops 四算子进展与停止（2026-12-06）

回归实验 `round1-4ops` 使用 `--concurrency 4`，算子为 003/021/050/089，
20:37 启动。优化任务共享 GPU 队列，按用户说明 GPU 作业是排队执行的，不会同时
跑多个算子任务。结果：

| 算子 | 状态 | 基线 → 最佳 (ms) | 加速比 | 最佳版本/技术 |
| --- | --- | ---: | ---: | --- |
| `003_Batched_matrix_multiplication` | step 5/30 提前停止 | 12.007424 → 1.782784 | 6.73x | V1 `register_blocking` |
| `021_Sigmoid` | step 5/30 提前停止 | 1.854880 → 1.854880 | 1.00x | V0（无提交） |
| `089_cumsum` | step 5/30 提前停止 | 6.833632 → 0.992256 | 6.89x | V1 `algorithmic_changes` |
| `050_conv_standard_2D...` | 用户停止时 step 13/30 | 1.042352 → 0.151552 | 6.88x | V5 `tail_effect_mitigation` |

- `003`：提前停止理由是 compute-bound，FP32 FMA/SM 吞吐主导，DRAM 仅 22.5%；
  后续 tensor-core、cp.async、multistage 候选只有 0.70–0.84x。
- `021`：提前停止理由是 DRAM 已达 91.8% SOL；单读单写 elementwise，没有数据
  复用或融合空间，剩余差距是实际流式带宽上限。
- `089`：提前停止理由是单遍流式 cumsum，DRAM 89.33% SOL，读一次写一次，
  最近变体只有约 1–3% 变化。
- `050`：step 12 的候选 0.145408 ms（相对 seed 7.17x）实际比当前快约 4.2%，
  但相对当前只有 1.042x，低于固定的 1.05x 提交门槛，因此未提交。step 9/10 的
  early-stop 判断均为“仍有 occupancy/barrier/bank-conflict/spill 余量”，
  所以继续迭代；step 13 选中的技术是 `ampere_3xtf32_gemm`。

22:24 左右按用户要求停止实验，`run_kernel_agent.sh` 与 `run_optimization.py`
进程均已退出；已提交版本和 `output/.../round1-4ops/` 下的日志保留。已经提交
到共享 GPU 队列的作业可能短暂跑完，但不会再产生新的优化迭代。

---

## 5. 第 2 轮复核的逐条分析与执行（2026-12-06）

### 5.0 总评与事实核对

R2-1..R2-5 与代码现状一致，接受并实施。R2-6 的约定本身正确，但复核说的
“25 个文档”实际是 **24 个**（99 篇策略中 11 篇 + 35 篇组合中 13 篇）。R2-7 的担心
部分成立，但 `fixed-4ops` / `round1-4ops` 的数据不支持改早停行为。R2-8 的前提不成立：
全库只有 **1 篇**策略文档提到 H800（`tma_swizzle_bank_conflicts` 的目标架构列表，
H800 本身是 sm_90a），不是“10+ 篇”，也不是历史统计来源；18 篇提 H100，与用户
“历史统计来自 H100”的澄清一致，因此不按 R2-8 去改这些文档。R2-9 的 level1 事实
成立（100 个 driver，0 个 `kb_poison`），但它属于 `kernel-cuda-init` 的改动，
按 Fable 自己的前置条件需要用户批准，本轮只记录、不改。

### 5.1 R2-1 真空探针失败时 `verified` 记 unknown —— 接受

- 现状确认：`_probe_vacuous_verification` 捕获异常后直接 return，`self.vacuous`
  保持 False，所有记录写 `verified=true`；这确实把“探针失败/未知”伪装成“校验可信”。
- 方案：增加 `self.verification_known`（初始 False）；探针成功后才置 True；
  `verified` 记为 `True`（known 且不空）／`False`（known 且空）／`None`（unknown）。
  `versions.jsonl` 和 `log_step` 的 `verified` 字段允许 `None`，注释写明 `null = unknown`。
  `UNVERIFIED.txt` 只在 `vacuous=True` 时写，unknown 只写 warning 日志。
- 测试：探针抛异常时 V0 的 `verified` 为 `None`，不写 `UNVERIFIED.txt`；现有 vacuous
  测试保持 `False`。风险低，历史读取把 `true/false` 当布尔值仍成立。

### 5.2 R2-2 无法解析的 LLM 回复仍是静默回退 —— 接受

- 现状确认：`diagnose` 的 `match_name` 失败直接返回 `names[0]`，`choose_technique`
  的未知选择走确定性 fallback，两者都没有设置 `fallback`，也没有 error event。
  `parse_field` 只接受行首 `FIELD:`，markdown 前缀会静默丢字段。
- 方案：新增 `UNPARSED_FALLBACK = "unparsed answer"`；字段缺失或名字不匹配时设置
  fallback，并写 `error_events.jsonl`（raw 回复截到 500 字符）。`parse_field` 用正则
  容忍行首 `-`、`*`、`+`、`1.`/`1)`、`**`、反引号和空格，不改 prompt。
- 测试：`- SELECTED_BOTTLENECK: ...` 能正确选中且 fallback 为空；完全缺字段时
  fallback 标记与 error event 都存在；选策略同样覆盖。风险：解析更宽松，但只影响
  `parse_field` 的调用方（诊断/选策略/早停/生成重排）。

### 5.3 R2-3 方向阶段的 LLM 故障被标成编译错误 —— 接受，并扩大修正面

- 现状确认：`classify_error(NoResponseError)` 走 `classify_failure` 的默认分支，
  返回 COMPILATION ERROR；`repair_stop_text(exc)` 默认 phase 是 repair，文案说修复。
- 方案：新增 `direction_error_type` 和 `repair_stop_text(..., phase="direction")`；
  方向阶段所有异常（不只是 NoResponseError）都用方向文案，避免 `NcuError` 等也被
  默认成编译错误。`error_kind` 对方向异常记 `direction`（LLM 故障仍记 `llm`）。
- 测试：构造 `NoResponseError(kb_stop=empty-response)` 跑一步，`error_events.jsonl`
  的 `error_type` 不含 COMPILATION，step 行提到 direction/方向而不是 repair。
- 风险：只改日志/文案，不改控制流。

### 5.4 R2-4 真空提交写两条测量行 —— 接受

- 现状确认：commit 分支先写一条带 `e2e_ms` 的 WARNING 行，再写正常提交行，
  按测量行统计会重复计数。
- 方案：删除额外的 WARNING 行，把 `WARNING: committed Vn is UNVERIFIED ...`
  并入正常提交行的 message；该行仍是唯一的 e2e 行，`verified=false`。
- 测试：真空提交一次，该 step 只有一条 `e2e_ms != None` 的行，且 message 含 WARNING。
- 风险：低；`UNVERIFIED.txt` 和文件末尾提示保留。

### 5.5 R2-5 `STEP_LLM_BUDGET_S` 的语义与初始化超时 —— 接受第二种语义

- 现状确认：config 注释说“一次优化步内所有 LLM 调用”，agent 注释和实现却从 step
  开始计时，GPU/NCU/编译时间也计入；`initialize()` 完全没有 deadline。两处矛盾。
- 选择：保留名字 `STEP_LLM_BUDGET_S`，**从该 step 的第一次 LLM 调用开始计时**。
  用一个惰性时钟在首次调用时写入 deadline，之后本 step 的所有 LLM 调用共享；
  GPU/NCU/编译时间不再消耗预算。这样名字与语义一致，也比改名/改所有调用方小。
- `initialize()` 给 `repair_until_valid` 传 `2 × STEP_LLM_BUDGET_S` 的 deadline；
  到期按初始化失败处理，错误信息里带 budget 原因。
- 测试：惰性时钟在“先等 GPU、再第一次调用”时从第一次调用起算；initialize 传入的
  deadline 约为 now + 2×budget；预算异常走初始化失败路径。风险低。

### 5.6 R2-6 “Upstream reference” 约定 —— 接受，修正文档数

- 现状核对：24 篇（不是 25）以 `Upstream reference:` 开头；其余 110 篇以
  ` ```cuda ` 开头；注入区没有 http 链接（已用 `KnowledgeBase.load()` 全量扫描）。
- 方案：在 `_load_strategy_docs` / `_load_combinations` 加载期校验 Code Example
  必须是闭合的 ` ```cuda ` 块或以 `Upstream reference:` 开头，违反抛 `KnowledgeError`。
  把 24 篇尾部的“project's verified workers are sm_86 (A40)”改为中性的
  “the current deployment targets sm_86”；`arch_compatible` 的过滤逻辑不变。
  新增测试：加载期校验（合成违反样例）+ 全量注入区无 http。
- 说明：不删除 `knowledge_base/gpu/h800_*.md` 等硬件文档；它们是硬件事实，不是统计来源。

### 5.7 R2-7 早停可能在提交后过快触发 —— 先出数据，不改行为

两轮回归的数据（`versions.jsonl` + `run.log`）：

| 实验/算子 | 提交步 | 停止步 | 停止距最后提交 | 最后提交增益 |
|---|---|---|---|---|
| fixed-4ops/003 | 1,3,7,9,13 | 13 | 0 | 1.074x |
| fixed-4ops/021 | 无 | 5 | — | — |
| fixed-4ops/050 | 2,3,4,7 | 7 | 0 | 1.135x |
| fixed-4ops/089 | 1 | 5 | 4 | 7.12x（唯一提交） |
| round1-4ops/003 | 1 | 5 | 4 | 6.73x（唯一提交） |
| round1-4ops/021 | 无 | 5 | — | — |
| round1-4ops/050 | 1,2,4,9,10 | 13（用户停止） | 3 | 1.065x |
| round1-4ops/089 | 1 | 5 | 4 | 6.89x（唯一提交） |

结论：8 个算子里 2 个在最后提交的同一步停止（fixed-4ops 的 003/050），但它们分别
已有 5 次和 4 次提交，且早停理由分别给出 78.67% SM SOL 和 77.27%/77.27% 的
compute/memory 双饱和；没有证据表明再走 1–2 步能找到过门槛的增益。其余算子在提交后
4 步（或用户停止前 3 步）才停。**不加 `EARLY_STOP_MIN_SINCE_COMMIT`**；若以后出现
“首次提交后 1 步内停止”的样本，再按 Fable 的默认 2 实施。

### 5.8 R2-8 H100/H800 来源一致性 —— 部分拒绝

- 事实核对：`grep -rl H800 knowledge_base/strategies/*.md` 只有 1 个文件：
  `tma_swizzle_bank_conflicts.md` 的 “Target architecture is sm_90+ (H100 / H800 / H200)”。
  这是架构兼容列表，不是“历史统计来自 H800”的声明；H800 是 sm_90a，和 H100 同族。
  另有 4 篇 `knowledge_base/gpu/h800_*.md`/`h100_*.md` 是硬件参考文档，不是统计来源。
- 因此不执行“统一 10+ 篇策略文档”的改动（前提不成立）。在 `docs/open_issues.md`
  记录：历史统计来源是 H100（用户澄清）；H800 只作为 sm_90a 硬件文档/兼容目标保留。
- 风险：无代码改动；避免把正确的硬件文档误删/误改。

### 5.9 R2-9 level1 多 shape 驱动加固 —— 待用户批准

- 事实核对：`level1/` 100 个目录，`grep kb_poison` 0 个；`level1-oneshape/` 已加固。
- 当前 agent 回归使用 `level1-oneshape/`，`level1/` 不在本轮范围；且 Fable 自己写明
  “改动仍在 kernel-cuda-init，需用户确认”。本轮不动 kernel-cuda-init，只把事实和
  建议（同样加 poison + 尖峰用例，跑 level1 100 seeds + 两个作弊内核）记录在这里。
- 风险：若 level1 后续被用于真实评测，未加固的 driver 仍可能接受抽样/欠写作弊；
  这是已知缺口，不是本轮可静默修改的范围。

### 5.10 执行结果（2026-12-06）

| 条目 | 提交 | 实现与验收证据 | 全量测试 |
|---|---|---|---|
| R2-1 | `67404a1` | 探针失败时 `verification_known=False`，V0 与提交行的 `verified` 为 `null`，不写 `UNVERIFIED.txt`；新增探针失败与提交传播两个用例 | 260 OK |
| R2-2 | `45a2853` | `parse_field` 容忍 `-`/`*`/`1.`/`**`/反引号；名字无法匹配时 `fallback="unparsed answer"` 并写 `error_events.jsonl`（raw 截 500 字符） | 262 OK |
| R2-3 | `380ec24` | 方向阶段 LLM 故障记 `LLM DIRECTION REQUEST ...`，step 行为 “no direction chosen”，不再出现 COMPILATION/repair；`NcuError` 等同样走方向文案 | 264 OK |
| R2-4 | `a4dba1c` | 真空提交只保留一条 `e2e_ms` 行，`verified=false`，WARNING 并入该行 message；测试断言该 step 恰好一行 | 264 OK |
| R2-5 | `b48f836`、`197ff11` | `_StepLLMClock` 在首次 LLM 调用时起算，本 step 六处调用共享；`initialize()` 传 `now + 2×budget`；补“GPU 先耗时再首次 LLM”和“initialize 超时报 budget 原因”两条验收用例 | 271 OK |
| R2-6 | `d91d0ae` | 24 篇 upstream-reference 文档改为 “The current deployment targets sm_86”；加载期校验闭合 ` ```cuda ` 或以 `Upstream reference:` 开头；新增全量注入区无 http 用例；`scripts/validate_knowledge.py` 计数不变（99 策略 / 35 组合） | 269 OK |
| R2-7 | 无代码 | 数据见 5.7；不加 `EARLY_STOP_MIN_SINCE_COMMIT` | — |
| R2-8 | `43e3ee1` | `docs/open_issues.md` 增加“统计来源与硬件口径”；不按 10+ 篇的前提改策略文档 | — |
| R2-9 | 无代码 | 事实与缺口记录在 5.9；`kernel-cuda-init` 未改动，等待用户批准 | — |

复核基准：以上以 2026-12-06 22:48 版 `fabel-command.md`（23160 字节、338 行）为准重新逐条
比对；R2-1..R2-9 的实现与措辞一致，唯一补漏是 R2-5 明确要求的两条验收路径，已由
`197ff11` 补齐（全量 271 OK）。

偏差与说明：

- R2-2 的 fallback 文本用固定标记 `unparsed answer`，而不复制模型原文；原文在
  `error_events.jsonl` 的 `raw_error` 中保留（≤500 字符），避免把未解析内容再带进流程。
- R2-5 的 `initialize()` deadline 从初始化开始时按墙钟计算（含修复前的编译/评测），
  与 5.5 的“传 `2×budget`”一致；步内时钟才是惰性的。
- R2-6 复核意见写“25 个文档”，实际是 24 个；未为凑数改动其他文档；`knowledge_base/gpu/`
  下 H800/H100 硬件文档保持原样。

---

## 6. 第 3 轮评估的独立判断与执行（2026-12-07）

### 6.0 口径与总评

复核基准为 `fabel-command.md` 2026-12-06 23:03 追加的第 3 轮（文件共 522 行）。总体判断：
A 的框架优点成立；B1/B2/B3/B5/B6/B8 的主体成立，B4/B7/B9 部分成立；
C1/C4/C5/C6/C7/C8/C9/C10 中可落地且证据充分的部分已实现，C2 的 per-GPU 标定按用户
2026-12-07 新裁定整体删除，C3 按用户要求不动 `kernel-cuda-init`。第 3 轮引用的知识库
数字有一处过期（见 6.1、6.9），不影响改进方向。

### 6.1 A 优点核对

- A1/A2/A4/A5/A7 与代码和 `fixed-4ops` / `round1-4ops` 日志一致：提交门槛、NCU 路由、
  带证据早停、版本化状态机、架构过滤都在真实执行路径上。
- A3 的数字有误：99 个技术、24 个瓶颈成立，但组合是 **35 篇文档、45 条组合引用**，
  不是“30 个组合、41 条引用”。B9 引用的“24/155/99/41/30”同样是过期口径。
  已在 `knowledge_base_audit.md` 把 41 改为 45，并让校验脚本以后自动发现这种漂移。
- A6 的“一卡一 worker”成立；但并发数不受卡数限制——GPU 服务按队列共享，40 个并发任务
  跑在 2 张卡上是正常用法，不再把卡号或并发/卡数比例当变量。

### 6.2 B1 单次测量决定提交 —— 成立

100 seeds × 8 次的数据（p95≈1.03、2/100 超过 1.05、卷积 5–7%）与 003 V4/V5 复测约 1%
的噪声都支持“单次 10-trial 计时在门槛附近不可靠”。处理见 C1：达到门槛的候选先做
incumbent/candidate 交替复测，再按中位数决定。没有采用“按算子族改静态门槛”：现有数据
不足以给出每族的门槛，提高门槛会同时挡掉 3–6% 的真实收益；确认复测降低的是估计噪声，
不牺牲灵敏度。门槛固定为 1.05x，不按 GPU 型号或算子族调整（用户 2026-12-07 裁定）。

### 6.3 B2 无 per-GPU 标定 —— 原判断成立，但按用户新裁定不做

- 用户 2026-12-07 新裁定：**提交门槛固定 1.05x，与卡无关，不允许任何 per-GPU 标定
  修改它**。上一轮按 C2 引入的实现已整体删除：`src/agents/calibration.py`、
  `scripts/calibrate_gpu.py`、`knowledge_base/gpu/*_calibration.json`，以及 agent 的
  `load_calibration`/`_calibrated_gate`/`noise_p95` 接线。
- 现行语义：`commit_gate` 恒取 `config.COMMIT_SPEEDUP_THRESHOLD`（默认 1.05），
  artifact 行只记录该固定值；没有“uncalibrated”回退分支，也没有按卡 JSON。
- `COMMIT_CONFIRM_RUNS=3` 保留：它是在同一张卡上对 incumbent/candidate 做交替复测、
  取中位数后用固定 1.05 判断，属于测量降噪，不读取任何按卡数据，不属于“按卡定阈值”。
- C2 原提的“已知变体、带宽/SALU、跨型号验收”不再有落点。

### 6.4 B3 level1 未加固 —— 成立，但按用户要求不动

`level1/` 100 个 driver 无 `kb_poison` 的事实成立；C3 涉及 `kernel-cuda-init`，
用户明确要求先不要动，本轮只保留记录（见 5.9）。`kb_close` 的绝对下限也属于同一仓库，
同样未改。

### 6.5 B4 菜单/历史口径 —— 部分成立

- 成立：43 个技术名跨 2–5 个瓶颈共享（已用 `KnowledgeBase` 实测），排除与黑名单确实按
  名字全局生效；`technique_attempts` 原先在生成前 +1。
- 已修：`technique_attempts` 移到生成成功之后，生成失败不再污染历史（C5）。
- 不成立/不采纳：把 `technique_fails`/`menu_entries` 改成 `(bottleneck, name)` 维度。
  技术名代表实现思路，同一段生成代码失败与“从哪个瓶颈提出”无关；改成二维会让同一失败
  在别的瓶颈下重复消耗预算。已在 `_technique_history` 写明这是有意的全局语义。
- “后果是 30 步内组合被提前耗尽”不成立：菜单排除用的是 `technique_fails`，不是
  `technique_attempts`；本轮 003/050 的停止是满足 NCU 饱和判据的主动早停，不是菜单为空。

### 6.6 B5 早停缺保护 —— 部分成立

- 成立：早停回复只进 run.log，无法离线审计；050 第 7 步以 medium 停止确有其事。
- 不成立：把 050 的 0.1786 与 v4 的 0.1423 直接归因于早停。两次运行相隔数小时，
  中间合入了多项修复，且 20:30 还整体替换过 one-shape driver（B6 自己也指出）；
  这不是受控对比。
- 已实现：所有早停决策（含跳过、请求失败、low 覆盖、medium 延迟）写入
  `optimization_log.jsonl` 的 `event="early_stop"` 行；STOP=true 且 confidence=medium 时，
  每个版本最多延迟一次，延迟步数默认 2（`EARLY_STOP_MEDIUM_GRACE_STEPS`），high 立即生效。
- 不采纳：“最近 k 步无 >1.0x 候选”是一个未经验证的附加条件；延迟一次的语义更简单、
  成本有上界。`EARLY_STOP_DROUGHT 随版本数自适应`也没有数据支撑，暂不做。

### 6.7 B6 运行中可替换 harness —— 成立

已实现 C4：`KernelAgent.__init__` 把 `driver.cpp` / `ncu_driver.cpp` 复制到输出目录
`harness/`，之后所有 compile 只用副本；两个 sha256 只在内存中用于变更检测，不写入
`harness.json` 或 `versions.jsonl`；运行中检测到源文件变化只警告一次，不切换。这样
第二个 20:30 式替换不会再让同一 run 混用两版 driver。

### 6.8 B7 每步固定成本 —— 部分成立

- 不成立：NCU 详细 profile 不是每步一次。`run()` 的 `measurement_cache` 以代码 hash 为键，
  未提交的连续 step 复用同一份 profile；只有提交后（或 launcher 路由的 force_kernel）
  才重新剖析。真正的每步固定成本主要是 LLM 调用。
- 已实现：生成 prompt 的 CODE CONTRACT 与 LIBRARY BAN 重复禁令合并，golden 已更新。
- 未做：详细 NCU 按需触发、diagnose/technique 降 reasoning effort。前者会削弱诊断证据，
  后者没有“降 effort 仍保持选择质量”的实测；在有数据前不动。

### 6.9 B8 服务契约 —— 部分成立，可落地部分已修

- `/compile` 增加显式 `inject_stress` 表单字段，服务端不再按上传文件名推断；客户端在
  step-start NCU 与 vacuity probe 两处显式传 False。
- `/gpu/binary` 的 `args` 改为 JSON 字符串数组；无 prefix 时用
  `create_subprocess_exec`，不再经过 shell。带 `prefix_command` 的 NCU 路径仍走 shell，
  因为 prefix 里有 `NVIDIA_TF32_OVERRIDE=0` 这类环境赋值，属于服务端可信包装而非客户端
  args。
- Runner 的并发数不受 GPU 卡数限制：GPU 服务按队列共享，40 个并发任务跑在 2 张卡上是
  正常用法；原 `concurrency <= gpu_count` preflight 与 `/gpu/info` 的 `gpu_count` 字段
  按用户裁定删除，保留 `--concurrency >= 1` 基本校验与 `asyncio.Semaphore` 并发控制。
- 其余 `create_subprocess_shell`（nvidia-smi 等）保持原样，命令是服务端常量。

### 6.10 B9 知识库只做计数校验 —— 部分成立

- 已实现：加载期要求每篇策略/组合文档有 `Target architecture:` 行；cheat mapping 的
  C id 必须存在于 constraints；`validate_knowledge.py` 对比
  `knowledge_base_audit.md` 的“当前为 …”计数与磁盘统计。审计里的 41 已修正为 45。
- 不采纳：“文档头部记录生成时间与统计口径”要给 134 篇文档加时间戳，信息价值低、
  维护成本高；git 历史和 `docs/open_issues.md` 已记录来源。统计口径只保留在审计文档和
  prompt 的来源说明里。

### 6.11 C1–C10 落地明细

| 条目 | 判定 | 实现/落点 |
|---|---|---|
| C1 | 部分接受 | `COMMIT_CONFIRM_RUNS=3`：达到门槛后 incumbent/candidate 交替各 3 次，取中位数再判；`versions.jsonl` 记录确认后的 e2e 与 `confirmed over 3 paired runs`。**不**按算子族改静态门槛；不要求同卡（用户裁定卡号非变量），用交替顺序抵消漂移 |
| C2 | 不做（已删除） | 用户 2026-12-07 裁定门槛固定 1.05x、与卡无关；标定模块/脚本/JSON 及 agent 接线全部删除，`commit_gate` 恒取 config |
| C3 | 未执行 | 按用户要求不动 `kernel-cuda-init`；level1 缺口保留在 5.9 |
| C4 | 接受 | `harness/` 冻结副本、源变更警告一次；sha256 不对外记录（`harness.json` 也不写），仅内存中用于变更检测；种子和已提交候选的二进制保留给确认复测，运行结束清理 |
| C5 | 部分接受 | `technique_attempts` 移到生成成功后；保留 name-global 黑名单并在代码中写明理由 |
| C6 | 部分接受 | 早停决策落 `optimization_log`；medium-confidence STOP 每版本延迟一次（默认 2 步）；adaptive drought 与“最近 k 步无 >1.0x”未做 |
| C7 | 部分接受 | 合并 CODE CONTRACT/LIBRARY BAN 重复禁令并更新 golden；NCU 按需与分阶段 reasoning effort 未做 |
| C8 | 接受（有保留） | compile 显式 `inject_stress`；gpu args JSON 数组 + `create_subprocess_exec`；runner 保留 `--concurrency >= 1` 与 Semaphore，不限制并发数与卡数的关系。prefix_command 路径保留 shell |
| C9 | 部分接受 | `optimization_log`/`versions.jsonl` 只保留结果字段；`driver_sha`/`ncu_driver_sha`/`shapes`、`noise_p95`、`gate`/`verified`/`base_kernel_ms` 均已移除；耗时字段 `e2e_ms`/`kernel_ms`/`non_kernel_ms` 仅存于 `versions.jsonl`，`optimization_log` 只留过程字段（见 §13）；候选自身的 kernel-only 不额外跑 NCU；仓库无汇总脚本，去重无落点 |
| C10 | 部分接受 | 加载期 Target architecture 校验、cheat id 校验、审计计数一致性；不逐篇加时间戳 |

### 6.12 本轮否决/降级汇总（含证据）

| 条目 | 结论 | 理由/证据 |
|---|---|---|
| C1 按算子族配置门槛 | 降级 | 没有每族噪声与收益的配对数据；用户 2026-12-07 进一步裁定门槛固定 1.05x、与卡无关。确认复测保留，但它只降低同一卡上的测量噪声，不改变门槛 |
| C1“同一卡上”复测 | 调整 | 用户已裁定同型号卡不构成变量、不记录卡号；改为 incumbent/candidate 交替，抵消时间漂移 |
| C2 per-GPU 标定 | 已删除 | 用户 2026-12-07 裁定“提交门槛固定 1.05，与卡无关，不允许任何 per-GPU 标定去改它”；模块、脚本、JSON、agent 接线、artifact 字段与测试全部删除 |
| C3 level1 加固 | 未执行 | 用户明确要求先不动 `kernel-cuda-init`；改动范围与验收在 5.9 保留 |
| C5 `(bottleneck, name)` 维度 | 拒绝 | 技术名是实现思路；同名技术的失败与诊断标签无关，二维化会在别的瓶颈重复消耗预算。`technique_attempts` 的生成前 +1 已修 |
| C6 自适应 drought、“最近 k 步无 >1.0x” | 降级 | 没有数据证明需要；采用“每版本最多延迟一次”的有限保护，成本有上界。050 的 0.1786 与 v4 的 0.1423 不是受控对比 |
| C7 NCU 按需、分阶段 reasoning effort | 降级 | NCU 已按代码 hash 缓存，不是每步一次；降低 diagnose/technique effort 没有质量实测。只做了无争议的 prompt 去重 |
| C8 prefix_command 改 exec | 保留 shell | prefix 含 `NVIDIA_TF32_OVERRIDE=0` 环境赋值，属于服务端可信包装；客户端 args 已改为 JSON 数组 + exec |
| C8 runner 并发 <= 卡数 preflight | 已删除 | 用户裁定 GPU 服务按队列共享，40 个并发任务跑在 2 张卡上是正常用法；保留 `--concurrency >= 1` 与 `asyncio.Semaphore` |
| C9 候选 kernel-only、汇总去重 | 降级 | 需要为每个候选额外跑 NCU，与 C7 降低开销的方向冲突；仓库中没有汇总脚本，无去重对象 |
| C10 逐篇时间戳/统计口径头 | 拒绝 | 134 篇文档的机械改动，信息价值低；来源已由 git 历史、审计文档和 prompt 说明承担 |
| B4“组合被提前耗尽” | 不成立 | 菜单排除使用 `technique_fails`；`technique_attempts` 只影响 prompt 历史。003/050 的停止来自饱和判据 |
| B7“每步一次 NCU” | 不成立 | `measurement_cache` 按代码 hash 复用；未提交的连续 step 不重复剖析 |
| B9“24/155/99/41/30” | 数据过期 | 实际是 45 条组合引用、35 篇组合文档；已修审计并加入自动校验 |
| A3“30 个组合、41 条引用” | 数据过期 | 同上 |

### 6.13 执行结果

- 代码提交：`b247b78`（第 3 轮实现，其中 C2 标定部分已按新裁定删除）；
  `b42de0f`（删除 per-GPU 标定；门槛固定 1.05x）；`cc1e985`（删除并发数/卡数 preflight）。
- 全量单测：**281 tests OK**（相对第 2 轮结束的 271，净新增 10 个测试方法）。
- `scripts/validate_knowledge.py`：EXIT=0；审计计数 24/99/155/45 与磁盘一致。
- 门槛语义：`commit_gate = config.COMMIT_SPEEDUP_THRESHOLD`（默认 1.05x），
  与 GPU 型号无关；`COMMIT_CONFIRM_RUNS=3` 仅做同一卡上的交替复测。
- 残留检查：`src/`、`scripts/`、`tests/`、`knowledge_base/` 中没有
  `load_calibration`、`suggested_gate`、`noise_p95`、`*_calibration.json`；
  `grep calibration` 只剩 `agent.py` 的一句说明性注释（“No per-GPU calibration...”）
  和 `prompts.py` 中 BIND 规则“在 H100 上标定”的历史说明，均与提交门槛无关。
- 新增测试（删除标定测试与并发 preflight 测试后）：`tests/test_agent_loop.py` 5 个、
  `tests/test_knowledge.py` 3 个、`tests/test_compile_server.py` 2 个；
  `tests/test_prompts.py` 与现有 generation-failure 测试增加了断言。
- 并发语义：`--concurrency >= 1` 与 `asyncio.Semaphore` 保留；删除
  `concurrency_error` / `check_concurrency_against_gpu_count` 及其调用点，
  `/gpu/info` 不再返回 `gpu_count`。残留 grep 只命中本节对删除的说明。
- 未改动 `fabel-command.md`（它在本轮由 Fable 更新，保持未提交状态）；未提交 `.env`。

---

## 7. `/lint` 连接失败被误判为代码错误（2026-12-07）

### 7.1 现象与损失

007 算子上，`/lint` 的连接失败被当成“nvcc 拒绝了候选代码”：消耗一次修复机会，
并向模型发起一次针对不存在的语法错误的修复请求。用户实测损失 **1772 tokens + 71 秒**。
代码复核确认路径成立；本仓库日志中没有该 007 运行的原始记录，损失数字采用用户实测。

### 7.2 根因复核

1. `src/servers/compile.py` 与 `src/servers/gpu.py` 的 `uvicorn.run(...)` 都没有设置
   `timeout_keep_alive`，使用 uvicorn 默认的 **5 s**。
2. `src/resources/client.py` 的 `TCPConnector(limit=1024)` 没有设置 `keepalive_timeout`，
   aiohttp 默认 15 s，长于服务端 5 s；LLM 单次生成约 200 s，连接闲置后池中留下服务端
   已关闭的死连接。
3. `src/agents/adapters.py::_post_sources` 把所有 `aiohttp.ClientError` 包成调用方给的
   `error_cls`；`/lint` 场景即 `LintError`，`classify_failure` 映射为 `FailureKind.LINT`，
   修复环据此请求 LLM 修语法。

### 7.3 修复

**A. 连接生命周期**

- `src/resources/client.py` 新增 `KEEPALIVE_TIMEOUT_S=4.0`，`TCPConnector` 设置
  `keepalive_timeout=4`，小于 uvicorn 的 5 s；`build_connector()` 便于测试。
- 超时匹配复核：session 没有全局 `ClientTimeout`；每次 `session.post(..., timeout=...)`
  传入业务超时（lint 120 s、compile 600 s），即请求总超时等于业务预算，不存在更短的
  会话级超时提前打断。

**B. 可重试网络错误**

- 新增 `NetworkError`（`src/agents/errors.py`）与 `FailureKind.NETWORK`；它是
  `RuntimeError`，不是 `FeedbackError`，因此不会被当作代码缺陷反馈给模型。
- `_post_sources` 对连接失败/断连原地指数退避重试，默认 3 次
  （`NETWORK_RETRY_ATTEMPTS`，基数 `NETWORK_RETRY_BASE_DELAY_S=1.0`）；带 nvcc/规则
  检查诊断的 4xx 是真实代码错误，不重试。客户端超时不重试（服务端可能仍在编译同一
  请求），但同样归类为 `NetworkError`。HTTP 状态码的细分见 §7.6。
- `KernelEvaluator.compile_and_validate` 先 `except NetworkError: raise`，不再把它包成
  `CompileError`。
- `repair_until_valid` 在 `FailureKind.NETWORK` 时打 `kb_stop="network-error"` 后直接
  抛出：不调用 `chat.complete`，不进入重复错误/预算判定。
- agent 侧 `stopped_on_llm_fault` 包含 `network-error`，因此不计 `technique_fails`；
  同时把该策略从 `tried_on_version` 移除（候选没有被判定，本版本仍可重试）。
  方向阶段的 `NetworkError` 走独立分支，不增加 `direction_failures`。

### 7.4 失败分类路径变化

| 场景 | 修复前 | 修复后 |
|---|---|---|
| `/lint` 连接失败 | `aiohttp.ClientError` → `LintError` → `FailureKind.LINT` → 修复 LLM | 3 次退避重试；仍失败 → `NetworkError` → `FailureKind.NETWORK` → 不调用 LLM，`kb_stop=network-error` |
| `/compile` 连接失败 | `ClientError` → `CompileError` → `FailureKind.COMPILE` → 修复 LLM | 同上（`compile_and_validate` 不再包装） |
| HTTP 400 真实语法错 | `LintError` → 修复 LLM | 不变，且不重试 |
| 客户端超时 | `error_cls` → 修复 LLM | `NetworkError`（不重试），按网络上报 |
| 技术失败记账 | `technique_fails +1` | 不变；`tried_on_version` 移除该策略 |
| 方向阶段编译服务故障 | `direction_failures +1` | 独立网络分支，不累计方向失败 |

### 7.5 测试与结果

- 新增 `tests/test_network_retry.py`：
  - `ServerDisconnectedError` 后重试成功（`/lint`）；
  - 连续 3 次连接失败最终抛 `NetworkError`，不是 `LintError`/`CompileError`；
  - HTTP 400 不重试、仍抛 `LintError`；
  - `keepalive_timeout=4` 小于服务端 5 s；
  - `repair_until_valid` 遇到 `NetworkError` 时 LLM 调用数为 0、`kb_attempts=1`、
    error event 的 `error_kind=network`。
- `tests/test_execution.py`：`NetworkError` 独立分类、错误文案不含 LINT/COMPILATION、
  `compile_and_validate` 不把它包装成 `CompileError`。
- `tests/test_agent_loop.py`：网络故障不计 `technique_fails`、不占用
  `tried_on_version`、step 行写明服务不可达而不是 LINT。
- 全量单测：**289 tests OK**；提交 `035a75c`。

### 7.6 收紧原则：HTTP 状态码分流（第二轮）

原则：只有规则检查给出的语法性/契约性错误才能进入 LLM 修复请求；连接失败、超时、
服务端 5xx 等基础设施问题一律不进。

上一轮只处理了连接异常与客户端超时。`_post_once` 仍对所有非 200 响应
`raise error_cls`，于是 `/lint` 的 500/502/503/504/429、以及服务端自己超时后返回的
400 `{"message": "lint timeout"}`（`src/servers/compile.py:377`）、422 校验错误都被
归成 `LintError`，触发一次修复 LLM。

判定改为**正向识别代码诊断**：

| 响应 | 判定 | 处理 |
|---|---|---|
| 4xx，body 含源文件位置（`*.cu(12):`、`*.cpp:12:`）或 `undefined reference` | 规则检查/编译器诊断 | 代码错误：原样抛 `LintError`/`CompileError`，进修复，不重试 |
| 400，body 为 `lint timeout`、编译 360s 超时、UTF-8 解码失败、头文件定位失败等 | 服务端/请求基础设施 | 3 次退避重试；仍失败抛 `NetworkError(reason=service-timeout / service-request / service-internal)` |
| 408 / 429 / 5xx | 基础设施 | 同上，`reason=service-timeout / service-throttled / service-5xx` |
| 422 | 请求校验失败 | 同上，`reason=service-validation` |
| 其他非 200（如 404） | 非规则诊断 | 同上，`reason=service-request` |

- 只有明确匹配 cuda/C++ 源文件位置或链接错误标记的 body 才算代码错误；不匹配的
  一律不进 LLM，避免把 Python 异常名里的 `Error:` 误当 nvcc 诊断。
- body 明确写着 `Unexpected error` / `Unhandled exception` 时优先判为
  `service-internal`，即使内部异常文本含有源文件位置也不进修复。
- `NetworkError` 新增 `reason` 字段；`classify_error` 在类型文本后追加
  `[reason=...]`；`error_events.jsonl` 新增 `reason` 字段；adapters 的每次重试日志
  带 `reason` 和 HTTP 状态。修复环日志与 step 行因此能区分
  `service-5xx`、`service-timeout`、`service-validation`、`service-throttled`、
  `connection`、`client-timeout`。
- 测试：`tests/test_network_retry.py` 新增
  `test_infrastructure_statuses_never_reach_the_repair_llm`，用 subTest 覆盖
  500、503、429、400+`lint timeout`、422 五种情况，断言各重试 3 次、最终抛
  `NetworkError`、LLM 调用数为 0、`error_events` 的 `reason` 正确、step 行
  `retry=0`；`test_http_status_error_is_not_retried` 改用真实 nvcc 诊断 body，
  确认诊断型 400 仍抛 `LintError`、不重试。
- 全量单测：**290 tests OK**。

### 7.7 `force_close=True` 评估（结论，本轮未改）

按当前约 200 秒一次请求的节奏，连接池复用几乎没有收益：本地 TCP 握手约 0.1 ms，
相对 200 秒的 LLM 生成和 120/600 秒的 lint/compile 可忽略。`force_close=True` 会
让每个请求新建连接、响应后关闭，**从结构上消除“池中死连接被复用”这一类问题**，
也不再依赖“客户端 4s < 服务端 5s”的时序假设；届时 `keepalive_timeout` 不再生效。

代价是每次请求多一次握手和客户端 `TIME_WAIT`。按 40 并发、约 0.4 req/s 估算，
同时存在的 `TIME_WAIT` 只有几十个，远低于本机临时端口上限；40 个并发 lint/compile
同时建连对 uvicorn 也是正常负载。因此判断是：**可以做，且更简单可靠**，但它是
一行独立改动，不能替代本轮的状态码分流——5xx/429/超时/服务重启仍然需要
`NetworkError` 与重试。建议在状态码分流稳定后单独落地；若将来请求频率大幅提高或
接入代理/LB，再重新评估 keepalive 的收益。

---

## 8. Artifact 彻底移除 sha / noise / shapes 字段（2026-12-07）

### 8.1 口径

在上一轮“逐版本去重”的基础上再收紧：`driver_sha`、`ncu_driver_sha`、
`noise_p95`、`shapes` 不从任何输出中出现——包括 `versions.jsonl`、
`optimization_log.jsonl`、run 日志，以及 run 级 `harness.json` 的
`driver_sha256` / `ncu_driver_sha256`。只保留结果性字段。

### 8.2 修改

- `artifacts.log_step` / `log_version` / `commit_version` 删除 `shapes`
  参数与字段（两个 sha 字段上一轮已删）。measured row 只保留
  `time/step/retry/retry_max/bottleneck/technique/success/e2e_ms/verified/
  gate/base_kernel_ms/message` 与 `version`；speedup 与 committed 状态仍由既有
  `message` 文本表达，不新增结构化字段。
- 删除只服务该字段的整条链路：`artifacts.flat_shapes()`、
  `Validation.shape_bench`、`KernelEvaluator.last_shape_bench`。
  per-shape 聚合逻辑随后在 §9 一并删除。
- `harness.json` 删除 `driver_sha256` / `ncu_driver_sha256`，保留
  `frozen_at`、`driver_source`、`ncu_driver_source`。harness 冻结机制不变：
  run 内仍只编译 `harness/` 下的冻结副本；内存中的 sha 只用于“源文件在运行中
  被修改”的一次性警告，不再写出或打印哈希值。
- run 日志：初始化摘要从 `Initial e2e (geomean over shapes): … ms` 改为
  `Initial e2e: … ms`，不再提 shapes。
- 解析方：所有已删除字段按缺省处理（`row.get(...)`），旧 artifact 仍可解析。

### 8.3 样例对比

`versions.jsonl`，改动前：

```json
{"time": "2026-12-07 10:00:00", "step": 3, "version": 2, "bottleneck": "wave_quantization", "technique": "wave_quantization_fix", "success": true, "e2e_ms": 1.21344, "verified": true, "gate": 1.05, "driver_sha": "3f9c…（64 hex）", "ncu_driver_sha": "a71e…（64 hex）", "shapes": {"N=2048": {"key": "N=2048", "e2e_ms": 0.796592, "params": {"N": 2048}, "bytes": 8192, "ncu_argv": ["-k", "kernel"]}}, "message": "passed, speedup 1.05x"}
```

改动后：

```json
{"time": "2026-12-07 10:00:00", "step": 3, "version": 2, "bottleneck": "wave_quantization", "technique": "wave_quantization_fix", "success": true, "e2e_ms": 1.21344, "verified": true, "gate": 1.05, "message": "passed, speedup 1.05x"}
```

`optimization_log.jsonl`，改动前：

```json
{"time": "2026-12-07 10:00:00", "step": 3, "retry": 0, "retry_max": 10, "bottleneck": "wave_quantization", "technique": "wave_quantization_fix", "success": true, "e2e_ms": 1.21344, "verified": true, "gate": 1.05, "driver_sha": "3f9c…（64 hex）", "ncu_driver_sha": "a71e…（64 hex）", "base_kernel_ms": 0.9123, "shapes": {"N=2048": {"key": "N=2048", "e2e_ms": 0.796592, "params": {"N": 2048}, "bytes": 8192, "ncu_argv": ["-k", "kernel"]}}, "message": "step 3: passed, committed V2, speedup 1.05x"}
```

改动后：

```json
{"time": "2026-12-07 10:00:00", "step": 3, "retry": 0, "retry_max": 10, "bottleneck": "wave_quantization", "technique": "wave_quantization_fix", "success": true, "e2e_ms": 1.21344, "verified": true, "gate": 1.05, "base_kernel_ms": 0.9123, "message": "step 3: passed, committed V2, speedup 1.05x"}
```

### 8.4 测试

- `tests/test_artifacts.py`：两种 writer 的 measured row 都不含
  `driver_sha`/`ncu_driver_sha`/`noise_p95`/`shapes`，且 `entry.get(...)`
  按缺省返回 `None`；`gate`、`e2e_ms` 等结果字段保留。
- `tests/test_agent_loop.py`：harness 冻结测试改为断言 `harness.json` 不含
  `driver_sha256` / `ncu_driver_sha256`；删除 measured/version 行上的 sha 断言。
- 全量单测：**291 tests OK**。

---

## 9. 单 shape 语义：删除多 shape 聚合路径（2026-12-07）

### 9.1 口径

当前实现只做单 shape 优化，框架不为多 shape 预留输出或代码路径。
`kernel-cuda-init` 的 level1 多 shape 算子套件保持不动，但框架侧不再解析或聚合
多 shape 结果。

### 9.2 删除与简化

| 位置 | 处理 |
|---|---|
| `src/agents/protocol.py` | 删除 `parse_bench_lines()`（`{shape_key: payload}`）与 `e2e_geomean()`；新增 `parse_bench_e2e_ms()`：要求**恰好一条** `BENCH_LINE`，0 条或多条都抛 `ProtocolError`；只读 `e2e_ms`，忽略 `key`/`params`/`bytes`/`ncu_argv` |
| `src/agents/execution.py` | `last_e2e_geomean` 改为 `last_e2e_ms`；`compile_and_validate()` / `measure_binary()` 直接保存/返回单值，不再做 per-shape 聚合 |
| `src/agents/selection.py` | `Validation.e2e_ms` 读取 `last_e2e_ms` |
| `src/config/config.py` | 注释从 “end-to-end geomean” 改为 “single-shape end-to-end time” |
| artifacts | `shapes` 字段及写入在 §8 已删除；本轮确认 `versions.jsonl` / `optimization_log.jsonl` 无任何 shape 键 |
| measurement / profile | 检查后没有 per-shape 循环：NCU profiling 按 kernel 取 top-1，`measure_and_route` 的循环是 kernel 选择，均与 shape 无关，保留 |
| run 日志 | 初始化摘要已是 `Initial e2e: … ms`，不含 shape 信息 |
| tests | `test_protocol` 改为单条解析、多条拒绝、0 条/非法值拒绝；`test_selection` 的 fake 属性改名；多 shape 聚合断言删除 |

多 shape 驱动（如 level1）现在会在解析阶段得到明确的
`ProtocolError: ... currently supports a single shape only`，而不是被静默地做几何平均。

### 9.3 当轮 `versions.jsonl` 完整样例（后续精简见 §13）

```json
{"time": "2026-12-07 10:00:00", "step": 3, "version": 2, "bottleneck": "wave_quantization", "technique": "wave_quantization_fix", "success": true, "e2e_ms": 1.21344, "verified": true, "gate": 1.05, "message": "passed, speedup 1.05x"}
```

### 9.4 测试

- `tests/test_protocol.py`：单条 `BENCH_LINE`（payload 带 params/bytes/ncu_argv）
  返回 1.25；两条记录抛 `ProtocolError`；0 条、`e2e_ms<=0` 继续抛错。
- `tests/test_selection.py`：`FakeEvaluator.last_e2e_ms`。
- 全量单测：**292 tests OK**。

## 10. `/lint` 改为前端 PTX 检查 + 确定性机械修复（2026-12-07）

### 10.1 原因

`/lint` 之前执行 `nvcc ... -c cuda_model.cu -o lint.o`，会进入 ptxas，
语义等同于一次完整编译；而 lint 失败又被归为 `FailureKind.LINT` 送进
大模型修复环，为纯粹的语法/拼写问题白花一次 LLM 调用。lint 应当只是
前端语法检查：失败先做确定性机械修复，修不好就放行给 `/compile`。

### 10.2 CUDA 11.8 的 flag 差异

本机只有 CUDA 11.8：`nvcc` 没有 `-fsyntax-only` / `-fdevice-syntax-only`
（报 `Unknown option`），也没有 `sm_90a`。等价做法是：

```
nvcc <include flags> -std=c++17 -arch=sm_XX -ptx cuda_model.cu -o lint.ptx
```

`-ptx` 在 CUDA 前端和 PTX 生成后停止，不运行 ptxas，并丢弃 host 代码，
正好符合“host 是共享 driver、不检查”的语义。服务端保留原有 include
flags、arch、120 s 超时与错误裁剪（`clip_error_output`）。

为同时兼容 A40/CUDA 11.8 与公司 H100/CUDA 12，服务端在进程内做一次
特性检测并缓存（`nvcc_supports_device_syntax_only()`）：用一个极小样例
探测 `nvcc -fdevice-syntax-only -c` 是否被接受。支持（CUDA 12）时使用
`-fdevice-syntax-only -c cuda_model.cu -o lint.o`（最纯粹的前端检查）；
不支持（CUDA 11.8 报 `Unknown option`）时回退到 `-ptx -o lint.ptx`。
两种模式的 include flags、arch、120 s 超时、错误裁剪与错误解析完全共用；
每次 `/lint` 请求在日志里打一行 `front-end check mode: device-syntax-only|ptx`。

### 10.3 改动

| 位置 | 处理 |
|---|---|
| `src/servers/compile.py` | 新增 `build_lint_command()` 与一次性特性检测：CUDA 12 用 `-fdevice-syntax-only -c ... -o lint.o`，CUDA 11.8 回退 `-ptx ... -o lint.ptx`；`/lint` 端点记录每次所用模式 |
| `src/agents/mechanical_fixes.py`（新增） | 确定性修复器 + lint 编排；无 LLM；网络错误照常抛 `NetworkError` |
| `src/agents/selection.py` | lint 阶段改为 `lint_with_mechanical_fixes()`；lint 失败不再抛出；`FailureKind.LINT` 在修复环中只做安全网：记录后直接抛出，绝不再请求 LLM |

机械修复规则（对齐 kernel-opt）：

| 规则 | 内容 |
|---|---|
| H | 按未定义符号映射到 CUDA 头：`CU_TENSOR_MAP_*`/`CUtensorMap`/`cuTensorMap*`→`<cuda.h>`；`cudaTensorMap*`/常用 runtime 符号→`<cuda_runtime_api.h>`；`__mbarrier_*`/`__pipeline_*`→`<cuda_pipeline.h>`；已有 include 不重复添加 |
| R1 | `CU_TENSOR_MAP_*` / `*TensorMap*` 家族近似拼写，用 difflib 在规范符号表内就近纠正 |
| R2 | 重复 cast 关键字：`static_cast_cast` → `static_cast` |
| R3 | barrier 原语缺 `__` 前缀：`mbarrier_t` → `__mbarrier_t`（同族 `mbarrier_*`） |

保留/回滚判据：每轮修复后重跑 lint，仅当 `identifier "X" is undefined`
诊断数**严格减少**才保留；否则回滚到上一版候选。最多 2 轮。修复后仍
不通过则返回“放行”，由 `/compile` 的真实编译错误暴露问题（compile
失败仍按原有逻辑进入 LLM 修复）。

### 10.4 测试

- `tests/test_mechanical_fixes.py`：R1/R2/R3/H 单测、未知符号不改写、
  include 去重；编排层覆盖修复后 lint 通过（保留）、无改善（回滚）、
  不可修复（不重试直接放行）、网络错误透传。
- `tests/test_selection.py::AdvisoryLintTests`：lint 失败时 `chat.calls==0`；
  机械修复命中后使用修复版代码；无改善回滚；`/compile` 失败仍触发
  `chat.calls==["repair"]`（compile 路径行为不变）。
- `tests/test_compile_server.py`：探测到 `Unknown option` → 回退 `-ptx`
  （不含 ` -c ` 与 `lint.o`）；探测成功 → `-fdevice-syntax-only -c`；
  探测异常 → 回退；探测结果缓存、每进程只跑一次。
- 本机 nvcc 11.8 实测：`mbarrier_t` 报 undefined → R3+H 修复后 lint 通过，
  undefined 诊断数 1→0；`-fdevice-syntax-only` 探测返回 `Unknown option`，
  自动走 `-ptx`。
- 全量单测：**314 tests OK**。

## 11. 启动预检不再用 nvcc arch 列表校验 SM（2026-12-07）

### 11.1 问题

`scripts/check_shared_services.py` 原来把 `sm_90a` 拼成 `compute_90a`，
到编译服务 `/info` 返回的 `nvcc --list-gpu-arch` 列表里查找。该命令只列
基础架构（`compute_90`），从不列 `a` 变体，于是 H100/H800/B200 等
`sm_90a`/`sm_100a`/`sm_103a` 目标在预检阶段就被误拦，a 变体架构全部
无法启动。

### 11.2 修改

- 删除 arch 列表校验及 “compile service nvcc does not list ...” 失败分支，
  以及 “supports {needed_arch}” 输出；型号→SM 一律以
  `src/agents/gpu_models.py` 的 `GPU_CAPABILITIES` 为准，不向 nvcc 求证。
- 保留三项校验，并抽成纯函数 `resolve_gpu_target(product_name, actual_cap,
  explicit_model)`（`GpuTargetError` 报错，`GpuTarget.warning` 返回提示）：
  1. 型号必须能匹配 `GPU_CAPABILITIES`；匹配不上（自动识别失败或显式型号
     未知）必须显式指定 `GPU_MODEL` 并报错；
  2. form factor 必须在表内受支持；
  3. 实机 `compute_cap` 与表内声明一致；表内未声明算力的条目用 SM 目标
     推断算力比对，推断不出则跳过，避免误报（b300 现已声明 10.3）。
- 显式 `GPU_MODEL` 与实机识别不符时仍打 stderr NOTE，并使用显式值。
- `/info` 仍返回 nvcc 版本与 archs 供展示；预检单独尝试读取，失败只打
  NOTE，不影响预检（不再依赖）。
- “Resolved target” 日志保留；stdout 仍是 `GPU_MODEL` / `GPU_FORM_FACTOR` /
  `GPU_SM` 三行。

### 11.3 残留风险

不再预检 nvcc 是否真能编 `sm_90a`/`sm_100a`/`sm_103a`。如果编译服务上的
nvcc 过旧、不认识该目标，会在第一次真实编译时以 nvcc 的直接错误暴露
（例如 `nvcc fatal: Unsupported gpu architecture 'compute_90a'`），那个
错误信息比预检的 arch 推断更直接，且不会误伤 a 变体。

### 11.4 测试

- `tests/test_check_shared_services.py`：H800 + compute 9.0 → sm_90a；
  `/info` 的 archs 故意不含 compute_90a 仍通过（证明不再查 archs）；
  A100 实机 + 显式 H100 → 算力不符报错；未知型号/未知显式型号报错；
  b300 声明 10.3 并通过；表内无声明算力时按 sm 推断、推断不出时跳过；
  显式型号与实机不符 → 警告但仍用显式值；form factor 不受支持报错；
  `/info` 不可用不阻塞。
- 全量单测：**325 tests OK**。

## 12. GPU_CAPABILITIES 按 NVIDIA 官方资料校准（2026-12-07）

### 12.1 数据来源

- 算力表：<https://developer.nvidia.com/cuda-gpus>（查证日期 2026-12-07）
- nvcc `--gpu-architecture` 合法取值：
  <https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#gpu-architecture>

校准后的型号 → 算力 → 编译目标：

| 算力 | 型号 | target |
|---|---|---|
| 12.1 | GB10 / DGX Spark | `sm_121a` |
| 12.0 | RTX PRO 6000 Blackwell（RTX 50 系同为 12.0） | `sm_120a` |
| 11.0 | Jetson Thor T5000/T4000 | `sm_110a` |
| 10.3 | GB300 / B300 | `sm_103a` |
| 10.0 | GB200 / B200 / B100 | `sm_100a` |
| 9.0 | GH200 / H200 / H100 | `sm_90a` |
| 8.9 | L4 / L40 / L40S / RTX 6000 Ada | `sm_89` |
| 8.6 | A40 / A10 / A16 / A2 / RTX A6000 | `sm_86` |
| 8.0 | A100 / A30 | `sm_80` |

具体修正：`b300` 的 `compute_cap` 由 `None` 改为 `"10.3"`；`rtx_pro_6000`
的 target 由 `sm_120` 改为 `sm_120a`；新增 gh200/gb200/gb300/a30/a10/a16/
a2/l4/gb10(dgx spark)/jetson_thor 等条目。

### 12.2 a 变体策略

只要该架构有 a 变体就固定写成 a 变体：`sm_90a`、`sm_100a`、`sm_103a`、
`sm_110a`、`sm_120a`、`sm_121a`；Ampere/Ada（sm_80/86/87/88/89）没有
a 变体，保持 `sm_80`/`sm_86`/`sm_89`。

### 12.3 区域特供型号

H800/H20 与 A800 不在 NVIDIA 官方算力表里，按同为 GH100/GA100 硅片处理：
H800/H20 = 9.0/`sm_90a`，A800 = 8.0/`sm_80`；表中注释已写明依据。

### 12.4 名称匹配

型号 token 先按长度降序、再按完整词匹配：`gb200` 不会被 `b200` 抢、
`gb300` 不会被 `b300` 抢、`a100` 不会被 `a10` 抢、`a30` 不会误中
`RTX A3000`。

### 12.5 测试

- `tests/test_gpu_models.py`：逐型号断言 `compute_cap` 与 `target`
  （表键集合与期望表完全一致）；断言凡有 a 变体的架构一律用 a 变体、
  Ampere/Ada 不带 a；新增型号的检测用例及整词匹配反例。
- `tests/test_check_shared_services.py`：b300 改为断言声明 10.3。
- 全量单测：**328 tests OK**。

## 13. 收窄耗时段：只写 versions.jsonl（2026-12-07）

### 13.1 口径

- 删除 `gate`（固定 1.05x，无信息量）、`verified`（vacuity 结论不作为有价值
  记录）与 `base_kernel_ms`（含义不清、不需要）。
- 三个耗时段 `e2e_ms`、`kernel_ms`、`non_kernel_ms` **只属于提交版本**，写在
  `versions.jsonl` 的版本行。
- `optimization_log.jsonl` 是优化过程每一步的记录，不含任何耗时字段，只保留
  过程性字段：`time`、`step`、`retry`、`retry_max`、`bottleneck`、`technique`、
  `success`、`message`；`event="early_stop"` 行保留其事件字段（`stop`、
  `confidence` 等），同样没有耗时段。

### 13.2 语义（重要）

NCU 只在 step 起点对**当前已提交代码（incumbent）**做 duration 探测；候选代码
只测 e2e，不做 NCU。因此 `versions.jsonl` 中：

- `e2e_ms`：本行提交版本的端到端时间；
- `kernel_ms`：该 step 起点 incumbent 的 NCU duration 之和；
- `non_kernel_ms`：该 step 起点 incumbent 的 e2e − `kernel_ms`。

`kernel_ms`/`non_kernel_ms` **不是本次提交版本的 kernel 时间**，日志与字段注释
均按此写明。拿不到 NCU 数据时（step 0 初始化等）两个字段写 `null`，不填 0、
不做估算。字段注释见 `src/agents/artifacts.py` 的 `log_version()` /
`commit_version()`；`log_step()` 的 docstring 明确说明耗时只去
`versions.jsonl` 读取。

### 13.3 改动后的两行样例

`versions.jsonl`（step 起点 incumbent：e2e 1.25 ms、kernel 0.9123 ms）：

```json
{"time": "2026-12-07 10:00:00", "step": 3, "version": 2, "bottleneck": "wave_quantization", "technique": "wave_quantization_fix", "success": true, "e2e_ms": 1.21344, "kernel_ms": 0.9123, "non_kernel_ms": 0.3377, "message": "passed, speedup 1.05x"}
```

`optimization_log.jsonl`（只有过程字段，没有耗时段）：

```json
{"time": "2026-12-07 10:00:00", "step": 3, "retry": 0, "retry_max": 10, "bottleneck": "wave_quantization", "technique": "wave_quantization_fix", "success": true, "message": "step 3: passed, committed V2, speedup 1.05x"}
```

无 NCU 数据时版本行写作 `"kernel_ms": null, "non_kernel_ms": null`。改动前的
两行见 §8.3（含 `verified`/`gate`/`base_kernel_ms`）。

### 13.4 测试与引用检查

- `tests/test_artifacts.py`：`optimization_log` 行没有
  `e2e_ms`/`kernel_ms`/`non_kernel_ms`；`versions.jsonl` 行携带三者，且不含
  `gate`/`verified`/`base_kernel_ms`。
- `tests/test_agent_loop.py`：过程行按 `step` 且非 `event` 行筛选（不再用
  `e2e_ms is not None` 判定测量行），并断言无耗时段；版本行仍断言
  kernel/non-kernel 为 step 起点 incumbent 值。
- 引用检查：`src/` 与 `scripts/`、`docs/evidence/` 均无读取
  `optimization_log` 耗时字段的代码或分析脚本；仓库内原有读取点只在测试里，
  已全部改为按过程字段筛选或改读 `versions.jsonl`，没有残留坏引用。
- 全量单测：**333 tests OK**。

## 14. 知识库移植：替换清单（2026-12-07）

### 14.1 来源与口径

材料：`/home/lihl/reference/kb_company_update_2026-12-07.md`（公司知识库修改记录，
逐文档新增内容原文；提交 `963ea99`、`ed8e4cb`、`06ac38d`）。按用户口径：材料覆盖
到的内容一律以材料为准，凡与旧文冲突的表述直接替换，不做两版并存；材料没覆盖的
内容不动，不重写文档风格。所有 ```cuda 代码块由脚本从材料中按 fence 逐行提取后
写入，未改一字；Caveats 文本块同样逐字写入。

### 14.2 逐文件替换

**策略（10 个，`knowledge_base/strategies/`）**

- `wgmma_async.md`：`## Code Example` 的 Upstream reference 指针整段替换为材料
  §一 `wgmma_async` 的 ```cuda 块（m64n128k16 inline PTX、commit/wait 批次与多级
  在飞流水线）。其余段落未动。
- `tma_async_copy.md`：`## Code Example` 替换为 §一 `tma_async_copy` 的 3D TMA
  完整示例（其中 `cp.async.bulk.tensor.3d` 一行按 PTX ISA 补 `.tile`，见 §14.7）。
  `## Implementation Notes` 第 2 条原本写「`cuTensorMapEncodeTiled`
  (driver API) 或 `cudaTensorMapEncodeTiled` (runtime API)」，替换为「只能用
  `cuTensorMapEncodeTiled`（`#include <cuda.h>`）；运行时拼写
  `cudaTensorMapEncodeTiled` 在 CUDA 12.x 头文件中不存在」——依据材料 §二
  `tma_multicast_swizzle` 代码注释中对该编译错误的明确说明。
- `setmaxnreg_register_reallocation.md`：`## Code Example` 替换为 §一
  `setmaxnreg_register_reallocation` 的 dec/inc 示例；`## Applicable Scenarios`
  的架构行由「H100 (sm_90a) or newer (B100/B200, sm_100a)」替换为材料架构列的
  `sm_90a / sm_100a / sm_101a / sm_103a / sm_120a`；`## Implementation Notes`
  第 4 条由「consumer 执行 `setmaxnreg.inc`」改为「可选；`__launch_bounds__(THREADS, 1)`
  下 consumer 已持有最大预算，省略 `.inc` 合法且更简单」；`## Caveats` 末尾追加
  材料同名节的 text 片段（committed kernel 的 `.dec` 置顶、`.inc` 可选、
  `-gencode=arch=compute_90a,code=sm_90a`，plain `sm_90` 会被 ptxas 拒绝）。
- `warp_specialization.md`：`## Code Example` 替换为 §一
  `warp_specialization` 的 producer/consumer 骨架（mbarrier + TMA，
  `<cuda_awbarrier_primitives.h>` C 风格接口）。其余段落未动。
- `thread_block_cluster.md`：`## Code Example` 替换为 §一
  `thread_block_cluster` 的 2x2 cluster + DSMEM 示例；`## Caveats` 末尾追加
  材料同名节的 text 片段（GroupNorm 3.77x 的 `cg::this_cluster()` /
  `cluster.map_shared_rank` 模式；`__cluster_dims__(4,1,1)` + plain `<<<>>>`
  在编译期固定形状时不需要 `cudaLaunchKernelEx`）。
- `cluster_geometry_tuning.md`：`## Code Example` 替换为 §一
  `cluster_geometry_tuning` 的 host 侧动态选型 + `cudaLaunchKernelEx` 示例。
- `programmatic_dependent_launch.md`：`## Code Example` 替换为 §一
  `programmatic_dependent_launch` 的 PDL 双内核示例；`## Implementation Notes`
  第 5 条「`__threadfence_system()` or the proper memory ordering」替换为材料
  代码注释的「`__threadfence()` 确保全局可见」。
- `tcgen05_blackwell.md`：`## Code Example` 替换为 §一
  `tcgen05_blackwell` 的概念流程（alloc/mma/ld/st + TMEM 地址位域）；修正
  `## Implementation Notes` 第 4 条中被写反的语义：`tcgen05.ld` 为 TMEM ->
  registers（目标寄存器列表在前），`tcgen05.st` 为 registers -> TMEM（目标 TMEM
  地址在前）——依据材料代码注释；`## Principle` 第 1 条原写「MMA operands are
  read from TMEM instead of shared memory / registers」，按材料代码注释改为
  「D 在 TMEM；A 可来自 TMEM 或 shared memory，B 来自 shared memory」；
  `## Applicable Scenarios` 与 `## Caveats` 的架构由 `sm_100a / sm_101a` 补齐为
  材料架构列的 `sm_100a / sm_101a / sm_103a`。
- `tmem_allocation_tuning.md`：`## Code Example` 替换为 §一
  `tmem_allocation_tuning` 的 alloc/dealloc/relinquish 示例；
  `## Applicable Scenarios` 架构由「B100/B200, sm_100a」补齐为
  `B100/B200/B300, sm_100a / sm_101a / sm_103a`。
- `dynamic_parallelism.md`：`## Code Example` 替换为 §一
  `dynamic_parallelism` 的 CDP quicksort / AMR 示例；按材料要求不注入 prompt
  （见 §14.3）。
- `cp_async_pipelining.md`：示例本体不动；仅在 `## Caveats` 末尾追加材料 §一
  `cp_async_pipelining` 的 text 片段（单缓冲 prefetch RMSNorm 82.3x；16B
  `cp.async` fast path + 边界回退 depthwise conv 6.85x）。

**组合（12 个，`knowledge_base/combinations/`）**——`## Code Example` 全部替换为
材料 §二对应文档的 ```cuda 块；以下列出除代码块外的正文替换：

- `sm90_gemm_tma_warpspecialized.md`：`## Principle` 末句原写「consumer 在 wait
  后立即释放刚消费的 stage」，与材料纠正的协议冲突，替换为「`wgmma_commit` 后
  `wgmma_wait(1)` 保留本 tile 一个批次在飞，释放的是 PREVIOUS stage；释放当前
  stage 会让 producer 在 wgmma 通过 descriptor 读到一半时覆写 smem」（§二
  `sm90_gemm_tma_warpspecialized` 的代码注释与说明）。
- `sm90_gemm_cpasync_warpspecialized.md`：`## Principle` 中「arming an mbarrier
  to count cp.async completions」替换为材料语义「`cp.async.mbarrier.arrive`：
  barrier 看到每个 producer 线程在其拷贝落地后的一次 arrive；plain `cp.async`
  不产生 transaction bytes，用 `arrive.expect_tx` 会让 consumer 挂死」（§二
  同名节 + §三对应注释行）。
- `sm90_gemm_sparse.md`：`## Principle` 中「a bounded number of in-flight MMA
  batches」替换为「稀疏主循环必须完全 drain（K_PIPE_MMAS = 0）后才能释放 stage」
  （§二 `sm90_gemm_sparse`）。
- `sm90_persistent_ws_rasterized.md`：`## Principle` 中参数名 `log2_swizzle`
  改为材料的 `log_swizzle_size`；「spreading L2 pressure」改为材料语义「让相邻
  cluster 落在相邻 M-tile（L2-friendly）」（§二 `sm90_persistent_ws_rasterized`
  及 §三对应注释行）。
- `sm100_gemm_tcgen05_mainline.md`：`## Principle` 原写「每线程寄存器压力只剩
  A/B fragments，MMA warp 寄存器用于 descriptor 操作数」，与材料「mainloop 完全
  通过 smem descriptor 读 A/B，无 operand register fragment；register tiling
  用于 TMEM->register 的 epilogue」冲突，按材料替换（§二
  `sm100_gemm_tcgen05_mainline` 代码注释）。
- `sm90_gemm_tma_no_ws.md`、`sm90_gemm_mixed_input.md`、
  `tma_multicast_swizzle.md`、`async_sync_elimination.md`、
  `setmaxnreg_ws_reallocation.md`、`sm100_gemm_mixed_tma_cpasync.md`、
  `sm100_gemm_blockscaled_fp8.md`：仅替换 `## Code Example`，正文未动。

**按材料 §四不动的文件**

- `knowledge_base/combinations/cluster_coordination.md`：材料未提。
- `knowledge_base/strategies/tma_swizzle_bank_conflicts.md`：材料明确保留
  Upstream reference（示例本质是 CuTe/CUTLASS 库调用），不注入 prompt。

**厂商名清理（材料 §三）**

- 材料 §三的 10 行注释清理已包含在本次拷贝的代码块原文中（CUTLASS/CuTe 结构性
  注释已改写为纯 PTX 说明），因此没有额外二次改写；逐块扫描厂商名结果为零
  （见 §14.5）。

### 14.3 loader 与测试

- `src/agents/knowledge.py`：`_HIDE_CODE_EXAMPLES` 由 `{"tcgen05_blackwell"}`
  改为 `{"tcgen05_blackwell", "dynamic_parallelism"}`，显式排除两份示例：
  tcgen05 是概念骨架（注入会诱导照抄跑不通的代码），dynamic_parallelism 的代码
  没有低层 API 特征码。依据材料 §一两个文档的「注入 prompt ❌」说明与 §五。
- `tests/test_knowledge.py`：
  - 原 `test_sm90_upstream_reference_is_not_injected` 以 `tma_async_copy` 为
    例，现已改为本地代码块，测试对象换成仍保留 Upstream reference 的
    `tma_swizzle_bank_conflicts`；
  - `test_hidden_code_example_is_not_injected` 覆盖
    `tcgen05_blackwell` 与 `dynamic_parallelism` 两个显式排除项；
  - 新增材料 §五第三条护栏 `test_hopper_code_examples_reach_the_prompt`：
    `wgmma_async` / `setmaxnreg_register_reallocation` / `tma_async_copy` 必须
    以 ```cuda 代码块进入 generation excerpt；
  - 新增 `test_bulk_tensor_ptx_uses_the_tile_qualifier`：扫描 knowledge_base
    所有 ```cuda 块中的 `cp.async.bulk.tensor.<n>d.` 指令，必须带 `.tile`
    （im2col / tile::gather4 / tile::scatter4 变体除外），否则失败；
  - 材料 §五第一、二条护栏（`test_code_examples_are_native_cuda`、
    `test_generation_excerpts_are_vendor_free`）仓库已有，保留并随本次内容通过。

### 14.4 注入 prompt 字符数（前后对比）

统计口径：`KnowledgeBase` 中所有 strategy/combination 文档的
`generation_excerpt` 长度之和（即实际拼进生成 prompt 的知识库片段；不含
playbook 与外层模板）。

| 项目 | 改动前 | 改动后 | 变化 |
| ---- | -----: | -----: | ---: |
| strategies 注入文档数 | 12 | 20 | +8 |
| combinations 注入文档数 | 4 | 16 | +12 |
| strategy excerpt 字符 | 535,869 | 563,179 | +27,310（+5.1%） |
| combination excerpt 字符 | 54,719 | 92,426 | +37,707（+68.9%） |
| **合计字符** | **590,588** | **655,605** | **+65,017（+11.0%）** |

策略侧新增 10 份示例、其中 2 份被显式隐藏，净增 8 份；组合侧 12 份全部生效，
与材料 §五「20 个策略 / 16 个组合注入」一致。

### 14.5 自检与校验

- 代码块逐字符比对：一次性脚本从材料每个文档节提取第一个 ```cuda fence 内容，
  与对应 `## Code Example` 段内容逐行比较；**21/22 文件完全一致；
  `tma_async_copy.md` 有 1 行刻意偏离材料（补 `.tile`，见 §14.7），其余 0 差异**。
- Caveats 三个 text 片段与材料逐字比对：**3/3 完全一致**。
- 厂商名扫描（Code Example 段与全部 generation excerpt，含注释，排除仍为
  Upstream reference 的文档）：**0 命中**。
- `python3 scripts/validate_knowledge.py`：通过（exit 0，计数 24/155/99/45/99/35）。
- 全量单测：**335 tests OK**（较上轮 +2：Hopper prompt 护栏 + `.tile` 护栏）。

### 14.6 需要人工判断的结构差异

1. `sm90_gemm_tma_warpspecialized` 的代码注释写「See "Compile Correctness"
   below」，但本文档（以及我们的组合文档结构）没有 `Compile Correctness` 段；
   按「材料逐字照抄」保留，未自行加章节。
2. 材料代码注释中引用 `[register_tiling_gemm]` 与
   `[mbarrier_pipeline_synchronization]`，我们的 99 个策略文档里没有这两个
   technique（有 `register_blocking` / `async_pipeline_sync_reduction`）；引用
   原样保留，是否需要补策略文档需人工决定。
3. `sm90_gemm_tma_no_ws` 代码块内部不自洽：开头注释写
   `PipelineAsyncMmaStages = 3`，紧接着 `#define MMA_STAGES 2` 并解释「3 < 3
   FAILS」。按用户要求未改材料，原样拷贝；正文未写入具体取值，未受影响。
4. 材料 §五的校验结果写的是 `pytest 327 passed, 1 skipped`，与本仓库的
   unittest 套件（335 tests OK）不是同一套测试，仅作信息记录。

### 14.7 材料核查与偏离（2026-12-07）

- **核对方法**：以 PTX ISA 官方文档
  （docs.nvidia.com/cuda/parallel-thread-execution）与 CCCL libcu++ 的 PTX
  指令页，对公司材料逐条核对；核对日期 2026-12-07。
- **核对结论：材料整体正确**。已确认包括：`tcgen05.alloc` /
  `tcgen05.dealloc`；`tcgen05.mma [d_tmem], a_desc, b_desc, idesc,
  enable_input_d` 形式；`wgmma` m64n8..256k16 与 `commit_group` /
  `wait_group`；`setmaxnreg.dec.sync.aligned.u32`；
  `fence.proxy.async.shared::cta`；
  `mbarrier.arrive.expect_tx.shared::cta.b64`；
  `mbarrier.try_wait.parity.shared::cta.b64`；`sm_101a` 为合法架构；
  `cuTensorMapEncodeTiled` 只有 driver API 拼写；`cudaLaunchKernelEx` 模板
  重载按值传参。
- **发现并修正的一处材料错误**：`knowledge_base/strategies/tma_async_copy.md`
  （材料 §一 `tma_async_copy` 代码块）的内联 PTX 原为
  `cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes`，
  缺少 `.tile`。PTX ISA 中 tiled 形式必须写成
  `cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes`
  （CCCL 生成的 541 个形式中，除 im2col / tile::gather4 / tile::scatter4
  变体外全部带 `.tile`；缺 `.tile` 会直接 PTX 语法错误）。
- **修正内容**：仅补 `.tile`，保留合法的 `.shared::cta` 单 CTA 形式（不改成
  `shared::cluster`），其余内容不变。该文件 `## Implementation Notes` 第 3 条
  正文原本就是带 `.tile` 的
  `cp.async.bulk.tensor.2d.shared::cluster.global.tile...`，修正后文件内部
  不再自相矛盾。此处是「按官方文档替换材料」，也是 §14.5 中唯一一处与材料
  不一致的代码行。
- **护栏**：新增 `test_bulk_tensor_ptx_uses_the_tile_qualifier`，扫描
  knowledge_base 所有 ```cuda 块中的 `cp.async.bulk.tensor.<n>d.` 指令，
  缺少 `.tile`（且非 im2col / tile::gather4 / tile::scatter4 变体）即失败。

## 15. 知识库移植（第二批）：Code Example 批量替换（2026-12-08）

### 15.1 来源与口径

材料：`/home/lihl/reference/kb_code_replace_2026-12-07_part1.md`（1–14 篇策略）
与 `..._part2.md`（15–24 篇 + 附录 A/B/C）。范围 24 篇（18 篇策略 + 6 篇组合）：
把每篇 `## Code Example` 到下一个 `## ` 之间的内容整体替换为材料给出的
```cuda 块，代码逐字照抄；文档其余章节不动。附录 A 的文档一律不动，特别是
`tma_swizzle_bank_conflicts`、`cluster_coordination`、
`multi_stage_software_pipeline`、`tensor_core_precision_tuning` 与
`cp_async_pipelining` 的 Code Example 本体。

### 15.2 逐篇替换结果

24 篇全部存在 `## Code Example` 段，无缺失、无结构错位；全部为闭合
```cuda 块。代码块逐行与材料比对：**24/24 一致**（`tma_async_copy` 按
§15.4 补 `.tile` 后再比对）。

| # | 文档 | 类型 | 代码行数 | 备注 |
| --: | ---- | ---- | --: | ---- |
| 1 | `adaptive_block_sizing` | 策略 | 58 | |
| 2 | `async_pipeline_sync_reduction` | 策略 | 104 | |
| 3 | `atomic_optimization` | 策略 | 49 | |
| 4 | `cache_access_hints` | 策略 | 92 | |
| 5 | `cuda_graphs` | 策略 | 55 | |
| 6 | `double_buffering` | 策略 | 51 | 材料代码后有 661 字符说明文字，按任务口径只保留代码块，未收录（见 §15.7） |
| 7 | `fast_math_optimization` | 策略 | 38 | |
| 8 | `instruction_level_parallelism` | 策略 | 47 | 示例含 `wmma::`，替换后由不注入变为注入（见 §15.7） |
| 9 | `instruction_reordering` | 策略 | 89 | |
| 10 | `l2_cache_persistence` | 策略 | 72 | |
| 11 | `memory_compute_overlap` | 策略 | 55 | |
| 12 | `memory_layout_permutation` | 策略 | 73 | |
| 13 | `reduce_synchronization_frequency` | 策略 | 62 | |
| 14 | `register_blocking` | 策略 | 72 | |
| 15 | `shared_memory_blocking` | 策略 | 46 | |
| 16 | `tma_async_copy` | 策略 | 223 | 代码后的 851 字符说明文字保留在代码块之后（含 "What to change: element type, tile shape, tensor rank/geometry, and the compute loop."） |
| 17 | `unified_memory_optimization` | 策略 | 48 | |
| 18 | `workload_balancing` | 策略 | 45 | |
| 19 | `api_overhead_stack` | 组合 | 31 | 代码注释引用不存在的 `kernel_fusion.md`（见 §15.7） |
| 20 | `gemm_softmax_fusion` | 组合 | 49 | |
| 21 | `latency_hiding_upgrade_path` | 组合 | 61 | |
| 22 | `memory_compute_overlap_pipeline` | 组合 | 59 | |
| 23 | `pcie_transfer_pipeline` | 组合 | 64 | |
| 24 | `tiled_double_buffered_cpasync` | 组合 | 58 | |

### 15.3 附录 B：性能倍数清理（7 条）

| # | 文档 | 位置 | 改动 | 状态 |
| --: | ---- | ---- | ---- | ---- |
| 1 | `strategies/cp_async_pipelining.md` | 第 139 行 | `Two committed shapes worth copying. Form 1, single-buffer prefetch (RMSNorm, 82.3x)` → `Two canonical shapes. Form 1, single-buffer prefetch (RMSNorm)` | 已改 |
| 2 | `strategies/cp_async_pipelining.md` | 第 142 行 | `Form 2, fast path with checked fallback (depthwise conv, 6.85x)` → `Form 2, fast path with checked fallback (depthwise conv)` | 已改 |
| 3 | `strategies/setmaxnreg_register_reallocation.md` | 第 100 行 | 删除 `From a committed kernel (12.21x, 001_Square_matrix_multiplication fp32 V6): `，句子从 `.dec` 开始 | 已改 |
| 4 | `strategies/thread_block_cluster.md` | 第 117 行 | `A committed GroupNorm cluster kernel (3.77x, 035_GroupNorm fp16) shows the full pattern` → `A GroupNorm cluster kernel shows the full pattern` | 已改 |
| 5 | `combinations/tma_multicast_swizzle.md` | 第 78 行 | `verified compiling under sm_90; the helper below is lifted from a committed kernel` → `verified compiling under sm_90` | 已改 |
| 6 | `strategies/fast_math_optimization.md` | — | 删除 `Measured on H800/CUDA 12.9: ~1.2x for moderate arguments;`，保留后半句技术描述 | 原文不存在：仓库内无该句，无需改动；替换后的代码与正文也不含它 |
| 7 | `strategies/tma_async_copy.md` | 代码后说明文字（第 301 行起） | 删除 `; 1.11x on an fp16 sum-reduction over dim1 of a [batch, dim1, dim2] tensor`，保留 `(committed after passing compile + numerics verification)` | 原文不存在：材料给的尾注本身只有 `(committed after passing compile + numerics verification)`，无 1.11x 句；已原样保留该括号 |

保留的硬件规格与精度事实未动：A100 164KB smem / H100 228KB
（`shared_memory_optimization.md`、`dynamic_smem_opt_in.md` 等）、A100 40MB L2
（`l2_cache_persistence.md`）、H100 TF32 ~495 TFLOPS 与 10 位尾数
（`tensor_core_precision_tuning.md`、`tensor_core_utilization.md` 等）、PCIe
带宽/延迟（`pcie_transfer_pipeline.md` 正文等）。

### 15.4 第二处对材料的刻意偏离：`.tile`

材料第 16 篇 `tma_async_copy` 的代码又一次把内联 PTX 写成
`cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes`，
缺 `.tile`。按 PTX ISA 官方文档（同 §14.7）保留正确形式
`cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes`，
其余逐字照抄（写入前由脚本只替换该一处）。这是继 §14.7 之后第二处对材料的
刻意偏离；`test_bulk_tensor_ptx_uses_the_tile_qualifier` 继续覆盖。

### 15.5 注入 prompt 字符数变化

口径同 §14.4：所有 strategy/combination 文档 `generation_excerpt` 长度之和。

| 项目 | 本轮前 | 本轮后 | 变化 |
| ---- | -----: | -----: | ---: |
| strategies 注入文档数 | 20 | 21 | +1 |
| combinations 注入文档数 | 16 | 16 | 0 |
| strategy excerpt 字符 | 563,179 | 569,188 | +6,009（+1.07%） |
| combination excerpt 字符 | 92,426 | 92,424 | −2（−0.002%） |
| **合计字符** | **655,605** | **661,612** | **+6,007（+0.92%）** |

策略侧 +1 的注入文档是 `instruction_level_parallelism`：新示例含 `wmma::`
（`_COMPLEX_CODE_TOKENS` 之一），因此从「不注入」变为「注入」。

### 15.6 自查

- 24 篇 `## Code Example` 全部是闭合 ```cuda 块；代码块与材料逐行比对
  24/24 一致（`tma_async_copy` 按 §15.4 替换后比对），第 16 篇尾注 851 字符
  与材料逐字一致。
- `KnowledgeBase()` 加载成功；`python3 scripts/validate_knowledge.py` 通过
  （exit 0）。
- 全量单测：**335 tests OK**。
- 厂商名扫描（generation excerpt + 非 upstream Code Example）：0 命中。

### 15.7 需要人工判断的结构差异

1. 24 篇均不缺 `## Code Example`，没有结构缺失。
2. 材料第 6 篇 `double_buffering` 在代码块之后还有 661 字符说明
   （"Two notes on why this shape works: ..."）。任务只要求保留第 16 篇的
   代码后文字，因此这两段未收录；如需并入文档，需要人工决定放哪一节。
3. `api_overhead_stack` 新代码注释引用 `see kernel_fusion.md`，仓库没有
   `kernel_fusion.md`（相近文档是 `fused_operations.md` /
   `loop_fusion_optimization.md`）；按材料原样保留。
4. 附录 C 给出的既有 pytest 结果（335 passed, 1 skipped）与本仓库 unittest
   套件（335 tests OK）不是同一套 runner，仅作数量对照。
5. 若把材料中的示例直接编译：多数是片段（引用 `mma_compute`、`TILE_M`、
   `TM`/`TN`、`process_batch`、`kernel_a` 等未定义符号），loader 只校验
   fence 结构，不保证可独立编译；这是材料示例的固有形态，未改写。

## 16. 早停机制已整体删除（2026-12-08，`c8e5162`）

用户要求：任务一律跑满 `NUM_ITERATIONS`，不做任何早停判断。本节记录删除范围，
上文历史条目（含 `EARLY_STOP_DROUGHT`、早停观测点等）保留为当时的记录，不再适用。

删除的符号：

| 文件 | 删除内容 |
| --- | --- |
| `src/config/config.py` | `EARLY_STOP_MIN_STEPS`、`EARLY_STOP_SETTLED_MIN_STEPS`、`EARLY_STOP_DROUGHT`、`EARLY_STOP_MEDIUM_GRACE_STEPS` |
| `src/agents/agent.py` | `_check_early_stop()`、`next_drought_ask`、`_medium_grace_used_on_version`、`last_commit_step`、主循环的 drought/floor/`break` 段、`_unexplored_routes()` |
| `src/agents/selection.py` | `should_stop_early()`、`EarlyStopDecision`、`saturation_settled()` |
| `src/agents/prompts.py` | `build_early_stop_prompt()`、`EARLY_STOP_GPU_SECTIONS` |
| `src/agents/artifacts.py` | `log_early_stop()` |

保留：`check_saturation()` 仍在 `diagnose()` 里做 lane 判定（诊断信息，不控制流程）；
`NUM_ITERATIONS`（默认 200）是唯一的停止条件。

护栏：`tests/test_agent_loop.py::test_no_early_stop_symbols_remain` 断言 `src/` 下
`early_stop` / `EARLY_STOP` / `should_stop_early` / `EarlyStopDecision` / `drought` /
`saturation_settled` 全部 0 命中；`test_runs_all_iterations_even_when_profile_is_saturated`
用已饱和的 NCU profile 验证 `num_iterations=3` 时跑满 3 步。

## 策略选择：软约束

规则代码只做一件事：按「瓶颈 × 当前卡的 SM 白名单」给出候选菜单。
`menu_entries()` 不再接受 `exclude` / `history`，按知识库顺序返回全部可执行条目；
`tier()` 与其常量、`TECHNIQUE_IMPLEMENT_FAILURE_LIMIT`、`BOTTLENECK_SWITCH_LIMIT`
全部删除。每个策略的使用统计（implemented / committed / failed、是否在本代码版本上
试过）由 `history` 与 `tried_on_version` 传入 prompt 的 `SELECTION POLICY` 与
`PER-OPERATOR HISTORY` 两节，由模型自己权衡——是软约束，不是硬过滤。

同一策略可以在后续迭代反复被选中；`previous_technique` 只作为提示（允许重选），
不再从菜单剔除。`num_iterations` 是唯一停止条件。随之删除的流程性硬约束：

| 文件 | 删除内容 |
| --- | --- |
| `src/agents/selection.py` | `menu_entries(exclude, history)` 过滤、`tier()`、`TIER_FRESH/TIER_TRIED/TIER_COMMITTED`、`TECHNIQUE_IMPLEMENT_FAILURE_LIMIT`、`BOTTLENECK_SWITCH_LIMIT`、`choose_technique(exclude)`、`diagnose(exclude)` |
| `src/agents/agent.py` | `_excluded_bottlenecks()`、`diagnosed_on_version`、主循环 “Every applicable strategy was tried … break” 段 |
| `src/agents/prompts.py` | `NOT SELECTABLE THIS STEP` 两处、`build_bottleneck_prompt/build_launcher_prompt/render_bottleneck_menu` 的 `exclude`、`PREVIOUS STRATEGY` 的 “Do NOT select it again” 硬措辞 |

护栏：`test_menu_entries_returns_every_entry_for_the_gpu` 断言菜单只受架构过滤且
顺序等于知识库顺序；`test_prompt_lists_usage_stats_and_allows_reselection` 断言统计与
“tried on this code version” 标记出现且无 “Do NOT select it again”；
`test_run_never_stops_before_num_iterations` 断言全部条目已提交时仍跑满 `num_iterations`。

## 断点续跑（resume）

`folder/state.json` 是单个算子的最新有效检查点，由 `src/agents/resume.py` 的
`RunState` / `save_state` / `load_state` 管理。写入用 `state.json.tmp` + `os.replace()`
原子替换；写失败只 warning，不中断优化。

| 字段组 | 字段 |
| --- | --- |
| 身份校验 | `schema`（固定 1）、`operator_dir`、`gpu_sm`、`driver_sha`、`ncu_driver_sha`、`seed_sha`、`num_iterations`、`commit_gate` |
| 进度 | `next_step`（1-based，恢复后从这里开始）、`version_count`、`current_code_sha`、`current_e2e`、`initial_e2e` |
| 运行属性 | `vacuous`（driver 的数值验证是否形同虚设） |

学习统计（`technique_attempts/commits/fails`、`bottleneck_attempts/commits`、
`tried_on_version`、`lessons`、`last_*`）**不再写进 state.json**：它们已经逐步记录在
`optimization_log.jsonl` 里，resume 时由 `resume.replay_history()` 按 step 分组重建
（成功行算实现次数，`committed V*` 算提交并清空 lessons/版本内 tried，失败行算失败与
教训；LLM/服务故障不计入 technique_fails）。`direction_failures` 恢复为 0。

写入时机：`initialize()` 成功后（`next_step=1`）；每个 `run()` 步骤体末尾（提交/不提交/
`continue` 各路径），写 `next_step=step_count+1`。中断在第 N 步中间时，检查点仍是
“第 N 步开始前”的状态，恢复后重做第 N 步。

### 用于续跑的代码：`latest_valid.cu`

每一步只要产出了验证通过（编译+数值）的候选，就把该步的最终代码写入
`folder/latest_valid.cu`，**无论是否达到提交门槛**；`current_code_sha` 和
`current_e2e` 都指向这份工作代码。下一步、以及 resume，都从这份代码继续；
`V*/init.cu` 与 `versions.jsonl` 仍只记录达到门槛的提交版本。
若某一步 10 次尝试全部失败，`latest_valid.cu` 保持上一步的正确代码不变，所以
resume 拿到的永远是“最后一个正确的实现”。seed 仍是 `initial_e2e` 的基线，
提交门槛/统计口径不变；最终 “Best result” 取所有已提交版本中 e2e 最小者。

`scripts/run_optimization.py --resume`：保留实验目录，逐个算子读取 `state.json`；
`initialize(resume=True)` 跳过种子编译/测量/修复，直接恢复 e2e、`version_count`、
从日志重建学习统计，并从 `latest_valid.cu`（旧状态则回退到 `V{version_count-1}/init.cu`）重新
编译工作代码（只编译，不重新测量——这是恢复后唯一重复的 GPU 开销）。`run()` 从
`next_step` 开始，`step_count = next_step - 1`。日志首行为
`resumed at step N ... (working code latest_valid.cu ...)`。

拒绝续跑（抛 `ResumeError`，不猜、不回退到更早版本）：`schema` 不符；`operator_dir` /
`gpu_sm` / `driver_sha` / `ncu_driver_sha` / `seed_sha` / `num_iterations` /
`commit_gate` 任一与当前运行不符；`latest_valid.cu`（或旧状态的回退 `Vk/init.cu`）
缺失，或其 sha 与 `current_code_sha` 不符。没有 `--resume` 但目录里存在 `state.json`
时只打印一行提示；带 `--resume` 但状态文件不存在时打印“没有可续跑的状态”并按全新
任务处理。
