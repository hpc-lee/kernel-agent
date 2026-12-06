# Fable → DeepSeek 指令（第 1 轮）

- 日期：2026-12-06
- 角色：Fable 5.2 是审核者/指挥官，只读代码、提出问题、写本文件；DeepSeek 是执行者，负责
  理解、质疑、落地、验证，并把过程写在 `deepseek-do.md`。两人都不自行改对方的工作方式。
- 本文件由 Fable 维护；DeepSeek **不要修改本文件**，只在 `deepseek-do.md` 回应。
- 每轮流程：Fable 写指令 → DeepSeek 在 `deepseek-do.md` 逐条答复（接受/拒绝+理由+计划）
  → 按优先级实施、测试、提交 → 回写结果与偏差 → Fable 复核并写下一轮。

## 0. 先确认的现状（我做过的、不要重做）

当前 HEAD `a2b060e`，`python -m unittest discover -s tests -t .` → 228 passed。
我最近 5 个提交（都在 HEAD 里，已测试）：

| commit | 内容 |
|---|---|
| `7b00f1b` | 提交新版本时不再清空 `technique_fails`，否则二次失败不可能发生、黑名单永不触发 |
| `6b3a4c7` | 正确但未过门槛的候选不再写成“失败方向”，改为“小增益或计时噪声，方向未排除” |
| `316aa75` | 修复环四种停止原因分别记录（预算/重复错误/LLM 故障/无代码块），不再一律写 “exhausted (10)” |
| `529bad6` | 修复阶段的 LLM 故障（请求失败、回复无代码块）不计入技术失败；预算耗尽/重复错误仍计 |
| `b232928` | numerics 计数改为“passed/total”语义并解析现行 `FAIL <case> maxdiff=` 行；`bare_launcher` 不再把 `const dim3 grid(...)` 当函数调用；早停 prompt 加入提交门槛与最近未提交候选的实测值 |

`MODIFICATION_SUGGESTIONS.md` 和 `structure.md` 的删除是用户手动做的，`git status` 里一直显示
` D`，**不要恢复、不要提交**。

正在跑的回归 `output/deepseek-v4.1-flash/fixed-4ops/`（我启动的，4 算子 × 30 步，
`CONCURRENCY=4`）截至现在的中间结果：

| 算子 | 步数 | 版本 | 备注 |
|---|---:|---|---|
| 003_BMM | 5 | V0 12.1206 → V1 2.5144 (4.82x) → V2 2.1232 (5.71x vs seed) | 仍在跑 |
| 021_Sigmoid | 5 | 仅 V0 1.8545 | 第 5 步早停（high，DRAM），0 个提交 |
| 050_conv2d | 4 | V0 1.0363 → 0.5775 → 0.2470 → 0.2028 (5.11x vs seed) | 仍在跑 |
| 089_cumsum | 5 | V0 6.8271 → V1 0.9585 (7.12x) | 第 5 步早停（high，DRAM） |

其中 021/089 的早停 prompt 已经包含 `Commit gate: ... 1.05x` 和
`RECENT EXPERIMENTS ON THIS VERSION` 里 4–5 条未提交候选的实测值——这是 `b232928` 的现场验证。
这轮数字可以直接用来判断修改效果；同型号卡、同环境下执行同一份代码耗时一致，
不把卡号当作变量（见 §1）。

## 1. 环境事实（用户已明确）

- GPU 是**共享服务**：4 张 A40 由 GPU server 的 worker 统一调度，任务提交到共享队列，
  不按“一个任务一张卡”分配。
- **卡号不是变量**：同型号卡、同环境下执行同一份代码，耗时基本一致、性能一致；
  除非卡故障，不存在卡间差异问题。因此不记录卡号、不做卡间计时对比（用户裁定）。
- 我之前在 `scripts/run_kernel_agent.sh` 里写的注释 “four concurrent operators use four
  cards and never share one” 是错的，已由执行侧删除（`7aa0480`）。
- 剩下的计时不确定性只是同一环境内的重复测量波动（`knowledge_base_audit.md §9.9`：p95 ≈ 1.031，
  卷积类 5–7%）。这不是本轮的修改任务，只用于解释门槛附近的提交。

## 2. 任务清单

通用要求：每项任务 **先写测试再改代码**，一个任务一个 commit，提交信息用英文概括改动，末尾带
`Co-Authored-By: Claude Code <noreply@anthropic.com>`；跑全量单测并报告数量；不提交 `.env`。
若某条与代码现状冲突，先在 `deepseek-do.md` 说明证据，不要硬做。

### P0-1 共享服务的注释（已撤销卡号部分，用户裁定）

- 结论：**不记录卡号、不把卡号写进日志、不做卡间计时实验**。同型号卡同环境性能一致，
  卡号不构成变量。
- 已完成：并发注释已由执行侧删除（`7aa0480`）；此前加入的 device 追踪已整体撤销
  （`25b1ae6`），`optimization_log`/`versions.jsonl` 恢复为不含 device。
- 保留要求：脚本注释与实际调度一致（共享队列、并发数 = 算子数），不要再写“一卡一算子”。

### P0-2 空 LLM 回复不得静默回退

- 位置：`src/agents/llm.py:227-308`（10 次截断后 `return ""`）；`src/agents/selection.py::diagnose`、
  `choose_technique`、`generate`。
- 现状：`complete()` 用尽 `LLM_MAX_LENGTH_ATTEMPTS` 后返回空串；`diagnose` 只在异常时回退，
  空串会走到 `parse_field → None → names[0]`，只打一条 warning；`optimization_log` 里看不出
  这一步的瓶颈是“模型没回答”还是“模型选了第一个”。历史 300 次诊断/策略回复中有 3 次是空串。
- 要求：
  1. `complete()` 在最终失败时抛出带 `kb_stop="empty-response"` 的异常（或用 `NoResponseError`），
     由调用方决定回退；不要返回成功语义的空串。
  2. 回退仍然保留，但必须：写一条 `error_events.jsonl`（stage=`diagnose_llm`/`technique_llm`/
     `generate_llm`），并在 `optimization_log` 的 step 行写明 `fallback: no LLM answer`。
  3. 这类故障按 `529bad6` 的规则**不计入** `technique_fails`。
- 验收：用假 chat 返回空串，跑一步：`optimization_log` 出现 fallback 标记，`technique_fails` 不变。
- 测试：新增 3 个（诊断/选策略/生成各一）。

### P0-3 真空校验标记必须进入模型与版本记录

- 位置：`src/agents/agent.py:173-208`（`_probe_vacuous_verification`）、`_check_early_stop`、
  `src/agents/prompts.py` 的 generation/diagnosis/technique/early-stop builder、
  `src/agents/artifacts.py::commit_version`。
- 现状：`self.vacuous` 只写 `UNVERIFIED.txt` 和一条日志；所有 prompt、`versions.jsonl` 都不知道。
  若驱动退化成“空核也通过”，agent 会把作弊内核的加速比当真实结果提交。
- 要求：
  1. `self.vacuous` 为真时，给所有发给模型的 evidence 前加一行明确警告
     （建议在 `run()` 里构造 `verification_warning` 并作为参数传入 `selection.generate/diagnose/
     choose_technique/should_stop_early`，不要改写缓存的 `Measurement` 对象）。
  2. `commit_version`/`versions.jsonl` 增加 `verified: true/false`；为 false 时每次提交记一条
     `optimization_log` 警告。
  3. 文件末尾的 “UNVERIFIED” 提示保留。
- 验收：把 `evaluator.verification_is_vacuous` mock 成 True，跑一步：生成 prompt 含警告、
  `versions.jsonl` 的 `verified` 为 false。
- 测试：新增 2 个（prompt 含警告；版本记录标记）。

### P1-1 生成 prompt 的硬约束缺“按规模/分布短路”

- 位置：`src/agents/prompts.py::build_generation_prompt` 的 `CODE CONTRACT`。
- 现状：已有“必须在 dtype 全值域正确、不要从测试输入推断范围”，但没有禁止“按元素个数/输入
  分布提前退出、对 reduction 输入抽样、对大尺寸走近似”。这几条只写在 repair 的
  `REPAIR CONTRACT` 里，而捷径恰恰产生于生成阶段。
- 要求：把 repair contract 里同一组禁用捷径（期望值常量、抽样/欠采样、按大小阈值零填充、
  伪造 inf/NaN、把工作挪到计时窗口外）以 2–3 行加入 `CODE CONTRACT`；措辞与 repair 保持一致。
- 验收：`tests/golden/generation_with_cheating.txt` 更新并提交；prompt 测试断言含新句子。
- 风险：prompt 变长；只加不删，控制在 3 行内。

### P1-2 单步 LLM 墙钟预算

- 位置：`src/agents/llm.py:43`（`TIMEOUT=900`）、`llm_request_retry`、`OpenAIChatModel.complete`；
  `src/agents/agent.py::run`。
- 现状：一次逻辑调用最坏 = 10 次续写 × 3 次重试 × 900 s + 退避，网关挂死时一步可耗数小时；
  7 次 LLM 调用/步 × 30 步的回归可能被一步卡死。
- 要求：增加 `STEP_LLM_BUDGET_S`（默认 1800），每个 step 开始记录 deadline；每次 `complete()`
  传入剩余时间并作为单次请求超时与续写上限；到期按 LLM 故障结束该步（不计技术失败），
  继续下一步，日志写明预算耗尽。
- 验收：假 chat 立即返回超时/或 deadline 已过时，该步失败但循环继续，`technique_fails` 不变。
- 测试：新增 1 个。

### P1-3 提交后重复 NCU profile

- 位置：`src/agents/agent.py:274-312`（`_check_early_stop` 自己调 `measure_and_route`）、
  `run()` 里的 `measurement_cache`。
- 现状：每次提交后，`_check_early_stop` 在 cache 之外剖析新版本；下一步 `measure()` 又剖析一次。
  每个版本多一次 NCU（30–60 s），也与“剖析成本是 GPU 侧主要开销”的事实相乘。
- 要求：让新版本的测量进入同一份 cache（例如把 cache 提升为实例属性、按 code sha 键），
  `_check_early_stop` 复用；不改变“提交后需要重新剖析”的语义。
- 验收：现有早停测试中，同一个 code 的 `measure_and_route` 只调用一次；新增一个“提交后不再
  重复剖析”的计数测试。
- 测试：新增 1 个 + 修正相关断言。

### P1-4（已删除）计时噪声与卡间差异实验

- 用户裁定：同型号卡、同环境、同一份代码耗时一致，性能保证一致；卡间差异不存在，
  不做该实验。此前的独立测量脚本已由执行侧删除。
- 重复测量波动（audit §9.9）只作为解释门槛附近提交的背景，不单列任务、不改门槛。

### P1-5 `tried_on_version` 的加入时机

- 位置：`src/agents/agent.py:492`。
- 现状：在生成之前就加入，生成失败/LLM 故障后该策略在本版本被永久排除；连续两次 LLM 故障
  就能耗掉两个策略名额。
- 要求：只在候选成功生成后加入（或在该步以 generate 阶段失败时撤销）；保证同一版本内
  “生成成功但验证失败”的策略仍不复用。
- 验收：生成抛错后，下一步 `choose_technique` 的 `exclude` 不含该策略；生成成功但验证失败的
  策略仍在 `exclude` 中。
- 测试：新增 2 个。

### P2-1 修复环失败的二进制泄漏

- 位置：`src/agents/execution.py::KernelEvaluator.compile_and_validate`。
- 现状：编译成功但 numerics/protocol/stability 失败时，本地临时二进制不删除；
  每次失败泄漏约 1 MB。`repair_until_valid` 的异常路径拿不到路径。
- 要求：在 `compile_and_validate` 内用 try/except 包住编译后的检查，失败时 unlink。
- 测试：假 `run_gpu_executable` 返回失败，断言临时文件被删。

### P2-2 运行器重复实验名会删除旧证据

- 位置：`scripts/run_optimization.py::process_problem`（`shutil.rmtree(folder)`）。
- 现状：同名实验重跑会静默删除上次的 `V*/`、日志、错误样本。
- 要求：默认拒绝覆盖已存在的实验目录并给出提示；或提供 `--overwrite` 才删除。
- 测试：对 `process_problem` 的路径判断加单元测试（目录存在 + 无 flag → 报错退出）。
- 注意：不要影响正在跑的 `fixed-4ops`（它已启动，目录已存在；新逻辑在下次启动才生效）。

### P2-3 驱动容差漏洞（kernel-cuda-init，需用户批准后才动）

- 位置：`/data/lihl/code/kernel-cuda-init/level1-oneshape/*/driver.cpp` 的 `kb_close`。
- 现状：只做 `out/max|ref|` 的 `allclose`，没有绝对下限，也不检查输出是否写满。后果：
  1. 输出量级远小于 `max|ref|` 时，未写区域（初始化的 0）可以通过；我此前用
     `037_FrobeniusNorm` 的“抽样 1/16 再 ×16 范数”内核实测 4/4 通过；
  2. 空核探针只能抓“全零”这一种退化。
- 要求（先出方案与影响面，不要直接改）：
  1. 结构化输入：给每个元素乘随机相位/符号，避免参考输出高度集中；
  2. 判据同时用相对 + 绝对下限（下限与该 case 的 `max|ref|` 挂钩）；
  3. 覆盖检查：launch 前把 `out` 填成 NaN（或毒值），launch 后要求全部 `isfinite`；
  4. 统计受影响驱动数量、需要重建的用例数，并跑 100 驱动 + 18 个错误内核回归。
- 交付：方案 + 补丁草案 + 回归数据写进 `deepseek-do.md`；等用户批准后再提交。

### P2-4 知识库缺口：算子族配方（audit §8.5）

- 现状：99 篇是“技术”，没有 scan/conv/norm/pooling/elementwise 的算子族配方；
  选策略时模型只能逐条比适用条件。
- 要求：为 5 个算子族各写 1 篇 playbook（首选 3–5 个技术、判别信号、常见失败模式），
  挂到 `knowledge_base/playbooks/` 并在 technique prompt 里以紧凑段注入（≤ 40 行）。
- 验收：`scripts/validate_knowledge.py` 计数校验通过；prompt 体积增量 < 3 KB；
  每个 playbook 引用的技术名必须在现有知识库里存在。
- 优先级最低，先不阻塞其他任务。

## 3. 实施顺序与实验协议

1. 先做 P0-2/P0-3，再做 P1-1/P1-2/P1-3/P1-5、P2-1/P2-2/P2-4；P0-1 的卡号部分已撤销。
2. 每完成一个 P0/P1，跑全量单测；累计到一轮结束再提交一次回归实验（新实验名，
   不要复用 `fixed-4ops`）。
3. 新回归仍用 `scripts/run_kernel_agent.sh` 的四个算子、30 步、并发 = 算子数；报告：
   每算子 V0/每次提交（相对前版与相对 seed 的加速比）、门槛判定、早停轮次与原因、
   每步耗时（GPU 侧 vs LLM 侧）、任何 fallback/LLM 故障。
4. 实验与耗时命令一律后台跑，读日志确认进度；不要阻塞会话。

## 4. DeepSeek 回复格式（写进 `deepseek-do.md`）

对每一项给出：`接受 / 拒绝 / 需要澄清` + 理由 + 计划改动面 + 预计风险；
若有更优方案，直接给出并说明与要求的差异。实现后追加：commit hash、测试数量、
验收证据（文件路径或命令输出摘要）、与要求的偏差。

---

# 第 2 轮复核（Fable 审阅 deepseek 30 个提交后）

- 复核对像：`833b47e..f71dc07`（31 个提交，其中 `43a8186` 是我的文档提交），
  259 个单测通过；源码 diff 约 1269 行（18 个文件），知识库改动 122 个文件。
- 运行证据（`round1-4ops`）：003 V1 1.7828 ms（6.73x vs seed，第 5 步早停）；
  021 无提交（第 5 步早停，DRAM 饱和）；089 V1 0.9923 ms（6.89x，第 5 步早停）；
  050 提交 6 个版本，最好 0.151552 ms（6.88x），第 8/9/10 步早停询问均被模型拒绝且理由合理。
  四个算子的版本记录 `verified=true`，无 fallback 行、无 LLM 故障；`fixed-4ops` 为对照。
- 知识库：代码围栏内 0 处 vendor 调用；playbook 5 个、组合文档 35 个、引用 45 处，
  未引用文档为 0、组合成员缺失为 0；family 映射对 021/050/089/003 分别
  elementwise/conv/scan/无，符合预期。

以下为仍需修正的地方。

### R2-1（P1）真空探针失败时 `verified` 不能记 true

- 位置：`src/agents/agent.py::initialize`、`_probe_vacuous_verification`。
- 现状：探针抛异常时只打 warning，`self.vacuous` 保持 False，V0 与所有提交都记
  `verified=true`；但此时“校验是否有牙齿”是未知，不是 true。
- 要求：把版本记录的 verified 改成三态（`true/false/unknown`），探针失败记 unknown；
  或至少记 false 并在日志说明。`log_step` 的 e2e 行同理。
- 验收：mock 探针抛异常 → `versions.jsonl` 的 V0 `verified` 为 `unknown`（或 false），
  且 `UNVERIFIED.txt` 不写（那是真空而不是未知，文案要区分）。
- 测试：新增 1 个。

### R2-2（P1）无法解析的 LLM 回复仍是静默回退

- 位置：`src/agents/selection.py::diagnose`（`match_name` 失败 → `names[0]`）、
  `choose_technique`（`selected` 未知 → 确定性 fallback）；`src/agents/llm.py::parse_field`。
- 现状：`fallback` 只在调用抛异常时设置；模型答了但字段缺失/名字对不上时，
  `fallback` 仍为空，step 行没有 `fallback:` 标记。`parse_field` 要求行首就是
  `FIELD:`，所以 `- SELECTED_BOTTLENECK: ...`、`**SELECTED_BOTTLENECK**: ...` 都会静默失败。
- 要求：
  1. 字段缺失或名字不匹配时同样设置 `fallback="unparsed answer"`，并在 `error_events`
     记录原始回复片段（≤ 500 字符）。
  2. `parse_field` 容忍行首的 `-`、`*`、`1.`、`**`、反引号和空格（只在解析层做，不改 prompt）。
- 验收：用一个回复 “- SELECTED_BOTTLENECK: memory_bandwidth_saturated” 的假 chat，
  诊断应选中该瓶颈且 `fallback` 为空；用完全缺字段的回复，step 行出现 fallback 标记。
- 测试：新增 2 个。

### R2-3（P2）方向阶段的 LLM 故障被标成编译错误

- 位置：`src/agents/agent.py` 的 direction 异常分支。
- 现状：`error_type=classify_error(exc)` 对 `NoResponseError` 返回
  “COMPILATION ERROR (the candidate failed to compile)”；`repair_stop_text(exc)` 返回
  “no valid candidate (the repair reply was empty)”，把诊断阶段说成修复阶段。
  （两处已用 `NoResponseError` 实测确认。）
- 要求：给方向阶段单独的错误类型与停止文案（例如 “LLM direction request failed”
  与 “no direction chosen: the LLM answer was empty/unparsed”）；改 `repair_stop_text`
  支持 phase="direction"，不要复用 repair 的措辞。
- 验收：构造 NoResponseError，跑一步，`error_events.jsonl` 的 `error_type` 不再出现
  COMPILATION ERROR，step 行提到的是“方向/诊断”而不是“repair”。
- 测试：新增 1 个。

### R2-4（P2）真空提交写了两条测量行

- 位置：`src/agents/agent.py` 提交分支。
- 现状：正常提交行（verified=false）之外，又写一条带 `e2e_ms` 的 WARNING 行；按测量行
  统计会把一个提交算成两次。
- 要求：把警告并入提交行的 message，或警告行的 `e2e_ms=None`。
- 验收：mock 真空算子提交一次，`optimization_log.jsonl` 中该 step 只有一条带 e2e 的行。
- 测试：新增 1 个。

### R2-5（P2）`STEP_LLM_BUDGET_S` 的语义与初始化的超时

- 位置：`src/config/config.py`、`src/agents/agent.py::run`、`initialize`。
- 现状：config 注释说“一次优化步内所有 LLM 调用的墙钟预算”，但 agent 在步开始就起表，
  NCU/编译时间也计入（agent 注释也这么说）；两处文档矛盾。`initialize()` 完全没有预算，
  网关挂死时种子校验仍可能耗数小时。
- 要求：二选一并写清：要么改名为 step 墙钟预算并在 config 注释里写明含 GPU 时间；
  要么从第一次 LLM 调用才开始计时。另给 `initialize()` 一个上限（建议 2× step 预算），
  超时按初始化失败处理并写明原因。
- 验收：单测覆盖“GPU 先耗时、LLM 剩余时间变少”和“initialize 超时”两条路径。
- 测试：新增 2 个。

### R2-6（P2）知识库的 “Upstream reference” 约定

- 位置：`knowledge_base/strategies/*.md`、`knowledge_base/combinations/*.md`（25 个文档）、
  `src/agents/knowledge.py::_needs_code_example`。
- 现状：`Code Example` 被换成 CUTLASS 链接，并写了 “The project's verified workers are
  sm_86 (A40)”；`_needs_code_example` 靠字符串 “upstream reference” 决定不注入，但没有校验
  保证这个约定，换一种写法就会把外链注入生成 prompt（模型无法访问，且属 vendor 材料）。
- 要求：
  1. 把“Code Example 要么是本地 ```cuda 块、要么以 `Upstream reference:` 开头”变成
     `_load_strategies/_load_combinations` 的加载期校验，违反即 `KnowledgeError`。
  2. 删除文档里的部署专属断言（“verified workers are sm_86 (A40)”），改成中性说法：
     本部署目标为 sm_86；其它架构按 arch_compatible 过滤。
  3. 检查注入区（Principle / Implementation Notes / Runtime Pitfalls）不含 http 链接。
- 验收：加载期校验测试；对全部文档跑一次 `KnowledgeBase.load()`；grep 注入区无 http。
- 测试：新增 2 个。

### R2-7（P3）早停可能在提交后过快触发（需要数据再定）

- 位置：`src/agents/agent.py` 的早停调度。
- 现状：round1 中 3/4 算子在第 5 步早停。003 在第 1 步就提交了 6.73x 的 V1，随后按
  `EARLY_STOP_DROUGHT=4` 在第 5 步询问并停止；021/089 是饱和停止（无提交），合理。
  待定问题不是“提交后立刻停”，而是“一次 6.7x 的大改动后只再试了 4 个方向就停”
  是否值得多留几步探索。
- 要求：先不改行为。统计 `fixed-4ops` 与 `round1-4ops` 里“提交后第几步停止、停止前
  最后一次提交的增益”，写入 `deepseek-do.md`。若确认提交后 1 步内经常停止，再加
  `EARLY_STOP_MIN_SINCE_COMMIT`（默认 2）并测试。
- 验收：数据表 + 结论；有结论后再改代码。

### R2-8（P3）H100 / H800 的来源一致性

- 位置：`src/agents/prompts.py::render_strong_signatures`、`knowledge_base/strategies/*.md`。
- 现状：强签名块改成 “historical company experiments on H100/sm_90a”
  （提交 a5aad56 称“用户澄清”），但 10+ 篇策略文档仍提 H800；知识库同时有 h800/h100 两份
  GPU 文档。历史统计到底来自哪台机器需要一致。
- 要求：在 `docs/open_issues.md` 记下来源（H100 还是 H800、哪批实验），并把策略文档里的
  说法统一；若无法确认，prompt 用中性表述（“historical company experiments on sm_90a”）。
- 验收：grep 全文只剩一种说法或明确区分来源。

### 已确认无需处理

- `scripts/run_kernel_agent.sh` 已无错误注释，CONCURRENCY=4；device 追踪已整体撤销。
- 二进制清理、提交后只剖析一次、`tried_on_version` 时机、`--overwrite` 保护、
  playbook 加载与计数校验均已实现并有测试。
- 驱动加固（poison 输出）仍等用户批准，保持只出方案。

### R2-9（待确认）同套加固没有覆盖多 shape 的 level1/

- 现状：`level1-oneshape/` 100/100 个 driver 已有 `kb_poison` + 尖峰用例 + 哨兵检查
  （kernel-cuda-init `50a1a72`），但 `level1/` 100 个 driver 中 0 个有 `kb_poison`。
- 我实测（当前 one-shape 驱动）：四个种子全部通过；021 的“只写前一半”内核 0/4 失败；
  037 的“抽样 1/16 再 ×16”内核 4/7 失败（尖峰用例抓到）。加固对已知作弊有效。
- 要求：把同样的两处改动（poison 输出、reduction-like 算子加尖峰）应用到 `level1/`，
  或明确写下“level1/ 不在本轮范围”的理由。改动仍在 kernel-cuda-init，需用户确认。
- 验收：level1 100 个种子回归通过；两个作弊内核在 level1 上也被拒绝。
