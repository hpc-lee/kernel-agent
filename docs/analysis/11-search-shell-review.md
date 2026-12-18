# 搜索壳重构方案（docs/analysis/10）只读评审报告

> 评审对象：`docs/analysis/10-search-shell-refactor-formal.md`  
> 代码基线：`main` @ `d4a9a39`；本次仅阅读，未修改代码、未提交。  
> 当前测试基线：`python3 -m unittest discover -s tests` 为 **524** 个测试，全部通过。

---

## 1. 方案合理性判断

### 1.1 总体判断

方案方向是正确的：当前实现的事实上是“单链贪心 + 版本提交”，遇到局部最优只能沿同一条链继续尝试；引入节点/种群、未提交但高潜力候选归档、按节点决策和停滞退出，是解决 001 类 smem plateau、002 类策略方向失败不进入后续轮次等问题的主要方向。分阶段（先测方差、再做无损节点基建、再上规则选择器、再上大动作/K 采样、最后 UCB）也合理，没有一上来就改搜索策略。

但方案目前有几个明显缺口：

1. **“阶段 1 行为不变”并不天然成立**：当前代码中 `_keep_backup`、`_step_base`、`CANDIDATE_PROFILE`、`_decision_phase` 的删除二进制时机、`RunState` 严格状态校验等，都会与阶段 1 方案发生耦合。阶段 1 必须采用“旁路新增、默认不改选择路径”的设计，不能直接修改现有 backup 语义。
2. **阶段 2/3/4 的关键前提还没有定义清楚**：例如“更高 headroom 的慢节点”如何量化、plateau 计数与现有 `stale_rounds` 是否分离、K 采样的高层 LLM 接口尚未打通、graded reward 的具体定义缺失。
3. **验收标准目前大多不可直接测量**：`>11.6x`、`显著`、`1.68x→<1.3x`、anytime curve 等缺少重复次数、硬件/模型配置、统计量、失败样本处理方式等定义。
4. 文档中部分对当前代码的引用已落后于 HEAD，详见第 3 节。

### 1.2 分阶段可行性、依赖和风险

| 阶段 | 主要内容 | 难度/风险 | 主要依赖 | 判断 |
|---|---|---|---|---|
| 阶段 0 | 离线方差测量：5–10 算子 × 8 次生成，估计 p→K、结构 hash | 低代码量，低实现风险；但**需要真实采样数据和明确指标** | 固定模型、硬件、配置、采样协议 | 应先做；是噪声地板和双跑验收的基础 |
| 阶段 1 | 节点化基建、行为不变：node/parent/action/node_stats、持久化、最佳/当前分离、archive 数据 | 代码量中等；**隐藏行为耦合风险最高** | `agent.py`、`artifacts.py`、`resume.py`、`selection.py` | 可做，但必须拆成“纯新增/旁路记录”，不能改 `_keep_backup` 语义 |
| 阶段 2 | 规则选择器 MEAKO：CONTINUE 允许选慢但高 headroom 节点；FALLBACK plateau→best/seed 重启；stale/tried 按节点分桶 | 中高风险；需要节点 stats、headroom 定义、plateau 计数器 | 阶段 1 完整节点状态；阶段 0 噪声地板 | 有一定基础后可行，但必须先定义 headroom 和 plateau，且不能复用现有 `stale_rounds` 直接替代 |
| 阶段 3 | 大动作（无 base code）prompt + 每决策 K 采样 | 高风险、改动面大；需要补 LLM n=K 高层接口、无 base prompt、K 次验证/记账、family mismatch 判定 | 阶段 2 选择器；`llm.py`/`prompts.py`/`selection.py` 扩展 | 应先做 K=1 的无 base 大动作，再考虑 K>1；不能假设当前已有完整 n=K 管道 |
| 阶段 4 | graded reward + UCB + 2–3 活跃节点 + 探索/利用配比 | 最高风险，强数据/调参依赖；需要区分测量噪声、避免 reward hacking | 阶段 2/3 运行数据、阶段 0 噪声测量、离线 replay 或多随机种子实验 | 应最后做，先用离线 replay 验证收益，再上线上预算实验 |

### 1.3 阶段 1 隐藏行为变化 / 回归风险

文档称阶段 1“节点化基建、行为不变”，但按文档字面直接改会产生以下风险：

1. **直接把 archive 塞进 `_keep_backup` 会改变 backup 及后续 base 选择行为**
   - `agent.py:647–684` `_keep_backup`：
     - 先检查 `not BACKUP_BASE` 直接返回；`config.py` 默认 `BACKUP_BASE=false`，因此默认情况下根本不产生 backup。
     - 要求 `validation.e2e_ms <= current_e2e / BACKUP_MIN_SHARE`（默认 `0.9`，即至少有约 0.9x 速度）；要求至少有一个相对当前 incumbent 的新 source feature。
     - 写入 `attempts/`，受 `BACKUP_LIMIT=2` 限制。
   - 如果按文档“改动 `_keep_backup`：机制落地但未过门强行保留，不限 `BACKUP_MIN_SHARE`”，则当 `BACKUP_BASE=true` 时，`_step_base`（`agent.py:595–646`）可能把该候选选作后续 base，`_prune_backups`（`agent.py:685–718`）也可能把它保留/裁剪，结果会改变后续 prompt 和候选，违反“行为不变”。
   - **建议：archive 完全独立于 backups**，新增 archive 写入路径；`_keep_backup`、`_step_base`、`_prune_backups` 保持原样。

2. **`CANDIDATE_PROFILE=false` 时机制观测数据不存在**
   - `config.py` 默认 `CANDIDATE_PROFILE=false`。
   - `_candidate_phase` 只有 `getattr(config, "CANDIDATE_PROFILE", False)` 为真时才调用 `selection.observe_candidate`（`agent.py:2716–2765`），否则返回的 `record` 为 `None`。
   - 若 archive 依据 `mechanism_present`、`source_review`、`delivered` 入档，但默认不开启 profile，则默认运行时没有任何审计记录。
   - 直接打开 `CANDIDATE_PROFILE` 会显著增加候选 NCU profiling 和潜在 LLM source review，改变耗时、故障概率和调用次数；不等价于“行为不变”。
   - **建议：新增独立的轻量机制检测入口**（在候选二进制存在时调用 `mechanism.detect` / `presence_from_specs`，或新增 archive 专用开关），不要为了 archive 全局打开完整 `CANDIDATE_PROFILE`。

3. **候选二进制在 decision 早期就被删除**
   - `agent.py:2834` 的 `_decision_phase` 一开始就 `unlink` validation 二进制。
   - 如果阶段 1 想在 decision 阶段根据 SASS 检测机制，二进制已经不存在；只能：
     - 在 candidate 阶段保存 record / 检测结果；或
     - 在 `unlink` 之前增加轻量检测（并明确是否增加进程调用开销）。
   - 这与“完全无行为影响”的要求冲突，必须明确放在哪个阶段、是否受新开关控制。

4. **`versions.jsonl` 加字段的默认兼容问题**
   - `artifacts.log_version`（`artifacts.py:199–232`）和 `commit_version`（`artifacts.py:275–300`）当前固定字段；新增可选字段必须保证旧读取者、旧测试、`update_version_profile`（`artifacts.py:234–273`，重写保留额外 key）和 `summarize_experiment.py:152–154` 正常工作。
   - 不应把 archive 候选写入 `versions.jsonl`，否则 `_best_committed` 的 min 逻辑、`summarize_experiment` 的 best_ms、`profile_best` 的版本路径语义都会变化。

5. **`RunState` schema 严格，旧 checkpoint 兼容需要明确实现方式**
   - `resume.py:31–64` `RunState` 当前 `SCHEMA=1`，`load_state` 对要求字段和可选项是显式清单；`stale_bottlenecks` 目前并非 optional。
   - 直接 bump schema 会把旧 checkpoint 拒之门外；建议保持 schema=1 兼容，或显式接受 schema 1/2，并在 `_restore` 中为无 `nodes` 的旧状态合成单链节点。

6. **单步引擎契约敏感点**
   - `run()`（`agent.py:1916–1961`）的 `while True` 负责 LLM 服务故障重试不消耗步数；`_run_one_step`（1962–2105）负责方向/候选/决策三段与测量缓存；`_decision_phase`（2815–3119）负责 commit/backup/continuation/保存。
   - 任何节点选择逻辑都不能破坏：LLM 故障重试同一步、parse-error 消费一步的既有行为、commit 审计、continuation 触发条件（正确但 `speedup <= commit_gate`）、step 日志每步一行。
   - 阶段 1 最好只在这些路径上“旁路记录 node_id/parent/action”，不改返回值和状态转移。

### 1.4 各阶段关键可行性问题

**阶段 2：MEAKO monitor**

- `CONTINUE` 允许选择“更慢但更高 headroom 的节点”是核心价值，但当前 `Measurement`（`selection.py:188–207`）主要提供 e2e、NCU summary、SASS features/opcode_counts；`attribution.stop_reason`（`attribution.py:285–367`）只基于 SOL 饱和度和 kernel share 判断 stop/headroom。**目前没有现成的“节点 headroom score”**，需要定义：例如机制/feature 覆盖缺口、SOL/binding 指标、策略族缺失、历史未提交但 `mechanism_present` 的候选等。
- 文档的 plateau 条件“连续 10 步无 commit + 窗口最佳提升 <1.5% 噪声地板”与当前 `stale_rounds` 不是同一个量：
  - `stale_rounds` / `stale_round_diagnoses` 由 `_count_stale_round` 维护，只有在某 bottleneck 的 uncommitted 达到 `MAX_ATTEMPTS_PER_BOTTLENECK=4` 或空菜单时才计数；它统计的是“不同 stale 诊断数量”，不是连续无 commit 步数；commit 后由 `_reset_stale_rounds` 清零。
  - 它还被 `_direction_phase:2131–2161` 的 `STOP_AT_REFERENCE_PARITY` 检查使用（见第 3 节）。阶段 2 若直接改其语义，会改变 parity stop 行为。
  - **建议新增独立 `PlatState/PlateauState`**，不要覆盖 `StaleRoundsState`；1.5% 噪声地板必须来自阶段 0 实测，而非拍脑袋常数。
- FALLBACK 到 best B* 或 seed 重启时，要明确：
  - `current` 节点切换到哪个 node；
  - `tried_on_version`、`version_attempts`、`stale_*`、`continuation.pending/rounds/analysis`、`diagnosis_cache`、`lessons`、`failure_notes` 如何按节点隔离/迁移；
  - `MAX_ATTEMPTS_PER_BOTTLENECK=4`、`MAX_CONTINUATION_STEPS=2` 是否仍然全局生效；
  - 重启是否消耗预算、是否允许重复访问同一节点并触发已耗尽策略绕过；
  - 是否影响 `STOP_AT_REFERENCE_PARITY` 和最终 best 报告。
- 节点化后 `_exhausted_entries` 按 node id 分桶是方向正确的，但必须在阶段 1 把所有相关日志先打上 node_id，否则阶段 2 的 `replay_history` 无法重建历史节点的 tried/stale 状态。

**阶段 3：大动作与 K 采样**

- 当前 `selection.generate`（`selection.py:1548–1624`）强迫传入 base `code`；`prompts.build_generation_prompt`（`prompts.py:1174`）会把 `_kernel_text(code)` 嵌入 prompt。**没有“无 base code”的 prompt/API 路径**，需要新增模板、harness/launcher contract 注入方式、代码抽取与 repair 流程。大动作不是简单传 `code=None`。
- “高计算密度但无 mma 的 family mismatch”触发条件当前没有直接指标：`Measurement` 有 SASS features/opcode_counts，可以检测 `mma`/`tcgen05` 等特征是否存在；但“compute density”需要从 NCU metrics 或额外 profile 推导，方案必须先定义数据来源和阈值。
- 文档说 `llm.py` 已有 `args["n"]`，但实际只有**低层**打通：
  - `llm.py:936` 的 `llm_request_openai` 发送 `"n": n_tasks`；
  - `llm_request_retry`（`llm.py:1069–1112`）接受 `n_tasks`；
  - `LLMResponse.generations` 是列表。
  - 但高层 `ChatModel.complete` 协议（`llm.py:82–90`）和 `OpenAIChatModel.complete`（`llm.py:412–500`）不接受 n，调用底层时未传 `n_tasks`，只消费 `generations[0]`；截断/空响应重试也是单输出逻辑；没有 n>1 测试，服务端 streaming `n>1` 行为未验证。
  - K 采样需要扩展协议或做 K 次顺序调用；还要定义 K 次生成如何计入步骤/预算、失败重试、格式修复、反作弊/正确性校验、指纹去重、多个有效候选谁参与决策、continuation/audit 如何记录。
- 验收 `p → 1-(1-p)^K` 假设各样本独立；同一 prompt/模型下 K 个样本可能相关，且格式失败、重复结构会降低有效 K。应实测 empirical yield，而非只套公式。

**阶段 4：graded reward + UCB**

- 当前 `attempts` 是 technique 级 `NameStats`，`attempts.jsonl` 只有单候选观测（且默认 `CANDIDATE_PROFILE=false` 时 observation 不足）；没有 per `(node, direction/strategy)` 的 visit/reward 统计结构。
- graded reward 需要明确：是相对父节点的 speedup、相对全局 best 的进展、机制是否 `mechanism_present`、是否解决某 bottleneck、还是组合值。不同定义会直接改变探索策略，并且容易被测量噪声/代理指标欺骗。
- UCB 需要处理未访问节点、archive 节点、重复访问、节点失效、速度单位归一化、奖励方差；20–30% explore / 70–80% exploit 在 200 步预算下样本很少，单次运行的统计显著性有限。
- 双跑几何差异 `<1.3x` 高度依赖阶段 0 测得的固有方差和重复次数；如果基线本身方差已接近或超过 1.3x，单靠 UCB 不可能稳定达标。应先用离线 replay 或多次 H100 实验确定下界。

### 1.5 验收可测量性缺口和需要的指标定义

当前文档中的验收项需要补充统一定义，否则无法自动判定，也无法跨实验比较：

1. **001 复跑与“TC 失败 / smem plateau”**
   - 固定配置：H100（不能混用 A40 开发数据）、官方 `deepseek-flash` 模型版本、200 步、目标算子 `001`、commit gate、参考实现 PyTorch eager (TF32)、初始种子、prompt/知识库版本、重复次数 `N≥3`。
   - 定义“TC 失败”：例如在验证正确的候选 SASS 中目标 `mma`/`tcgen05` 类 witness 不成立；要明确是检测特征缺失、opcode 计数为零，还是策略族的 `expected_mechanism` 未 `mechanism_present`。
   - 定义“plateau 步数”：从哪一步开始算、是否包含 `no_candidate`/failed/LLM fault/parse-error、是否以连续无 commit 或滑动窗口无相对提升计算；“94 步”必须以相同指标重算。
   - `>11.6x` 要说明是相对 seed 还是 PyTorch eager (TF32)，以及是单次、中位数、几何均值还是最小提升；建议报告每次运行值、中位数和区间，不能只凭一次随机运行下“显著超过”的结论。

2. **双跑几何差异 1.68x → <1.3x**
   - 建议明确为：对同一算子两次独立运行得到 `(x_i, y_i)`（用 best e2e 或等价 speedup），算子级比值 `r_i = max(x_i,y_i)/min(x_i,y_i)`；
     - 几何差异 `G = exp(mean_i(log r_i))`（即各项 `r_i` 的几何平均）；
     - 最大差异 `M = max_i r_i`。
   - 若将来多于两次运行，需规定使用所有 pair 的几何均值还是 max/min；还需规定跨算子聚合方式（几何平均还是算术平均）、0 值/无效 run 的处理。
   - `<1.3x` 必须同时报告绝对耗时/方差，否则低性能算子上的大比值会扭曲聚合。

3. **anytime curve**
   - 建议横轴 `step t=1..N`（预算步数），纵轴为截至第 `t` 步已提交/已验证的最佳 e2e 或相对 seed/PyTorch eager (TF32) speedup；也可另附 token/LLM 调用数或墙钟时间轴。
   - 必须定义失败步骤：LLM 服务故障不消耗步数但不产生新候选；parse-error 消费步骤；`no_candidate`/failed 保留前值；aggregate 用几何平均 speedup 或中位数，并给出重复运行分位数。
   - 如果比较不同搜索壳，要求相同最大步数、相同模型、相同初始 seed 和相同预算口径。

4. **阶段 0 的 p 与结构 hash**
   - 定义单次生成事件为“格式合法、编译/正确性验证通过、且满足目标机制/结构条件”的概率 `p`；
   - “结构 hash”必须约定规范化和特征：例如 SASS witness 组合、opcode 计数、代码 AST/关键模式归一化后的哈希，避免把同义改写误算成不同机制；
   - 明确采样数（文档 5–10 算子 × 8 代）、每算子/每策略细粒度 p、置信区间和 K 的有效产出率。

5. **阶段 2 的 plateau 和 082 parity**
   - plateau 需固定：连续多少步无 commit、窗口长度、1.5% noise floor 的测量方法、是否按节点跟踪、FALLBACK 后计数器是否清零；
   - 082 的“物理上限 stop at step 14”依赖 `STOP_AT_REFERENCE_PARITY` 配置和 SOL 证据，必须写明当前 `STOP_AT_REFERENCE_PARITY` 是否在 H100 实验中打开、参考耗时和非 kernel share；不能把当前默认关闭的行为当作默认基线。

6. **测试数量与回归验收**
   - 文档写“existing 520 tests pass”，实际为 **524**。阶段 1 验收应改为“现有 524 个测试 + 新增节点/兼容测试全部通过”，并明确是否需要新增 golden/旧 checkpoint fixture。
   - “行为不变”若指线上 LLM 复跑同一算子，受采样随机性和硬件噪声影响，无法作为严格等价证明；建议用 mock/replay LLM 的确定性单测验证决策路径、日志字段和状态转移完全一致，再用 001/002 A40 固定协议做冒烟回归。

---

## 2. 阶段 1 落地设计（只设计，不实施）

### 2.1 阶段 1 目标与硬不变量

**目标**：在不改变当前候选生成、选择、提交、backup、continuation、parity stop 决策的前提下，引入节点/种群数据模型，能够持久化并恢复节点及其父子关系、动作和统计，提供独立 archive 数据入口，并把“当前工作节点”和“全局最佳节点”分开记录。

**硬不变量**：

1. 阶段 1 不调用节点选择器；base 仍是当前提交链的最后版本（除非现有 `BACKUP_BASE` 逻辑原本就生效）。
2. `_keep_backup`、`_step_base`、`_prune_backups`、`_incumbent_path` 的行为和默认配置不变。
3. `_decision_phase` 的 commit gate、continuation 触发、stale/tried 重置逻辑不变。
4. 新字段全部可选、向后兼容；旧 checkpoint 仍可恢复。
5. archive 只写旁路文件和可选状态，不进入 `_step_base`、不改变 best、不改变最终选择结果（除非后续用户明确让 archive 参与 best/selection）。
6. 所有新增检测必须默认关闭或仅旁路记录，不额外触发 LLM/NCU 调用。

### 2.2 节点数据模型

建议新增纯数据模块，例如 `src/agents/population.py`（不依赖 `KernelAgent`，便于单测和 resume 复用），包含 `Node`、`NodeStats`、`Action` 的数据类和 JSON 编解码。

#### Node 标识与字段

```text
Node:
  node_id      str      # 唯一稳定 ID，见下方命名规则
  kind         str      # "committed" | "archive"
  parent       str|None # 生成该节点时使用的 base 节点 ID；V0 为 None
  action       dict     # 生成该节点时执行的动作，见下
  step         int      # 创建该节点时对应的实验步号
  e2e_ms       float|None
  code_path    str      # 相对 operator_dir 的路径，例如 "V1/init.cu" 或 "archive/A012.cu"
  code_sha256  str
  status       str      # "available" | "missing" | "committed" | "archived"
  stats        NodeStats
```

**node_id 命名规则**：

- **seed**：统一使用 `V0`。当前 `initialize`（`agent.py:978–1053`）已经将初始版本提交为 `V0`，不要再另造一个 `seed` ID；旧 backup 记录中的 `source="seed"` 等历史字段在读取时归一化为 `V0`。
- **已提交版本**：`V{version}`，与 `versions.jsonl` 的 `version` 一一对应，例如 `V0, V1, V2...`。
- **归档候选**：建议使用与版本号不冲突的 `A{step:03d}`；若未来一个 step 产生多个候选（阶段 3 K 采样），使用 `A{step:03d}-{seq}`（例如 `A012-0`、`A012-1`）。ID 一旦分配不再复用，恢复后从已有最大 seq/step 递增，避免重号。
- **backup 作为 base 时**：现有 `_step_base` 可能返回 backup 记录（其 ID 目前来自 attempt/source 字符串）。阶段 1 若 `BACKUP_BASE` 保持默认 false，可不触发；但数据模型必须允许将 backup 映射为一个 archive node ID（或明确的 `backup:{...}` 稳定 ID），否则未来 parent 会指向不存在的节点。建议在节点注册表中对 backup 记录分配稳定 node ID，并在 `parent` 中引用它。

**parent**：

- `V0.parent = None`。
- 任何由 `Vk` 生成并提交/归档的节点，`parent = Vk`。
- 若候选基于 backup 节点，`parent =` 该 backup 对应的节点 ID。
- 这保证支持未来“非连续父节点分支/重启”的搜索图，而不是隐含 `parent = V{k-1}`。

**action**：

- `V0`：`{"kind": "seed"}`。
- 当前单链小步：`{"kind": "small", "strategy": choice.name, "bottleneck": bottleneck, "step": step}`。
- 预留给阶段 2/3：`kind` 可扩展为 `"large"`、`"restart"` 等；不要把 `"commit"` 当作 action kind，提交状态由 `kind=committed/status` 表示。
- `strategy` 建议使用现有 technique/choice 名（与 `attempts.jsonl`、`optimization_log.jsonl` 对齐），便于阶段 4 按 `(node, strategy)` 聚合。

#### NodeStats 语义

`node_stats` 记录“从该节点出发的探索统计”，不是节点自身的静态测量值；节点自身的 e2e/代码路径在 `Node.e2e_ms` / `code_path`。建议结构：

```text
NodeStats:
  attempts           int   # 以该节点为 base 发起的候选尝试总数
  valid              int   # 正确性/编译验证通过的候选数
  commits            int   # 子节点被提交数
  archives           int   # 子节点进入 archive 数
  last_attempt_step  int|None
  last_commit_step   int|None
  best_child_speedup float|None   # 子节点相对该节点的最大 speedup（node_e2e / child_e2e）
  by_action: dict[str, ActionStats]  # key = strategy/action kind，供阶段 2/4 使用

ActionStats:
  attempts        int
  valid           int
  commits         int
  archives        int
  best_speedup    float|None
  reward_sum      float
  reward_count    int
```

说明：

- `speedup` 统一沿用项目当前语义：以父节点 e2e 为基准 `parent_e2e / candidate_e2e`，避免与 `speedup_vs_base` / `speedup_vs_incumbent` 方向混淆。
- 阶段 1 只更新 `attempts/valid/commits/archives/best_child_speedup` 等可确定字段；`reward_sum/reward_count` 可先保留为空或 0，阶段 4 再填。
- **权威可变的 `node_stats` 放在 `RunState.nodes` / 内存注册表中**；不要每次尝试都重写 `versions.jsonl`。`versions.jsonl` 中若加 `node_stats`，只写“写入该行时的快照/汇总”，离线分析用，不作为运行时恢复的唯一来源。

### 2.3 持久化结构：不能只扩展 `versions.jsonl`

结论：**必须同时有独立的 archive 存储结构**；`versions.jsonl` 扩展只服务已提交版本。

#### A. `versions.jsonl` 扩展

在 `artifacts.log_version`（`artifacts.py:199–232`）和 `commit_version`（`275–300`）增加可选参数并写入新增可选列：

```json
{
  "node_id": "V3",
  "parent": "V2",
  "action": {"kind": "small", "strategy": "...", "bottleneck": "..."},
  "node_stats": {"attempts": 0, "commits": 0, "...": "..."}
}
```

要求：

- 原有 13 个字段和顺序/类型不变，只增可选 key。
- `V0` 在 `initialize` 提交时写 `parent=null`、`action={"kind":"seed"}`。
- 旧读取者（`update_version_profile`、`summarize_experiment.py`、测试）不受影响；旧行缺少这些字段时读取端以默认值归一化。
- 不要把 archive 行混入 `versions.jsonl`。

#### B. 独立 `archive.jsonl` + 代码文件

不把未提交 archive 放进 `versions.jsonl`，原因：

1. `_best_committed`（`agent.py:368–391`）从 `versions.jsonl` 取 min `e2e_ms`；archive 若进入会改变 best 及最终输出。
2. `summarize_experiment.py:152–154` 直接 `min(versions e2e_ms)`，旧脚本会把 archive 当提交版本统计。
3. `version_count`、`V{n}/init.cu` 路径、`replay_history`、`update_version_profile` 都假设版本号单调提交。
4. archive 候选可能随后被提交或重复归档，需要独立生命周期字段。

建议目录/文件：

```text
archive.jsonl                 # append-only，每行一个 archive node 事件/快照
archive/
  A012.cu                     # 或 A012-0.cu；保存候选代码快照
  A012.diff                   # 可选，复用 diff 逻辑
```

`archive.jsonl` 每行至少包含：

```json
{
  "time": "...",
  "node_id": "A012",
  "parent": "V3",
  "action": {"kind": "small", "strategy": "...", "bottleneck": "..."},
  "step": 12,
  "e2e_ms": 1.23,
  "speedup_vs_base": 0.47,
  "speedup_vs_incumbent": 0.47,
  "code_path": "archive/A012.cu",
  "code_sha256": "...",
  "mechanism_present": true,
  "mechanism_delivered": false,
  "expected_mechanism": ["tcgen05_mma"],
  "features": {...},
  "source_review": {...},
  "validation": {"correct": true, "vacuous": false, "...": "..."},
  "profile_path": null,
  "created_at_step": 12
}
```

是否再建统一 `nodes.jsonl`：

- **阶段 1 不建议再引入第三个日志文件**。统一的节点清单保存在 `RunState.nodes`（包含 committed + archive 元数据）；已提交节点可从 `versions.jsonl` 重建，archive 节点从 `archive.jsonl` 重建/校验。
- 若未来阶段 2 需要节点事件流（创建/切换/统计更新），再考虑追加 `nodes.jsonl`；阶段 1 避免多份真相源不一致。
- 冲突处理：artifact 文件和日志作为持久化源，`state.json` 的 `nodes` 是恢复快照；恢复时应校验 `code_path`、`code_sha256`，缺失则标记 `missing`，不直接报错导致恢复失败。

#### C. `RunState` / `resume.py` 扩展

在 `resume.py:31–64` 的 `RunState` 增加可选字段：

```text
nodes        list[dict]   # NodeState 序列化结果；旧 checkpoint 允许缺失
best_node_id str|None     # 可选，缺失时从 versions 重建
best_e2e     float|None
current_node_id str|None  # 可选，缺失时默认 V{version_count-1}
```

具体兼容策略：

1. `load_state`（`resume.py:75–119`）：
   - 保持 `SCHEMA=1` 可读，或允许 `schema in {1,2}`；不因新增字段拒绝旧文件。
   - 将 `nodes`、`best_node_id`、`best_e2e`、`current_node_id` 加入 optional/setdefault 逻辑；旧文件中缺失时使用空列表/None。
   - 保留现有 `verify_identity` 的 7 项校验不变。
2. `_restore`（`agent.py:843–976`）：
   - 若 `state.nodes` 为空（旧 checkpoint）：合成单链 `V0..V{version_count-1}`：
     - `V0.parent=None`, `action={"kind":"seed"}`；
     - `Vi.parent=V{i-1}`，`action={"kind":"small","strategy":"unknown"}`（旧日志无法恢复原 strategy 时允许 unknown）；
     - `code_path=V{i}/init.cu`，`e2e_ms` 从 `versions.jsonl` 读取（若存在）。
   - 若 `best_node_id/best_e2e` 缺失：用现有 `_best_committed` 或 `versions.jsonl` 最小 e2e 重建。
   - 校验 `code_path` 存在和 sha（若记录了 sha）；缺失时记录但尽量保持旧恢复行为。
3. `replay_history`（`resume.py:132–316`）：
   - **阶段 1 不改变其现有重建逻辑**，避免 technique/bottleneck/tried/stale 行为变化。
   - 新增可选读取：若 `optimization_log.jsonl`/`attempts.jsonl` 已带 `node_id/parent`，可记录到节点统计；没有这些字段的旧日志直接忽略。
   - 阶段 1 应在 `optimization_log.jsonl` 的 step 行、`attempts.jsonl` 的 attempt 行增加可选 `node_id`/`parent`（仅附带字段，不改变核心字段），为阶段 2 replay 做准备。

**序列化原则**：`RunState.nodes` 只存路径/哈希/元数据，不存完整代码源码；避免 `state.json` 膨胀。archive 代码存独立 `.cu` 文件，读取时按路径加载。

### 2.4 archive 入档条件

文档提出“机制落地但未过门强制保留，不限 `BACKUP_MIN_SHARE`”。需要区分当前字段语义：

- `mechanism_present`：来自 `selection.py:922–936`，基于 `presence_from_specs`（代码是否包含机制，独立于 base）；无 witness/映射不足时可能为 `None`。**这是 archive 的主要判定字段。**
- `mechanism.delivered`：来自 `mechanism.detect_from_sass`，表示“相对 base 新增加/达成机制”；在候选没有机制或 **base 本来就有该机制** 时都可能为 false。用它做“机制落地”会把已在 base 中存在的机制候选误排掉。且 `attribution.classify` 在 `delivered is False` 时优先标成 `implementation_weak`，不能仅看 status。
- `source_review.verdict == "IMPLEMENTED"`：在需要 LLM 源码审查且 `delivered is None` 等情况下可作补充证据；但默认 `CANDIDATE_PROFILE=false` 时不产生。
- `base_features/base_opcode_counts`：`_run_one_step:2051–2060` 仅在 `step_base["backup"] is None and measurement.features_ok` 时提供；backup 作为 base 时可能缺失，导致 `delivered`/基于 base 的 presence None。

建议阶段 1 archive 接纳规则（可配置）：

1. **正确性硬门槛**：候选必须已通过 validation（编译/数值校验），且 `vacuous` 为 false；反作弊/违反限制的候选不得入档（沿用现有 validation/guard 结果）。
2. **机制条件**（满足其一）：
   - `mechanism_present is True`（由 lightweight SASS presence 检测或完整 observation record 得到）；
   - `source_review` 存在且 verdict 为 IMPLEMENTED（针对未映射/无 witness 的机制，作为可选扩展）；
   - 暂不建议仅凭 `delivered is True` 入档；`delivered` 可作为附加字段记录，不作为唯一准入条件。
3. **不设速度硬下限**：按文档保留 `BACKUP_MIN_SHARE` 无关的归档策略，允许 0.47x 这类“方向对了但实现慢”的候选入档以支撑后续重采样；但必须有**去重和容量控制**：
   - 按 `(code_sha256)` 和/或 mechanism 结构 hash 去重；
   - 同一 `(parent, strategy)` 或全局 archive 数量可设上限（例如 `SEARCH_ARCHIVE_MAX`，默认值由用户拍板；建议有限值避免 200 步无界增长）；
   - 同一机制指纹保留最快或最新元数据，代码可按内容寻址去重。
4. **非目标/未映射策略**：`expected_mechanism` 为空且无 `source_review` 时，档案无法判定机制落地；可在阶段 1 只记录“结构性 diff 记录”或直接不入 archive，避免把普通失败候选全部归档；需用户拍板。
5. 所有 archive 写入必须发生在 validation 之后、且不改变 `_decision_phase` 的返回值/commit/continuation 路径；不得影响 `self.backups`。

### 2.5 best 与 current 分离设计

当前事实：

- `_best_committed()` 定义在 `agent.py:368–391`；全仓库唯一调用点是 `run()` 中的最终输出现场 `agent.py:1951–1955`，通过 `best_file=folder/V{best_version}/init.cu` 输出。grep 未发现 tests/scripts 直接调用该方法。
- 实际优化中的工作节点来自 `ctx.current_code / ctx.current_e2e`（`_LoopContext`），提交时由 `_decision_phase` 更新（commit 分支约 2941–3033）；`_incumbent_path`（719–723）也直接取 `V{version_count-1}`。
- `summarize_experiment.py:152–154` 自己从 `versions.jsonl` 计算 `seed_ms` 和 `best_ms`，不依赖 agent 的 `_best_committed`。

阶段 1 最小改法：

1. 新增持久状态：
   - `current_node_id`（当前工作节点；单链阶段等于 `V{version_count-1}`，后续允许为 archive/其他节点）；
   - `best_node_id`、`best_e2e`（全局最佳；阶段 1 仍只在 committed 节点中更新，因为 archive 不参与最终选择）。
2. 初始化：`initialize` 提交 V0 并测量后设置 `current_node_id=V0`、`best_node_id=V0`、`best_e2e=initial/current_e2e`。
3. 提交时：在现有 commit 分支更新 `ctx.current_code/current_e2e` 之后，独立更新：
   - `current_node_id = new_version_node_id`；
   - 若 `candidate_e2e < best_e2e`，更新 `best_node_id/best_e2e`。
   - 不改变 `_best_committed` 的结果语义（单链下 gate>1，最新提交仍是最快，因此阶段 1 输出不变）。
4. `_snapshot` 写入上述字段；`_restore` 若无这些字段，回退 `_best_committed()`/当前版本推导。
5. `run()` 最终输出改为使用持久化 `best_node_id`/`best_e2e`，找不到或损坏时再 fallback `_best_committed()`；保留 `_best_committed` 作为兼容辅助函数和旧状态恢复路径。
6. 报告层：`summarize_experiment.py` 继续基于 committed versions 的 min；如未来需要显示 archive/节点最佳，应另加列，不要改变现有 `best_ms` 语义。

注意：

- 阶段 1 不应让 archive 候选成为 `best_node_id`，否则“全局最佳”可能包含未参与提交验证/未过 gate 的代码；用户若要求最终产物允许 archive，应单列用户决策（见第 5 节）。
- 若后续节点分支导致当前节点不是 `V{version_count-1}`，`_incumbent_path`、`_backfill_version_profile` 等仍使用 `version_count-1` 的方法必须阶段 2 改为显式 node 参数；阶段 1 暂不改。

### 2.6 当前单链状态方法清单与阶段 2 迁移工作量

按当前 `agent.py` 的 55 个方法统计：

- **窄口径（直接读写 current/version 单链状态，含 tried/stale/backups/continuation/cache 等）约 27/55 个方法**；
- **宽口径（再纳入按 version 打点的 NameStats streak_base、全局 attempted 统计等）约 33/55 个方法**。

文档所称“17/55”明显低估。窄口径涉及的方法按职责分组如下（含已知行号）：

| 类别 | 方法（位置） | 阶段 1 处理 | 阶段 2 迁移要求 |
|---|---|---|---|
| 初始化/当前路径/基础状态 | `__init__`（198–296）、`_current_code_path`（364–367）、`_incumbent_path`（719–723）、`initialize`（978–1053） | 保持单链语义，仅增加节点注册/初始 V0 | 改为显式 current_node，路径由节点 code_path 提供 |
| best/版本统计 | `_best_committed`（368–391） | 保留 fallback；新增持久 best | 多节点 best 统计；当前实现仅 final 调用一次 |
| 状态快照/恢复 | `_snapshot`（392–444）、`_restore`（843–976） | 新增可选 nodes/best/current 字段，兼容旧 checkpoint | schema v2，恢复节点图、每节点状态和 archive 引用 |
| base/backup | `_step_base`（595–646）、`_keep_backup`（647–684）、`_prune_backups`（685–718） | 完全不改行为；archive 独立旁路 | base 由选择器指定节点；backup/archive 归属节点；`parent` 映射 |
| 诊断/尝试缓存 | `_exhausted_entries`、`_cacheable_diagnosis`（1093–1113）、`_remember_diagnosis`、`_diagnosis_history`、`_failure_notes`、`_repair_failure_notes` | 记录附带 node_id，不改变缓存键语义 | 缓存/失败信息按 node 隔离或显式 `(node, strategy)` 键 |
| stale/plateau | `_count_stale_round`、`_reset_stale_rounds`、`_stale_bottlenecks` | 保持现有 stale 语义，不混入 plateau | 按节点维护；新增独立 PlateauState |
| continuation | `_maybe_schedule_continuation`（1202–1323）及 decision/continuation 调用点 | 不改触发条件，记录节点上下文 | per-node continuation pending/rounds/analysis；重启时清理规则 |
| profile/回填 | `_backfill_version_profile` | 不改 | 节点/版本路径统一，archive profile 可选 |
| 单步引擎/上下文 | `run`（1916–1961）、`_run_one_step`（1962–2105） | 在 ctx/step 日志附带 node_id，不切链 | ctx 增加 node_id；测量缓存按 code_hash 保留；base 从节点取 |
| 方向/选择 | `_direction_phase`（2106–2444）、`_choose_under` | 保持现有方向与 stale 过滤逻辑 | 选择器决定节点；`_exhausted_entries` 按 node bucket；parity stop 与 plateau 分离 |
| 候选生成/观测 | `_candidate_phase`（2492–2814） | 保持 `CANDIDATE_PROFILE` 逻辑；增加节点上下文和可选轻量机制记录 | prompt/context/continuation 来自所选节点；K 采样扩展 |
| 决策/提交 | `_decision_phase`（2815–3119） | 保持 commit/no_commit/backup/continuation 全部路径 | commit 作用于选中节点；更新 per-node stats；archive 与 best 更新；step 日志带 node |
| 全局 NameStats/streak | technique/bottleneck `NameStats.streak_base` 及 `_record_attempt` 等（宽口径多出的约 6 个方法） | 暂保持按 `version_count` 打点 | 改为 node_id 或明确全局/节点混合语义；`replay_history` 需能从日志重建 |

**阶段 2 迁移工作量判断**：不是“只改 `_exhausted_entries` 分桶”即可；至少需要修改 `_LoopContext`、base 选择、tried/stale/continuation 的键空间、`.backups`、NameStats streak 语义、commit/no_commit 日志字段、resume/replay、parity stop 与 plateau 的隔离，属于中等偏大改动。阶段 1 若把 `node_id/parent` 写进日志和状态，能显著降低阶段 2 的 replay 成本，这是阶段 1 最有价值的基建部分。

### 2.7 模块拆分、提交顺序、测试与配置开关

建议阶段 1 拆成以下独立提交，全部在 `main` 上工作，每个提交跑全量 unittest：

| 模块/提交 | 改动文件/内容 | 验收 |
|---|---|---|
| M1：节点纯数据模型 | 新增 `src/agents/population.py`（`Node`、`NodeStats`、`Action`、ID/序列化/兼容归一化），不动 agent | 新增单测：V0/V*/A* ID、parent/action、JSON roundtrip、旧记录缺字段归一化；现有 524 全过 |
| M2：artifact 扩展 | `artifacts.py`：`log_version`/`commit_version` 增加可选 `node_id,parent,action,node_stats`；新增独立 `append_archive_node`/archive 文件写入；`archive.jsonl` 与代码复制 | 单测：旧 golden 字段不变、旧读取器兼容、archive 行可写可读、`_best_committed`/`summarize` 不受 archive 影响 |
| M3：状态与 resume 兼容 | `resume.py`：`RunState` 增加可选 `nodes,best_node_id,best_e2e,current_node_id`；`load_state` 兼容缺字段；`agent._snapshot/_restore` 序列化/恢复合成旧单链；`replay_history` 保持原逻辑（仅可选读取 node_id） | 用旧 checkpoint fixture 测试可恢复；新状态 roundtrip；旧 `replay_history` 统计结果与当前一致 |
| M4：current/best 分离（纯记录） | `agent.py`：维护 `current_node_id`、`best_node_id/best_e2e`；提交时更新；`run()` 最终输出优先用持久 best，fallback `_best_committed`；暂不改变优化决策 | 单测：单链提交时 best 正确；`_best_committed` 兼容；最终日志路径正确；现有测试通过 |
| M5：被动节点日志接线 | `agent.py`：commit/step/attempt 日志带可选 `node_id,parent`；`RunState.nodes` 维护；不改变选择/备份/续做逻辑；archive flag 默认 false | 单测：mock 单步流程日志新增字段但不改提交结果；`CANDIDATE_PROFILE=false` 不产生额外调用；全量测试通过 |
| M6：archive 捕获（独立开关） | `agent.py`/`selection.py`：在 validation 之后、binary 删除前/独立检测点，按 `SEARCH_ARCHIVE` 开关执行轻量 `mechanism_present` 检测并写 `archive.jsonl` + 归档代码；不修改 `_keep_backup`/`_step_base`；默认关闭或按用户决定开启；新增测试 | 单测：机制存在且未过 gate 的慢候选入档；`delivered=false` 但 base 已有机制时不误判；重复代码去重；档案不改变 decision/backup/best；开关关闭时与基线完全一致 |

新增配置开关建议（具体名字可由用户拍板）：

```text
SEARCH_ARCHIVE_ENABLED       = false   # 阶段 1 默认旁路关闭，验收后再开
SEARCH_ARCHIVE_MAX           = ?       # 建议有限上限，0 需明确是否表示不限
SEARCH_ARCHIVE_DEDUP         = true
SEARCH_ARCHIVE_SOURCE_REVIEW = false   # 是否允许用 source_review 兜底，避免额外 LLM 调用
SEARCH_NODE_LOGGING          = true?   # 被动节点字段记录；若要求完全无日志差异可先 false
```

建议不要改动：

```text
BACKUP_BASE=false
BACKUP_LIMIT=2
BACKUP_MIN_SHARE=0.9
BACKUP_KEEP_SHARE=1.2
CANDIDATE_PROFILE=false
STOP_AT_REFERENCE_PARITY=false
RECOMPUTE_PROBE=true
```

验收“行为不变”的建议实现方式：

1. 全量 unittest 通过（现为 524 + 新增）；
2. 增加 mock/replay LLM + 固定测量结果的单步/多步回归，比较节点接入前后的 `optimization_log.jsonl` 核心字段、commit/no_commit 结果、`_step_base` 选择、continuation 触发、stale/tried 状态；
3. 真实 001/002 短步冒烟只作为环境正常性验证，不把 LLM 随机性误当行为回归。

---

## 3. 现有代码与方案不一致 / 风险清单

1. **测试数量引用不一致**
   - 文档写“现有 520 tests pass”，实际 `tests/` 当前为 **524** 个测试（新增了 LLM fault retry 相关测试等），并全部通过。阶段 1 验收应使用 524 口径并新增节点测试。

2. **`llm.py` 的 n=K 仅低层实现，高层未打通**
   - 文档 L75 暗示 K 采样可直接用 `args["n"]`。实际：
     - `llm_request_openai`（`llm.py:936`）发送 `"n": n_tasks`；
     - `llm_request_retry`（`llm.py:1069–1112`）接受 `n_tasks`；
     - 但 `ChatModel.complete`（`llm.py:82–90`）和 `OpenAIChatModel.complete`（`llm.py:412–500`）无 `n_tasks` 参数，调用低层时未传 n，只取 `generations[0]`；截断/空响应/格式重试也都是单输出逻辑，无 n>1 单测。
   - 阶段 3 需要新增高层多候选接口或 K 次调用编排，并验证网关 streaming 对 n>1 的支持；否则不能按文档计划直接落地。

3. **`STOP_AT_REFERENCE_PARITY` 语义与文档假设**
   - 默认 `config.py` 中 `STOP_AT_REFERENCE_PARITY=false`。
   - 开启时，`_direction_phase`（`agent.py:2131–2161`）调用 `selection.attribution.stop_reason(..., stale_rounds=self.stale.count, kernel_share=...)`。
   - `attribution.stop_reason`（`attribution.py:285–367`）要求：`current_e2e>0`；有 kernel_share 时需 ≥0.5；SOL saturation ≥90（binding saturation）且 headroom ≤1.15；有 reference 时 `current_e2e <= reference_ms`；`stale_rounds >= STALE_ROUNDS_LIMIT=3` 等。
   - `self.stale.count` 不是“连续 10 步无 commit”的 plateau：它由 `_count_stale_round` 在 bottleneck uncommitted 达到 `MAX_ATTEMPTS_PER_BOTTLENECK=4` 或空菜单时按不同诊断累计，commit 时清零。
   - 因此文档“082 stable physical-ceiling stop at step14”只有在开启该开关并满足 SOL/kernel share/reference/stale 条件时才成立；阶段 2 的 plateau 不得直接复用/改写该计数器，否则会改变 parity stop 语义。并且按既有口径，stop 必须保持 roofline/SOL 证据，不得放宽。

4. **`_keep_backup` / `BACKUP_*` 语义与阶段 1 的“强制保留”冲突**
   - `BACKUP_BASE` 默认 false，`_step_base` 在 false 或无 backups 时直接返回当前版本；`_keep_backup` 先因 `not BACKUP_BASE` 返回。
   - 即使开启，`_keep_backup` 要求速度 `validation.e2e_ms <= current_e2e / 0.9`、存在相对当前 incumbent 的新 source feature、最多 `BACKUP_LIMIT=2` 个；`_prune_backups` 在 commit 后还按 `BACKUP_KEEP_SHARE=1.2` 保留/裁剪。
   - 直接把 archive 塞进去会有双重问题：默认开关下不产生 archive；启用后又会改变 backup 列表从而改变 `_step_base` 的 base 选择和后续行为。应当新建独立 archive 记录，不动 backups。

5. **`CANDIDATE_PROFILE` 默认关闭导致机制观测缺失**
   - `agent.py:2716–2765` 只有开关为 true 才调用 `selection.observe_candidate`；否则 `record=None`，commit audit 也基本无观测。
   - archive 不能假设 `mechanism_present`/`source_review` 一定存在；阶段 1 若需要机制信息，必须单独做轻量检测，且默认不能为了 archive 改变调用成本。

6. **`mechanism_present` vs `mechanism.delivered` 容易误用**
   - `selection.py:922–936` 的 `mechanism_present` 使用 `presence_from_specs`，是代码中是否存在机制的 base-independent 判断；无 witness/映射时可能为 None。
   - `mechanism.delivered` 基于 `detect_from_sass` 相对 base 的新增/交付判断；当候选缺少机制或 base 本身已有机制时都可为 false。`attribution.classify`（`selection.py:156–216`）还会在 `delivered is False` 时先标 `implementation_weak`。
   - 因此 archive 准入应记录两者，但主判据用 `mechanism_present`（或 source review），不能用 `delivered` 或 attribution status 代替。

7. **backup 作为 base 时 base_features/opcode_counts 缺失**
   - `_run_one_step:2051–2060` 仅在 `step_base["backup"] is None and measurement.features_ok` 时带 base features/opcode counts；否则 delivery/presence 的基数证据不完整。阶段 2 若让 backup/archive 参与多个节点，需补充重新测量或明确缺失语义。

8. **候选二进制删除时机与 archive/观测时序**
   - `_decision_phase` 开头 `agent.py:2834` 就 unlink validation 二进制；archive 如果在 decision 阶段做 SASS 检测，必须在此之前（candidate 阶段）保存机制检测结果或延迟删除/先检测。该选择会影响额外开销和失败路径，必须在设计中明确。

9. **`versions.jsonl` / 报告脚本只认识 committed versions**
   - `_best_committed` 只在 `run()` 最终输出调用一次（`agent.py:1951–1955`）；`summarize_experiment.py:152–154` 独立取 versions min。若 archive 混入 versions 或改变 `_best_committed` 语义，会无意污染 best_ms、最终路径和报告。必须保持 archive 旁路。
   - `profile_best.py`/报告中的 best version 路径 предполагается `V{n}/init.cu`；未来若 best 可为 archive 节点，需要同步扩展输出与脚本，阶段 1 不应默认如此。

10. **`RunState` 严格字段和旧 checkpoint 风险**
    - `resume.py:31–64` 的 `RunState` 字段固定、`load_state` 对 optional 字段显式处理；新增 `nodes` 等必须加入可选集合和 setdefault，并验证旧 checkpoint（无 nodes、无 best 字段）恢复；否则 resume 直接失败。
    - `replay_history`（`resume.py:132–316`）当前依据 `optimization_log.jsonl` 和 `versions.jsonl` 重建 tried/stale/stat；阶段 1 若不把 node_id 写入日志，阶段 2 无法准确恢复按节点状态，需在阶段 1 提前加字段（可选、向后兼容）。

11. **阶段 2/3/4 的未定义量与代码缺口**
    - 阶段 2：缺少“headroom”量化、独立 plateau 状态、per-node `tried/stale/continuation/lessons/backups`；`stale` 与 parity stop 共享计数器；文档“ForgeKernel detect_plateau”不是当前代码已有函数，需要新实现。
    - 阶段 3：`selection.generate` 强制 base code（`selection.py:1548–1624`）；`prompts.build_generation_prompt` 嵌入 `_kernel_text(code)`（`prompts.py:1174`）；无 base template/harness 注入方式；“compute density 高且无 mma”的指标来源未定义；K 样本的成本/步数/并发/去重/验证策略未定义。
    - 阶段 4：`attempts.jsonl` / `NameStats` 无 per `(node, direction)` 数据；graded reward 公式和 UCB 参数未定义；默认 observation 关闭；验收双跑差异依赖阶段 0 噪声测量，不能直接作为实现完成标准。

12. **单步引擎契约风险**
    - 需保护 `run()` 的 LLM 服务故障重试不耗步（`while True` + `_run_one_step`）、parse-error 消耗一步并走原路径、方向/候选/决策异常处理和 `_save_state(step_count+1)` 时机。
    - 新增 node/archive 写入不应在异常路径留下半写状态或让 `_run_one_step` 返回值改变；archive 失败不应导致候选决策失败（建议旁路异常隔离/记录 warning）。
    - `_measurement_cache` 以 sha256(current_code)+`:kernel` 为键，节点化后切换代码应继续按 code hash 命中，不能按 node_id 错误缓存；同时该缓存不持久化，跨 resume/多节点重复测量需评估成本。
    - `_decision_phase` 当前返回值未使用，改动时不要误把新返回值接入 `_run_one_step` 或改变 retry 控制流。

13. **验收实验与统计风险**
    - 文档“001 final significantly >11.6x”“dual-run geometric diff 1.68x→<1.3x”“plateau steps<94”“family jump p→1-(1-p)^K”均缺少统计定义和重复次数；单次 LLM 采样/GPU 噪声不能证明改进。建议将阶段 0 产出（噪声地板、p、结构 hash、基线分布）作为阶段 2–4 验收前置条件，并规定 H100 上重复次数、模型版本与失败步处理。

---

## 4. 建议先做的第 1 个模块

**建议第 1 个模块只做“节点数据模型 + 向后兼容持久化契约”，即上面的 M1–M3 中的纯数据/日志/状态层；不要先改 archive 捕获或 `_keep_backup`。**

具体最小范围：

1. 新增 `src/agents/population.py`：
   - `Node`/`NodeStats`/`Action` 数据类；
   - `V0/V* / A*` ID 规则、校验、JSON 编解码、旧记录归一化。
2. 扩展持久化接口（不接线选择逻辑）：
   - `artifacts.py`：`log_version`/`commit_version` 增加可选 `node_id/parent/action/node_stats`；新增独立 `archive.jsonl` 写入与 archive 代码保存接口（可先只有测试，不影响现有流程）。
   - `resume.py`：`RunState` 增加可选 `nodes/best_node_id/best_e2e/current_node_id`，`load_state` 兼容旧 checkpoint；`_restore` 为旧单链生成合成节点。
3. 先不修改 `agent.py` 的 `_keep_backup`、`_step_base`、`_decision_phase` 决策逻辑；最多增加内部 node 注册的 helper 和日志透传接口。
4. 验收：现有 524 测试全部通过；新增节点模型、旧 checkpoint 恢复、artifact 向后兼容测试通过；**不依赖真实 LLM/GPU**，确保第一个提交即可稳定合并。

后续再独立做 M4（current/best 持久化）、M5（被动日志/节点注册接线）、M6（独立 archive 捕获开关），避免一次性把阶段 1 行为变化混在一起。

---

## 5. 需要用户拍板的开放问题

1. **archive 准入判据**
   - `mechanism_present == True` 作为主判据，是否允许 `source_review.verdict == IMPLEMENTED` 兜底未映射机制？
   - 是否严格要求非 vacuous、通过 cheating guard 和数值验证？
   - 是否明确**不设速度下限**（允许 0.47x 入档），还是设置极低速度保护阈值？
   - archive 去重键用什么：代码 sha256、机制特征组合、结构 hash 还是 `(parent, strategy, 核心 SASS 特征)`？
   - archive 数量上限、总磁盘上限、是否需要淘汰策略？
   - 未映射/无 witness、且无 source review 的候选是否入档，还是仅记录 metadata？

2. **启用观测的方式**
   - 是否允许为 archive 增加独立的轻量 SASS 检测（在二进制删除前），而保持 `CANDIDATE_PROFILE=false`？
   - 还是接受打开 `CANDIDATE_PROFILE`（额外 NCU profile 和潜在 source review LLM 调用）？两者成本/行为影响需要明确选择。

3. **best / 当前 / 最终产物语义**
   - `best_node_id` 是否只从已提交 committed 节点中选？archive 节点是否绝不参与最终产物？
   - 最终报告是否必须同时展示 current、best committed、best archive 三种路径？
   - 若未来某 archive 候选快于当前提交链但未过 gate/未 commit，最终输出是否允许选择它？

4. **持久化 schema 与兼容策略**
   - `RunState` 保持 `SCHEMA=1` 加 optional 字段，还是升级到 `schema=2` 同时接受旧 checkpoint？
   - 旧 checkpoint 无 `nodes` 时合成 `V0..Vn-1` 且 action 标 `unknown` 是否可接受？
   - `versions.jsonl` 新增的 `node_id/parent/action/node_stats` 是否要求写入即不可变快照，还是允许 `update_version_profile` 式回写更新？
   - archive 代码文件是复制到 `archive/`，还是引用现有 `attempts/step...cu`（需决定生命周期和去重）？
   - 是否同意阶段 1 就在 `optimization_log.jsonl`/`attempts.jsonl` 加可选 `node_id/parent`，为阶段 2 replay 做准备？

5. **backup 与节点关系**
   - 是否确认阶段 1 **完全不修改** `BACKUP_BASE/BACKUP_LIMIT/BACKUP_MIN_SHARE/BACKUP_KEEP_SHARE` 与 `_keep_backup` 行为？
   - 未来 backup 是否升级为 archive 节点的一种；当前 backup 记录的 `source/id` 如何映射到 canonical node ID？

6. **阶段 2 定义**
   - “更慢但更高 headroom 的节点”用什么可计算指标？由 SASS mechanism/feature 缺口、NCU/SOL 指标还是策略族覆盖构造？
   - plateau 的“连续 10 步无 commit”是否包含 `no_candidate`、failed、parse-error、LLM fault 重试步？窗口长度和 1.5% 噪声地板的测量方法由谁/在阶段 0 哪个实验中确定？
   - plateau 是全局计数器还是 per-node/per-branch 计数器？FALLBACK 后重置哪些状态？
   - 是否确认新建独立 plateau 状态，不复用 `stale_rounds`，从而保持 `STOP_AT_REFERENCE_PARITY` 和 SOL 停止逻辑不变？
   - `MAX_ATTEMPTS_PER_BOTTLENECK=4`、`MAX_CONTINUATION_STEPS=2`、`MAX_ATTEMPTS_PER_VERSION=0` 在节点化后保持原有语义还是改为 per-node？

7. **阶段 3 接口与预算**
   - 是否接受先实现 K=1 的“大动作/无 base prompt”，K>1 另行设计？
   - K 采样是通过扩展高层 `ChatModel.complete` 一次性取 n 个结果，还是顺序调用 K 次？公司网关是否支持 streaming `n>1`？
   - K 个候选是否算 1 个决策步、预算如何计、是否全部观测/仅最快者进入 decision、异常候选如何重试？
   - “高计算密度但无 mma”的触发依据用什么数据源（SASS opcode、NCU metric、operator family 规则）？无 base code 时 harness/launcher 模板从哪里注入？

8. **阶段 4 与实验方式**
   - graded reward 的具体公式/归一化方式是什么？是否以相对父节点 speedup、机制落地、相对全局 best 进展或组合奖励计？
   - UCB 探索系数、奖励尺度、未访问节点初始化、活跃节点数和 20–30% 探索配比是固定配置还是自适应？
   - 是否先建立离线 replay/历史日志模拟，再决定是否投入 H100 多随机种子实验？
   - 双跑几何差异 1.68x→<1.3x 的正式公式、重复次数、算子集合、H100/模型版本和预算是否按本文建议固定？

9. **阶段 0 与验收基线**
   - 阶段 0 是否复用 001/002/057/082 历史运行，还是重新在 H100 上用固定模型运行？采样算子列表、5–10 算子的具体名单、每算子采样数、结构 hash 定义由谁确认？
   - 001 验收的 `11.6x` 基准是相对 seed 还是相对 PyTorch eager (TF32)？是否要求多次运行的中位数/置信区间，而不是单次？
   - 082 的 `STOP_AT_REFERENCE_PARITY` 在正式 H100 配置中是否开启？若开启，参考耗时和 SOL 证据如何固定并保持不放松？

---

**只读评审结束：未修改任何代码，未提交。**