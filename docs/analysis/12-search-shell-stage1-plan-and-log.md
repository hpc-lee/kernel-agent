# 搜索壳重构 · 阶段 1 技术方案与实施记录

> 状态：阶段 1 已完成（M1–M6 全部推送，577 测试 OK）；阶段 2 待开始
> 创建：2026-12-17；更新：2026-12-18；基线：`main @ 7765a77`，测试 **577** 个全过
> 关联：`10-search-shell-refactor-formal.md`（正式方案）、`11-search-shell-review.md`（只读评审）
> 维护约定：**每完成一个模块，在本文「§5 实施进度记录」追加一行**（日期、模块、commit、测试数、改动文件、备注），本文随实施持续更新。

---

## 1. 目标与范围

阶段 1 = **节点化基建（行为不变）**：

- 引入节点/种群数据模型与持久化（已提交版本 + 未提交高潜力候选 archive）；
- `current` 与 `best` 分离（`current_node_id` / `best_node_id` / `best_e2e`）；
- 状态、resume 与日志携带可选节点字段，兼容旧 checkpoint / 旧日志。

**明确不做（阶段 1 范围外）**：
- 不接入节点选择器（不改 base 选择逻辑；base 仍是当前提交链最后版本，除非原 `BACKUP_BASE` 逻辑本来就生效）；
- 不修改 `_keep_backup` / `_step_base` / `_prune_backups` / `_incumbent_path` 的现有语义；
- 不修改提交门（1.05×）、continuation 触发条件、stale/tried 重置、commit 审计、反作弊、fp32 契约、LLM 故障 retry/parse-error 语义；
- 不改 `CANDIDATE_PROFILE`、`STOP_AT_REFERENCE_PARITY` 等默认开关；
- 阶段 2~4（规则选择器、large-step/K 采样、UCB）不在本文范围，后续另开记录。

**硬不变量**：
1. 新 JSON 字段全部可选、向后兼容；旧 `state.json` / 旧 `versions.jsonl` / 旧 `optimization_log.jsonl` 必须仍可读。
2. 新逻辑默认关闭（archive 开关）或仅旁路记录（节点字段/日志）；默认配置下不改变每一步的决策结果。
3. archive 不进入 `_step_base`、不改变 best、不改变最终输出。
4. `state.json` 不保存整份 CUDA 代码，只保存路径/哈希/元数据。
5. 现有 524 测试 + 新增测试全过；每个模块独立提交。

---

## 2. 阶段 1 开始前的代码基线（关键事实）

- 唯一基座：`ctx.current_code / ctx.current_e2e`（`src/agents/agent.py`），提交时覆盖；`versions.jsonl` 为线性 append 日志。
- `_best_committed()`（`agent.py:368–391`）仅 `run()` 最终输出调用一次（约 1951 行），取 `versions.jsonl` 里 e2e 最小的版本。
- `versions.jsonl` 行当前字段：`time/step/version/bottleneck/technique/success/e2e_ms/kernel_ms/non_kernel_ms/profiled_step/message`。
- `RunState`（`resume.py:31–64`）`SCHEMA=1`，`load_state` 有显式 required/optional 清单；`stale_bottlenecks` 目前非 optional。
- `BACKUP_BASE=false` 默认关闭；`_keep_backup` 额外要求 `e2e <= current/0.9` 且出现新 source feature，上限 `BACKUP_LIMIT=2`；`_prune_backups` 按 `BACKUP_KEEP_SHARE=1.2` 裁剪。
- `CANDIDATE_PROFILE=false` 默认关闭，此时 `_candidate_phase` 不做 `observe_candidate`，`record=None`；archive 不能假设 `mechanism_present` / `source_review` 一定存在。
- `_decision_phase` 开头 unlink 候选二进制（约 2834 行），archive 若需 SASS 检测必须在 candidate 阶段或删除前完成。
- `stale_rounds` 是「stale 诊断数」，不是连续无提交步数；且被 `STOP_AT_REFERENCE_PARITY` 的 `stop_reason` 判定使用，阶段 2 需独立 `PlateauState`。
- 单链状态方法（窄口径）约 27/55 个（宽口径约 33/55），阶段 1 只做旁路记录，作用域迁移留给阶段 2。

---

## 3. 阶段 1 技术方案（按评审意见调整后的落地设计）

### 3.1 节点数据模型（新增 `src/agents/population.py`）

纯数据模块，不依赖 `KernelAgent`，供 agent / resume / 单测复用。

```text
Node:
  node_id      str        # 唯一 ID：V0 / V{n} / A{step:03d}[-{seq}]
  kind         str        # "committed" | "archive"
  parent       str | None # 生成该节点的 base node id；V0 为 None
  action       dict       # {"kind": "seed"} / {"kind":"small","strategy":..,"bottleneck":..,"step":..}（后续可扩展 large/restart）
  step         int        # 创建时的实验步号
  e2e_ms       float|None
  code_path    str        # 相对 operator_dir："V{n}/init.cu" 或 "archive/A012.cu"
  code_sha256  str
  status       str        # available / missing / committed / archived
  stats        NodeStats

NodeStats:
  attempts           int          # 以该节点为 base 发起的候选尝试数
  valid              int          # 编译/正确性验证通过数
  commits            int          # 子节点提交数
  archives           int          # 子节点入 archive 数
  last_attempt_step  int | None
  last_commit_step   int | None
  best_child_speedup float | None # 相对该节点的最大 speedup (node_e2e / child_e2e)
  by_action          dict[str, ActionStats]
```

- ID 规则：`V0` 为种子版本（不再另造 `seed` ID，历史 `source="seed"` 读取时归一化为 `V0`）；提交版本 `V{n}` 与 `versions.jsonl` 的 `version` 一一对应；archive 候选 `A{step:03d}`（同一步多候选时 `A{step:03d}-{seq}`）；backup 记录未来映射为稳定节点 ID。
- 序列化：`to_dict/from_dict`；缺字段的旧记录按默认值归一化（`parent=None`、`stats` 默认零值等）。

### 3.2 持久化

**(A) `versions.jsonl` 扩展（只增列）**
在 `artifacts.log_version` / `commit_version` 增加可选关键字参数并写入行：`node_id`、`parent`、`action`、`node_stats`（写入时快照，离线分析用；运行时权威统计以 `RunState.nodes` 为准）。旧字段顺序与类型不变。
- V0：`node_id="V0"`、`parent=None`、`action={"kind":"seed"}`；
- 后续 commit：`node_id="V{version}"`、`parent=本步 base 的 node id`（observe record 的 `base_id`；缺失回退 `V{version-1}` 或 `seed` 归一化）、`action={"kind":"small","strategy":...,"bottleneck":...}`。

**(B) 独立 `archive.jsonl` + `archive/` 目录（不混入 versions）**
- `archive.jsonl` append-only，行字段：`time, node_id, parent, action, step, e2e_ms, speedup_vs_base, speedup_vs_incumbent, code_path, code_sha256, mechanism_present, mechanism_delivered, expected_mechanism, features, source_review, validation{correct,vacuous}, profile_path, created_at_step`。
- 代码文件存 `archive/A{step:03d}.cu`（数值补零），`code_path` 相对 operator 文件夹。
- 不在阶段 1 引入 `nodes.jsonl`；节点清单由 `RunState.nodes`（恢复快照）+ `versions.jsonl` / `archive.jsonl`（持久化源）重建；恢复时校验 `code_path`/sha，缺失标 `missing` 不报错。

**(C) `RunState` / resume 扩展**
- `RunState` 增加可选字段：`nodes: list[dict]`、`best_node_id: str|None`、`best_e2e: float|None`、`current_node_id: str|None`；`load_state` 把这四个加入 optional 并缺省填充；保持 `SCHEMA=1` 可读旧 checkpoint（不因新增字段拒绝）。
- `_snapshot` 写 `nodes`（只存元数据/路径/sha，不存代码）。
- 旧 checkpoint（`nodes` 为空）恢复时合成单链节点：V0 `parent=None, action={"kind":"seed"}`；`Vi.parent=V{i-1}`、action 用 versions 行的 technique/bottleneck，缺失时 `strategy="unknown"`；e2e 取自 `versions.jsonl`。
- `replay_history` 阶段 1 不改变现有重建逻辑；仅可选读取日志里新增的 `node_id/parent` 字段。

**(D) 被动日志字段**
- `optimization_log.jsonl` 的 step 行、`attempts.jsonl` 的 attempt 行增加可选 `node_id` / `parent`（为阶段 2 按节点 replay 打基础）。
- 仅附加字段；不改变现有字段、不改变返回值和状态转移。

### 3.3 archive 准入（独立开关）

- **正确性硬门槛**：已通过 validation（编译/数值正确），`vacuous=False`，通过既有 cheating guard；反作弊/契约失败不得入档。
- **机制条件**（主判据）：`mechanism_present is True`（base-independent presence），可用 `source_review.verdict == "IMPLEMENTED"` 作为可选兜底（默认不再触发额外 LLM 调用，受开关控制）；**不以 `delivered` 作为唯一准入条件**（base 已有该机制时 delivered 可能为 false）。
- **不设速度下限**（允许 0.47× 这类方向对但实现慢的候选入档，对应 001 的重采样需求）；但必须：
  - 按 `code_sha256` 去重（同代码只存一次）；
  - 数量上限 `SEARCH_ARCHIVE_MAX`（建议有限值，具体默认值待定）；
  - 同一 `(parent, strategy, 机制指纹)` 只保留最快/最新元数据。
- **不改变 backups**：archive 写入独立于 `_keep_backup` / `_step_base` / `_prune_backups`。
- **机制检测时机**：默认 `CANDIDATE_PROFILE=false` 不开启完整 NCU observation；archive 需要轻量 SASS presence 检测时，在候选二进制删除前（candidate 阶段或删除前）执行，并把结果传给 decision 阶段（是否新增独立轻量入口受 `SEARCH_ARCHIVE_ENABLED` 控制，默认关闭）。archive 写入异常只记 warning，不影响候选决策。
- **开关**（默认值待用户拍板，建议先保守）：

| 配置 | 建议默认 | 说明 |
|---|---|---|
| `SEARCH_ARCHIVE_ENABLED` | false | 阶段 1 先旁路关闭，验证后再开 |
| `SEARCH_ARCHIVE_MAX` | 待定（如 50） | 上限，避免 200 步无界增长 |
| `SEARCH_ARCHIVE_SOURCE_REVIEW` | false | 是否允许 source_review 兜底（避免额外 LLM） |
| `SEARCH_NODE_LOGGING` | true（或保守 false） | 被动 node 字段记录 |

### 3.4 best / current 分离

- 新增持久字段：`current_node_id`（当前工作节点）、`best_node_id` / `best_e2e`（全局最佳）。
- 阶段 1：`current_node_id = V{version_count-1}`（即当前提交链尾）；`best` 只在 **committed** 节点中更新（archive 不参与最终产物/best 语义）。
- 提交时更新：`current_node_id = 新 V{n}`；若 `candidate_e2e < best_e2e` 则更新 `best_node_id/best_e2e`。
- `run()` 最终输出优先用持久化 `best_node_id`；缺失/损坏 fallback `_best_committed()`（保留兼容）。`summarize_experiment.py` 的 `best_ms` 口径保持只读 committed versions，不改变。

### 3.5 模块拆分（每个模块独立 commit，全量测试必须通过）

| 模块 | 改动文件 | 内容 | 验收 |
|---|---|---|---|
| **M1** | 新增 `src/agents/population.py` + 测试 | Node/NodeStats/Action、ID 规则、JSON roundtrip、旧记录归一化 | 新单测通过；524 现有测试全过；不改 agent 行为 |
| **M2** | `src/agents/artifacts.py` + 测试 | `log_version`/`commit_version` 可选 `node_id,parent,action,node_stats`；新增 archive 写入/代码保存接口（先不接线） | 旧 golden 字段不变；旧读取器兼容；archive 行可写可读；不影响 `_best_committed`/summarize |
| **M3** | `src/agents/resume.py` + `agent.py` 的 `_snapshot/_restore` + 测试 | `RunState` 新增可选 nodes/best_node_id/best_e2e/current_node_id；旧 checkpoint 兼容、合成单链节点；`replay_history` 不变 | 新状态 roundtrip；旧 checkpoint（无 nodes）恢复；state.json 不含代码全文 |
| **M4** | `src/agents/agent.py` + 测试 | 维护 `current_node_id`/`best_node_id`/`best_e2e`；提交时更新；`run()` 输出优先持久 best，fallback `_best_committed` | 单链提交 best 正确；`_best_committed` 兼容；现有测试全过 |
| **M5** | `src/agents/agent.py` + `artifacts.py` + 测试 | 被动 node 日志接线：commit/step/attempt 行可选 `node_id,parent`；`RunState.nodes` 维护；不改变选择/备份/续跑 | 日志新增字段不改提交结果；`CANDIDATE_PROFILE=false` 不增调用 |
| **M6** | `agent.py`/`selection.py`/`config.py` + 测试 | archive 捕获（独立开关）：validation 后/二进制删除前轻量机制检测，写 `archive.jsonl` + `archive/*.cu`；不修改 `_keep_backup/_step_base` | 慢但机制落地候选入档；base 已有机制不误判；去重；开关关时与基线一致 |

**提交信息规范**：`feat(search): stage1 M{n} <short description>`（或 `fix(...)` 视改动性质）；每模块提交前跑 `python3 -m unittest discover -s tests -q`。

---

## 4. 修改流程（工作方式）

1. Hermes 把当前模块的详细要求发给 tmux 内的 Claude Code（`kagent-live`，session `507c6045-…`）；
2. Claude 只按当前模块改动 + 补测试，**不提前实现后续模块**；
3. Claude 本地 commit（不 push）；Hermes 检查 `git show --stat` / diff、跑全量 unittest；
4. Hermes `git push origin main`，并在本文 §5 追加进度行；
5. 任何与预期不符 / 测试失败 → 回到 Claude 修，通过后才记录为「完成」；
6. 全部 M1–M6 完成后做阶段 1 验收（524+ 测试全过、mock/replay 单步行为一致、一个算子短步冒烟），再进入阶段 2。

---

## 5. 实施进度记录

| 日期 | 模块 | commit | 状态 | 改动文件 | 测试 | 备注 |
|---|---|---|---|---|---|---|
| 2026-12-17 | 方案文档 | `d4a9a39` | 已推送 | `docs/analysis/10-search-shell-refactor-formal.md` | — | 正式方案入库 |
| 2026-12-17 | 只读评审 | `7255ec8` | 已推送 | `docs/analysis/11-search-shell-review.md` | — | Claude 只读评审，无代码改动 |
| 2026-12-17 | 阶段 1 筹备 | 本文件 | 进行中 | 本文 | 524 OK（基线） | 待用户确认 §6 开放问题后开始 M1 |
| 2026-12-18 | M1 节点数据模型 | `7347cc3` | 已推送 | `src/agents/population.py`、`tests/test_population.py` | 541 OK | Node/NodeStats/ActionStats/Action、ID 规则、JSON roundtrip、旧记录归一化；未改 agent 行为 |
| — | M2 artifacts 扩展 | `260f28f` | 已推送 | `src/agents/artifacts.py`、`tests/test_artifacts_archive.py` | 552 OK | versions 可选 node 字段（None 不写 key，旧行不变）；新增 archive 代码/行读写 API |
| — | M3 state/resume 兼容 | `ac45b7c` | 已推送 | `src/agents/resume.py`、`agent.py`、`tests/test_state_nodes.py` | 557 OK | RunState 可选 nodes/best/current 字段；旧 checkpoint 合成 V0..Vn；schema 仍为 1 |
| — | M4 best/current 分离 | `fdcc956` | 已推送 | `src/agents/agent.py`、`tests/test_best_current.py` | 562 OK | initialize/commit 更新 current_node_id/best_node_id/best_e2e；`_output_best()` 优先持久 best，回退 `_best_committed()` |
| — | M5 被动日志接线 | `a500046` | 已推送 | `src/agents/agent.py`、`artifacts.py`、`selection.py`、`tests/test_node_logging.py` | 568 OK | versions/step/attempt 行可选 node_id/parent/node_stats；self.nodes 注册与父节点 stats 被动更新 |
| — | M6 archive 捕获 | `7765a77` | 已推送 | `agent.py`、`config.py`、`tests/test_archive_capture.py` | 577 OK | 独立开关 `SEARCH_ARCHIVE_ENABLED`（默认 false）；轻量 SASS 检测在候选二进制删除前；archive 写入/去重/上限/异常不影响决策 |

（每完成一项，在表格追加/更新对应行，并在 §7 写一句变更摘要。）

---

## 6. 待用户拍板的开放问题（评审 §5 摘要）

| # | 问题 | 建议默认 | 状态 |
|---|---|---|---|
| 1 | archive 准入：主判据 `mechanism_present is True`；是否允许 `source_review IMPLEMENTED` 兜底？是否要求非 vacuous + cheating guard + 正确？是否不设速度下限？ | 是；source_review 兜底默认关；不设速度下限 + sha 去重 + 上限 | 待确认 |
| 2 | 观测方式：archive 用独立轻量 SASS 检测（保持 `CANDIDATE_PROFILE=false`） vs 打开 `CANDIDATE_PROFILE` | 独立轻量检测 | 待确认 |
| 3 | best 语义：阶段 1 只在 committed 节点选 best；archive 不参与最终产物？ | 是 | 待确认 |
| 4 | `state.json` schema：保持 `SCHEMA=1` + 可选字段，旧 checkpoint 合成 V0..Vn？ | 保持 schema 1 + 兼容 | 待确认 |
| 5 | 是否阶段 1 就给 `optimization_log.jsonl`/`attempts.jsonl` 加可选 `node_id/parent`？ | 是 | 待确认 |
| 6 | 是否确认阶段 1 完全不改 `BACKUP_*`/`_keep_backup`/`_step_base`？ | 是 | 待确认 |
| 7 | 阶段 2：headroom 量化、独立 `PlateauState`（不复用 `stale_rounds`）、FALLBACK 重置规则；`MAX_ATTEMPTS_*` 是否改 per-node | 阶段 2 前再定 | 待确认 |
| 8 | 阶段 3：先做 K=1 large-step？K 采样是扩展 `ChatModel.complete` 还是顺序 K 次？网关是否支持 n>1？ | 先 K=1，再评估 | 待确认 |
| 9 | 验收口径：001 11.6x 基准、双跑几何差异公式、anytime 曲线、082 parity 开关、重复次数/模型/硬件 | 按评审 §1.5 定义 | 待确认 |

---

## 7. 变更记录（Changelog）

- 2026-12-17：创建本文；记录阶段 1 技术方案、模块拆分、流程与进度模板；基线 HEAD `7255ec8`，测试 524。
- 2026-12-18：**M1 完成并推送**（`7347cc3`）：新增 `population.py` 与 17 个单测，全量 541 OK；未改 agent 行为。
- 2026-12-18：**M2 完成并推送**（`260f28f`）：`artifacts.py` 支持 versions 可选 `node_id/parent/action/node_stats` 与独立 `archive.jsonl`/`archive/` 读写 API，全量 552 OK。
- 2026-12-18：**M3 完成并推送**（`ac45b7c`）：`RunState` 可选 `nodes/best_node_id/best_e2e/current_node_id`、旧 checkpoint 合成 V0..Vn 节点链，全量 557 OK。
- 2026-12-18：**M4 完成并推送**（`fdcc956`）：`current_node_id/best_node_id/best_e2e` 在初始化/提交时更新，`_output_best()` 优先持久 best 并回退 `_best_committed()`，全量 562 OK。
- 2026-12-18：**M5 完成并推送**（`a500046`）：versions/step/attempt 可选 node 字段、`self.nodes` 注册与父节点 stats 被动更新，全量 568 OK。
- 2026-12-18：**M6 完成并推送**（`7765a77`）：`SEARCH_ARCHIVE_ENABLED`（默认 false）下轻量 SASS 机制检测 + 独立 `archive.jsonl`/`archive/` 捕获（去重、上限、异常隔离，不改 backups/best/decision），全量 577 OK。
- 2026-12-18：**阶段 1（M1–M6）完成**：所有模块已推送 main；当前测试 577 OK；默认配置行为不变（archive 开关默认关闭）。下一步：阶段 2（规则版选择器）或阶段 0 离线方差测量待定。
