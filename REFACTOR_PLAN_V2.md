# REFACTOR_PLAN_V2 — 单 shape 架构重构（修订版）

> **状态：Phase 1–5 已实现并验证。** 本文件保留设计与决策记录；实现细节
> 以 `oneshape-arch.md` 为准。
>
> 基线：计划启动时 `main @ d5b2f68`，`src/` 共 5310 行，其中 `opt_agent.py`
> 1090 行、`database.py` 1108 行，两个文件占 41%。
>
> 本版是对初版的严格自评后的收敛版。核心变化：
> **5 层 40 文件 → 3 层 10 模块；删掉编译期知识库；7 个 Phase → 6 个 Phase；
> §11 的 9 个决策全部落定，不再保留选项。**
>
> 原则不变：不在 `opt_agent.py` / `database.py` 上继续打补丁；按公司 12 份材料的
> 功能、逻辑和 prompt 正文重新实现，旧模块在迁移完成后删除。

---

## 0. 架构师自评与结论

### 0.1 五层分离对 5300 行项目是不是过度设计？

**职责划分不过度，目录结构过度。**

- 真正的问题是 `opt_agent.py` 与 `database.py` 各自混合了 5–6 个职责，而不是
  “缺少包边界”。拆开这两个文件就能解决 80% 的维护问题。
- 初版把“公司 12 份材料的职能”直接映射成 8 个子包、约 40 个文件，还规定了
  跨包依赖方向。这个项目只有一个入口、一个开发者、一个进程，没有插件边界、
  没有多消费者、没有团队并行；依赖方向只能靠自觉，无法强制执行，属于纸面架构。
- 更关键的是，初版把**可测试性**寄托在包结构上，而真正提供保证的是三样东西：
  纯函数 matcher、`InjectionPolicy` 表、可替换的外部边界。这三样与文件数量无关。
- 本版保留三层职责，压平成 10 个模块：
  1. **知识/prompt 层**（纯逻辑，启动时读一次知识库）；
  2. **执行/采集/适配层**（编译、GPU、NCU、稳定性、错误分类）；
  3. **编排层**（`agent` + `selection` + `artifacts`）。
- 依赖规则只留一句：编排层可以 import 另外两层；知识/prompt 层不 import 编排层
  和执行层；执行层不 import 编排层。没有逐包 `models.py`，没有 `constants.py`，
  没有 `llm/`、`selection/`、`knowledge/` 子包。

### 0.2 初版 7 个 Phase 的迁移顺序有什么问题？

有三个实际问题：

1. **Phase 1 把知识编译、文档切片、matcher 捆成一个巨型阶段**，而编译产物
   （`compiled/*.json` + manifest/hash）是自造的第二份 source of truth，见 §0.3。
   这个阶段被砍掉后，Phase 1 的顺序问题自然消失。
2. **Phase 3 的迁移会让共享服务在阶段之间断 import。** `src/servers/compile.py`
   直接 import `src.agents.utils.stability`；一旦把 stability 移到新模块而不在
   同一个 commit 更新服务，编译服务会在两个 Phase 之间启动失败。初版没有把
   “移动模块”和“更新所有引用者”绑定。本版规定：**任何模块移动，必须在同一个
   commit 内更新所有 import，包括 `src/servers/*` 和旧 agent，不留跨阶段 shim。**
3. **Phase 1–4 没有任何端到端信号，风险全部堆到 Phase 5。** 初版的验证都是单元
   测试和 golden，直到切换入口才第一次跑完整循环。本版在 Phase 3 增加一个
   “离线回放”验收：用固定的 003 输入、NCU CSV、预置 LLM 应答跑通新
   `initialize + run`，检查 prompt 注入、提交/不提交、修复循环和产物布局，
   再进入 Phase 4 的真实 003。

本版顺序：**Phase 1 先做低风险执行层（含原子更新服务 import）→ Phase 2 知识 +
prompt → Phase 3 编排 + 离线回放 → Phase 4 切换入口 + 003 → Phase 5 021/037 +
删除旧模块 + 文档。** 先做执行层不是因为它更重要，而是因为它不确定性最低、
能最早把外部边界固定下来；知识和 prompt 放在一起做，避免 builder 写完后才发现
知识切片缺字段。

### 0.3 哪些设计点收益小于实现成本？

| # | 设计点 | 成本 | 收益 | 结论 |
|---|---|---|---|---|
| 1 | `compiled/*.json` + build 脚本 + manifest/hash | 新增构建阶段、第二份 source of truth、忘记重建就漂移；文档解析代码一行没少，只是从运行时搬到构建时 | 启动快几十毫秒；测试可用 fixture | **删。** 改为启动时一次性加载 + 严格校验，解析失败立即报错。实验以小时计，启动时间无意义；真正的问题是“静默丢数据”，严格校验即可解决 |
| 2 | 8 个子包 / 约 40 个文件 / 每包 models.py / constants.py | 文件跳转、循环 import、空文件维护 | 纸面分层 | **删。** 压平成 10 个模块 |
| 3 | `llm/` 子包（client + parsing） | 一个包放 2 个文件 | 无 | **并入 `llm.py`** |
| 4 | `knowledge/menus.py` | 让知识层负责 prompt 文本，违反自己定的分层 | 无 | **菜单渲染移到 `prompts.py`**；知识层只返回结构化数据 |
| 5 | `selection/` 拆成 router / diagnoser / selector / generator / repair 五个模块 | 每个都很薄，改一个 prompt 契约要跨 3 个文件 | 命名清晰 | **合并为 `selection.py`**，内部用私有函数分区 |
| 6 | `PromptBudget` 自动裁剪 | 优先级、裁剪规则、测试都要设计 | 本轮没有证据表明 prompt 超限 | **本轮不做**，只记录 `char_count` |
| 7 | `NcuReport` 保留原始 metrics “供未来 BIND 判定” | 数据结构、序列化、测试 | 当前无消费者，属于投机 | **删。** 只保留渲染后的 summary |
| 8 | `cuobjdump -symbols ∩ __global__` 解析 kernel 名 | 新外部命令、跨平台差异、失败回退 | 现有正则已能覆盖 003/021/037 | **本轮保持现有正则**，列为 P2 |
| 9 | 5 个 builder 全部 golden snapshot | 每个 prompt 一个大文本文件，改一个标点就红 | 只能发现“变了”，不能说明“对不对” | **保留 2 个关键 golden**（generation 命中反作弊、repair 命中 Pitfall），其余用 section 级断言 |
| 10 | 把 `strategy_measured_errors.md` 的首次尝试失败率塞进策略菜单 | 多一个数字，LLM 没有可执行的使用规则，反而干扰选择 | 低 | **不注入菜单**，只用于 Pitfall 签名/优先级 |

### 0.4 有没有更简单但同样能解决核心问题的方案？

有，就是本版采用的 **3 层 10 模块**：

```text
src/agents/
  __init__.py      # 空；不 eager import
  agent.py         # KernelAgent：initialize / run / commit
  selection.py     # 测量路由 + 瓶颈/策略选择 + 生成 + 修复循环
  prompts.py       # Prompt / PromptSection / InjectionPolicy + 5 个 builder + 菜单
  knowledge.py     # 加载/校验 + 文档切片 + 统计 + cheating/pitfall matcher
  llm.py           # ChatModel + 字段/代码块解析
  execution.py     # Failure + evaluator + error report + 5d + stability
  protocol.py      # driver 输出 / 启动签名 / kernel 名
  profiling.py     # NCU probe / detail / render / metrics
  artifacts.py     # 版本、日志、history、proposal、prompt trace
  adapters.py      # 编译/GPU HTTP 客户端、GPU info
```

它保留了初版所有真正的结构性保证：

- `match_cheating(strategy)` 只返回命中的 C 条，只有 generation 能调用；
- `match_pitfall(error)` 只返回 top-2，只有 repair 能调用；
- repair builder 的函数签名里根本没有 strategy / bottleneck / NCU 参数，
  从类型上就不可能把策略文本带进修复 prompt；
- `FailureKind` 七类 + 5d 分支；
- `ChatModel` / `Compiler` / `GpuRunner` / `NcuRunner` 四个外部边界可替换，
  单测不需要 GPU 和网络；
- 知识库严格校验，计数或段格式不对直接失败。

它去掉了初版 2/3 的文件数量、一个构建阶段和一类漂移 bug。

### 0.5 九个决策（结论预览，详见 §11）

| # | 决策 | 结论 |
|---|---|---|
| 1 | 包结构 | `src/agents/` 内 10 个平铺模块，不建 8 个子包 |
| 2 | 知识库运行时 | 启动时一次性加载 + 严格校验；**不生成** `compiled/*.json` |
| 3 | 稳定性压测注入位置 | 只包 `int main` 后花括号深度 > 0 的**第一个** launch 调用 |
| 4 | `diagnosis_method` 口径 | 按证据类型定：**3 code / 3 code+ncu / 13 ncu**；不追 2/2/15 的计数 |
| 5 | 组合策略的作弊历史 | 展开成员并集，明确标注“继承自成员策略，未单独审计” |
| 6 | `strategy_measured_errors.md` | 只用于 Pitfall 的 exact/regex/priority，不进菜单 |
| 7 | P2 是否本轮做 | 不做；本轮只做 Phase 0–5 的核心 |
| 8 | LLM 提案 | 保留并落盘，不自动改知识库 |
| 9 | 稳定性注入归属 | snippet/判定归 `execution.py`，`servers/compile.py` 改为 import 它 |

---

## 1. 目标、边界与不变量

### 1.1 目标

- 单 shape 算子从 seed 到最优版本的完整闭环；
- 选型、生成、修复、验证、NCU、稳定性压测、提交判据全部由 12 份材料驱动；
- prompt 内容、注入边界、错误分支可测试、可审计；
- 知识库改动不需要改 Python 代码；
- 新增/替换模型、编译器、GPU 服务、NCU 工具时只改适配器。

### 1.2 只做单 shape

| 在范围内 | 不在范围内 |
|---|---|
| `initialize()` → `run()` 单算子闭环 | 多 shape 分桶、`bucket_files`、`partition.json` |
| 单文件 `init.cu` + `driver.cpp` + 可选 `ncu_driver.cpp` | 重分桶、桶内几何平均、桶文件文本合并 |
| 单 shape 的瓶颈/选型/生成/修复 prompt | 桶前缀契约、`SHAPE→BUCKET` 映射、早停投票 |
| 单 shape 的 NCU 两趟、稳定性压测、提交 | `structure.md` 描述的任何多 shape 流程 |

当前 `src/` 里没有 bucket/partition/重分桶/文本合并模块；`e2e_geomean` 是
单 shape driver 对多个 benchmark shape 的几何平均，**保留不动**。

### 1.3 必须保持的外部不变量

这些是“现有功能”，重构不能改：

1. `driver.cpp` 的 `launch_gpu_implementation` 签名和 `passed` / `BENCH_LINE`
   协议不变；
2. 编译/GPU 共享 HTTP 服务协议不变（`src/servers/*` 的行为不变）；
3. 提交判据仍是 driver `e2e_ms`，`previous_e2e / candidate_e2e > 1.02`；
4. 输出目录仍是 `output/<model>/<experiment>/<operator>/`，版本仍是
   `V0/V1/.../init.cu` + `versions.jsonl` + `run.log`；
5. 不做 resume，每次实验由 runner 清空算子目录；
6. 初始化修复成功后仍回写 `init.cu`；
7. LLM 提案仍落盘到 `proposals/*.jsonl`，不自动改知识库；
8. 选型历史仍写 `selection_history.txt`，并进入后续 prompt；
9. `KB_STABILITY_STRESS=1` 的环境变量语义不变；注入位置按决策 3 修正为
   **第一个 launch 调用**（这是本轮唯一有意的行为修正，见 §8.3）；
10. 模型、GPU 型号、SM 版本仍从 `src/config` 读取；
11. 除 §1.4 列出的偏差外，选型/生成/修复/提交的决策行为与旧
    `SimpleOptimizationAgent` 一致；prompt 正文按公司材料重写，不要求逐字
    复刻旧 prompt。

### 1.4 本轮要消除的偏差

| # | 现状 | 目标 |
|---|---|---|
| 1 | `anti_cheat_section()` 永远注入全部 C1–C10，生成 + 修复都注入 | generation 只注入命中策略的 C 条；repair 不注入 C 条 |
| 2 | `pitfalls_for_technique()` 进生成；`pitfalls_for_error()` 进修复 top-3 且回退 technique | generation 不注入 Pitfall；repair 只注入错误命中的 top-2，**无 technique 回退** |
| 3 | 修复 prompt 带整段策略文档、bottleneck/route/evidence、反作弊 | 修复 prompt 不含策略文本、不含诊断、不含 NCU/history/C 条，只带 error + harness + code + GPU + 5c/5d + 命中 Pitfall |
| 4 | `diagnosis_method` 计数 3/2/14 | 按 §11 决策 4 改为语义分档 3/3/13 |
| 5 | `strategy_measured_errors.md` 完全未消费 | 用于 Pitfall 的签名/优先级，不进菜单 |
| 6 | 稳定性压测包住每一次 launch | 只包第一个 launch 调用（决策 3） |

### 1.5 行为基线

- 记录当前 003 smoke 的结果：V0 2.1759 ms → V2 0.3681 ms，总 5.91x；
- 记录 `versions.jsonl`、`run.log`、`selection_history.txt` 的字段和顺序；
- 记录 `proposals/*.jsonl` 的字段；
- 新实现不要求 speedup 必须超过旧值（模型有随机性），但要求流程、产物、
  提交判据和失败分支一致。

---

## 2. 需求与模块映射

### 2.1 12 份材料 → 模块

| 材料 | 需求 | 目标模块 |
|---|---|---|
| `company_database.json` | 19 瓶颈 / 147 条目 / 102 唯一 technique；route、diagnosis_method | `knowledge.py` |
| `company_strategy_sample__access_pattern_swizzling.md` | 策略 8 段格式；selection/generation 切分 | `knowledge.py` |
| `company_combination_sample__sm80_gemm_cpasync_multistage.md` | 组合 6 段格式；成员顺序 | `knowledge.py` |
| `bottleneck_statistics.md` | 3 条 BIND、6 类算子先验、launcher 分档、早停统计 | `knowledge.py` + `prompts.py` |
| `technique_synergy.md` | 39 对 adjx / EV / log-share；true lever / position trap | `knowledge.py` + `prompts.py` |
| `strategy_combination_statistics.md` | 85 策略风险、21 组合风险 | `knowledge.py` + `prompts.py` |
| `strategy_measured_errors.md` | 首次尝试失败率、真实错误串、编译失败计数 | `knowledge.py` 的 Pitfall 签名/优先级；不直接进 prompt |
| `llm_requests_prompts.md` | 5 类请求正文（单 shape 去掉桶）；5c 修复契约；5d 六类分支 | `prompts.py` + `execution.py` |
| `ncu_profiling.md` | 两趟、30 指标、`ncu_driver.cpp`、replay、覆盖度 | `profiling.py` |
| `stability_stress.md` | 16 次、四条判定、`StabilityError`、标记幂等 | `execution.py` |
| `cuda_code_pitfalls.md` | 12 条 Pitfall；错误原文 + wrong/correct | `knowledge.py` |
| `kernel_cheating_anti_patterns.md` | C1–C10 全文；附录 A 19 策略作弊历史 | `knowledge.py` |

### 2.2 五个 prompt 的职责

| Prompt | 何时发 | 核心输入 | 输出 |
|---|---|---|---|
| Bottleneck（kernel） | 每步、kernel route | code + NCU + BIND/type + history + GPU + 菜单 | `SELECTED_BOTTLENECK` / `KERNEL_OPTIMAL` / `OPERATOR_TYPE` / `REASON` |
| Bottleneck（launcher） | 每步、launcher route | measured split + launcher code + history + GPU + 菜单 | `BOTTLENECK` / `OPERATOR` / `REASON` |
| Technique | 瓶颈确定后 | bottleneck 定义 + operator type + NCU + code + synergy/position + 菜单 + combos | `SELECTED_OPTIMIZATION` / `REASON` |
| Generation | 策略确定后 | diagnosis + strategy generation excerpt + NCU + code + harness + GPU + 代码契约 + 命中反作弊 | 完整 `.cu` |
| Repair | lint/compile/run/numerics/stability 失败后 | error type/report + harness + code + GPU + 5c 契约 + 5d 指引 + 命中 Pitfall | 完整 `.cu` |

`sufficiency / bucket` prompt 属于多 shape，**不实现**。

### 2.3 现有功能保留清单

| 功能 | 保留方式 |
|---|---|
| seed 编译/验证/修复/回写 | `KernelAgent.initialize()` + `selection.RepairLoop` |
| 步首 duration probe + 20% 路由 | `selection.measure_and_route()` |
| 两阶段 LLM 选型 | `selection.diagnose()` + `selection.choose_technique()` |
| LLM 提案落盘 | `artifacts.py` + 知识层 proposal 接口 |
| 选型历史 | `artifacts.py`（含 `HistoryView`） |
| lint → compile → run → numerics → stability | `execution.evaluate()` |
| NCU 两趟 | `profiling.py` |
| e2e 提交判据 | `agent.py` |
| 版本/日志/JSONL | `artifacts.py` |

---

## 3. 目标架构

### 3.1 三层与依赖方向

```text
┌──────────────────────────────────────────────────────┐
│ 编排层：agent.py / selection.py / artifacts.py        │
├──────────────────────────────────────────────────────┤
│ 知识与 prompt 层：knowledge.py / prompts.py / llm.py  │
├──────────────────────────────────────────────────────┤
│ 执行与边界层：execution.py / protocol.py /            │
│               profiling.py / adapters.py              │
└──────────────────────────────────────────────────────┘
```

依赖规则（只有这一条需要记住）：

- 编排层可以 import 下面两层；
- 知识/prompt 层可以 import 执行层的**纯函数**（`protocol.py` 的解析器）和
  `llm.py`，但不 import `agent` / `selection` / `artifacts`；
- 执行层不 import 编排层，也不 import `prompts.py`；
- 外部 HTTP / LLM / GPU 调用只出现在 `adapters.py` / `llm.py` /
  `execution.py` / `profiling.py` 的边界处，业务层不直接 `requests` /
  `subprocess`。

不设“每包一个 models.py”。跨模块的数据类放在它的生产者模块里：
`knowledge.py` 定义 `Bottleneck` / `StrategyDoc` / `CombinationDoc` /
`MeasuredStats`；`prompts.py` 定义 `Prompt` / `PromptSection` /
`InjectionPolicy`；`execution.py` 定义 `Failure` / `FailureKind` /
`Validation`；`selection.py` 定义 `Measurement` / `Diagnosis` /
`TechniqueChoice`。

### 3.2 模块清单

```text
src/agents/
  __init__.py      # 空；不 eager import 整个 agent 栈
  agent.py         # KernelAgent：initialize / run / commit / 循环日志
  selection.py     # Router + Diagnoser + Selector + Generator + RepairLoop
  prompts.py       # Prompt 对象、InjectionPolicy、5 个 builder、菜单渲染、段落渲染
  knowledge.py     # KnowledgeBase：加载/校验、文档切片、统计、cheating/pitfall matcher
  llm.py           # ChatModel 协议、OpenAI 客户端、字段与 code fence 解析
  execution.py     # FailureKind/Failure、evaluator、error_report、5d、stability
  protocol.py      # BENCH_LINE / passed / launch 头 / kernel 名
  profiling.py     # NCU probe/detail/render、30 指标分组
  artifacts.py     # 版本、日志、history、proposal、prompt trace
  adapters.py      # 编译/GPU HTTP 客户端、GPU info
```

迁移完成后删除：

```text
src/agents/opt_agent.py
src/agents/database.py
src/agents/anti_cheat.py
src/agents/code_pitfalls.py
src/agents/evaluator.py
src/agents/ncu_profiler.py
src/agents/utils/*
```

`src/servers/*`、`src/config/*`、`src/resources/*` 保留。

### 3.3 模块职责

| 模块 | 只负责 | 不负责 |
|---|---|---|
| `knowledge.KnowledgeBase` | 加载/校验 JSON+markdown、文档切片、统计表、名称匹配辅助 | prompt、LLM、GPU、菜单文本 |
| `knowledge.match_cheating` | 策略 → 命中 C 条全文；组合 → 成员并集（标注继承） | 决定何时注入 |
| `knowledge.match_pitfall` | 错误文本 → top-2 Pitfall | 决定何时注入 |
| `prompts.*` | 组装 prompt、应用注入策略、渲染菜单 | 调 LLM、解析应答、业务规则 |
| `llm.*` | 调模型、重试、解析字段/code fence | 业务规则 |
| `selection.*` | 路由、诊断、选型、生成、修复循环 | 底层编译/执行实现、prompt 正文 |
| `execution.*` | 编译/执行/精度/稳定性/错误分类/5d | 选型、prompt、修复循环 |
| `protocol.*` | driver 协议与 kernel 名解析 | 执行、选型 |
| `profiling.*` | NCU 采集与渲染 | 选型、prompt |
| `artifacts.*` | 落盘、版本、history、proposal、prompt trace | 业务判断 |
| `agent.*` | 状态机、提交判据、循环日志 | 具体实现细节 |

### 3.4 包初始化与 import 约定

- `src/agents/__init__.py` 保持空，不 eager import `KernelAgent` / `adapters`；
- 入口脚本写 `from src.agents.agent import KernelAgent`；
- `src/servers/compile.py` 写
  `from src.agents.execution import inject_stability_stress` 和
  `from src.agents.protocol import find_kernel_launch_header`；
- 这样编译服务启动时不会因为导入整个 agent 栈而产生无谓依赖，也避免
  servers ↔ agents 的潜在循环。

## 4. 领域模型与外部接口

### 4.1 跨模块数据类

只保留真正跨模块流动的对象；不为单次使用的内部结构造 dataclass。

```python
# selection.py
class Route(str, Enum):
    KERNEL = "kernel"
    LAUNCHER = "launcher"

@dataclass
class Measurement:
    e2e_ms: float
    kernel_ms: float
    non_kernel_ms: float
    share: float
    durations: dict[str, float]
    top_kernel: str | None
    route: Route
    ncu_summary: str
    probe_ok: bool

@dataclass
class Diagnosis:
    bottleneck: str
    route: Route
    reason: str
    operator_type: str | None
    evidence: str
    ncu_summary: str
    optimal: bool = False

@dataclass
class TechniqueChoice:
    name: str
    kind: Literal["single", "combination", "proposed"]
    reason: str
    selection_excerpt: str
    generation_excerpt: str

# execution.py
class FailureKind(str, Enum):
    LINT = "lint"
    COMPILE = "compile"
    HANG = "hang"
    NUMERICS = "numerics"
    RUNTIME = "runtime"
    PROTOCOL = "protocol"
    STABILITY = "stability"

class Failure(Exception):
    def __init__(self, kind: FailureKind, report: str,
                 raw: Exception, attempt: int = 1): ...

@dataclass
class Validation:
    binary_path: Path
    e2e_ms: float
    shape_bench: dict
    stability_passed: bool
```

`OperatorSpec` 不需要单独的类：`KernelAgent.__init__` 已经接收
`test_code_path` / `init_code_path` / `gpu_model` / `gpu_sm`，保持签名，
内部存成字段即可。

### 4.2 外部适配器协议

只抽象**外部边界**，不为内部函数造协议：

```python
# llm.py
class ChatModel(Protocol):
    async def complete(self, prompt: str, *, purpose: str) -> str: ...

# adapters.py
class Compiler(Protocol):
    async def lint(self, driver: Path, kernel: Path) -> None: ...
    async def compile(self, driver: Path, kernel: Path) -> Path: ...

class GpuRunner(Protocol):
    async def run(self, binary: Path, *, timeout: int,
                  env: dict[str, str] | None = None) -> tuple[str, str]: ...

# profiling.py
class NcuRunner(Protocol):
    async def probe(self, binary: Path, source: Path) -> dict[str, float]: ...
    async def detail(self, binary: Path, source: Path,
                     kernel: str | None, durations: dict) -> str: ...
```

`adapters.py` 把现有 `utils/services.py` 的 HTTP 调用**迁移**进来（不是在外层再
包一层）；`llm.py` 迁移 `utils/query.py`；单测用 fake 实现。

### 4.3 不做的抽象

- 不为 `KnowledgeBase` 造接口：测试直接加载真实知识库或临时目录；
- 不为 `artifacts` 造存储接口：单测用 `tmp_path`；
- 不为 router/diagnoser/selector 各造一个类：`selection.py` 内用私有函数；
- 不引入依赖注入容器：`KernelAgent.__init__` 的可选参数就够测试用。

---

## 5. 知识层设计

### 5.1 Source of truth 与加载方式

**不生成 `compiled/*.json`，不维护 manifest/hash，不新增构建阶段。**
`knowledge_base/` 下的 JSON 和 markdown 就是唯一的 source of truth；
`KnowledgeBase.load()` 在启动时一次性读取、校验、切片，之后只读内存。

```text
knowledge_base/
  optimization_database.json          # 19 瓶颈（源）
  strategies/*.md                     # 102 篇 + README（源）
  combinations/*.md                   # 30 篇（源）
  reference/*.md                      # 实测统计（源）
  reference/company_database.json     # 公司原始库（对照用）
  reference/company_strategy_sample__*.md
  reference/company_combination_sample__*.md
  gpu/<model>.md                      # GPU 信息（源）
```

`KnowledgeBase.load()` 必须校验并在失败时给出可定位的错误：

```text
19 bottlenecks / 147 optimization entries / 102 unique techniques
102 strategy docs (+ README skipped) / 30 combination docs
39 synergy rows / 85 strategy risks / 21 combination risks / 3 BIND / 6 type priors
C1–C10 / 19 strategy mappings / 12 pitfalls
```

校验规则：

- 计数不对 → `KnowledgeError`，列出实际值；
- 策略文档 8 段、组合文档 6 段，标题缺失/顺序不对 → 报文件名和缺失段；
- `selection_excerpt` / `generation_excerpt` 为空 → 报文件名；
- 组合 `members` 解析失败或成员不在 102 个 technique 中 → 报文件名；
- 所有 Pitfall regex 必须能编译；
- 不静默回退到“整篇文档”或“第一个候选”。

这样做的原因：旧 `_load_reference_stats()` 每次启动用正则解析 markdown 表格，
格式一变就丢数据且只打日志；严格校验把“静默丢数据”变成“启动失败”。实验以
小时计，多花几十毫秒解析无关紧要；`scripts/validate_knowledge.py` 只是
`KnowledgeBase.load()` 的薄 CLI（约 30 行），供提交前检查，不写任何产物。

### 5.2 内存模型

```python
@dataclass(frozen=True)
class Bottleneck:
    name: str
    definition: str
    profiler_signals: str
    route: Route
    diagnosis_method: str          # code | code+ncu | ncu
    techniques: tuple[TechniqueRef, ...]

@dataclass(frozen=True)
class StrategyDoc:
    name: str
    sections: dict[str, str]
    selection_excerpt: str
    generation_excerpt: str
    risk: RiskProfile | None
    synergy: tuple[SynergyRow, ...]

@dataclass(frozen=True)
class CombinationDoc:
    name: str
    sections: dict[str, str]
    members: tuple[str, ...]
    selection_excerpt: str
    generation_excerpt: str
    risk: RiskProfile | None
```

### 5.3 `KnowledgeBase` API（只返回数据）

```python
class KnowledgeBase:
    @classmethod
    def load(cls, root: Path = KNOWLEDGE_ROOT) -> "KnowledgeBase": ...

    def bottleneck(self, name: str) -> Bottleneck: ...
    def bottlenecks_for_route(self, route: Route) -> list[Bottleneck]: ...
    def techniques_for(self, bottleneck: str) -> list[TechniqueRef]: ...
    def strategy_doc(self, name: str) -> StrategyDoc | None: ...
    def combination_doc(self, name: str) -> CombinationDoc | None: ...
    def all_combinations(self) -> list[CombinationDoc]: ...
    def synergy_for(self, bottleneck: str) -> list[SynergyRow]: ...
    def position_rows(self) -> list[SynergyRow]: ...
    def risk(self, name: str) -> RiskProfile | None: ...
    def bind_rules(self) -> list[BindRule]: ...
    def type_priors(self) -> str: ...
```

**知识层不提供 `strategy_menu()` / `bottleneck_menu()`**。菜单是 prompt 文本，
由 `prompts.py` 从上面的结构化数据渲染；否则知识层又会变成 prompt 拼装器。

### 5.4 文档切分

`knowledge.py` 在加载时切分，规则与现行 `split_strategy_document` 一致：

- 策略 8 段标题固定集合；
- 组合 6 段标题固定集合；
- 实现段起点集合：
  `Implementation Notes` / `Code Example` / `Skeleton Code` / `How They Fit Together`；
- `selection_excerpt` = 实现段之前；
- `generation_excerpt` = 实现段及之后；
- 段缺失/顺序不对在加载期报错，不在运行时静默降级。

### 5.5 两个 matcher

#### `match_cheating(name: str) -> str`

- 单策略：精确 `strip().lower()` 匹配 `by_strategy`；命中 → 该策略的 C 编号
  列表 + 对应 C 条全文；
- 组合：取所有成员策略 C 编号的**并集**，去重、按 C 编号排序；标题明确写
  “inherited from member strategies; the combination itself was not separately
  audited”；
- 未知/提案策略 → `""`；
- 只输出命中的 C 条，绝不输出全部 C1–C10。

选择“组合展开成员并集”的理由：30 个组合占菜单的 23%，其中
`ampere_3xtf32_gemm`（C9）、`compression_techniques`（C1/C4）等成员有明确
审计记录。并集是从审计数据确定性推导的，不是发明数据；标题注明“继承、未单独
审计”，保持“标签是伪装、不是因果”的原意，不产生新的禁令。

#### `match_pitfall(error_text: str) -> str`

- 对每条 Pitfall：
  - `exact_hits` = `exact` 子串命中数（大小写不敏感）；
  - `regex_hits` = `regex` 命中数；
  - 有效命中 = 任一 > 0；
- 排序键：`(exact_hits, regex_hits, priority, -id)`，降序取前 2；
- 同一 Pitfall 多模式命中只渲染一次；
- 无命中 → `""`，**不做 technique 回退**。

用户给的四个示例必须通过（作为硬性测试）：

| 错误文本 | 命中 |
|---|---|
| `error: expression must have a constant value` | Pitfall 1 |
| `CUDA error: misaligned address` | Pitfall 10 |
| `error: Arguments mismatch for instruction 'wgmma.mma_async'` | Pitfall 12 |
| `ptxas error: ... uses too much shared data` | Pitfall 9 |

`strategy_measured_errors.md` 只用于补 `exact` / `regex` / `priority`：
asm `"r"` ~1200、VLA 900+、misaligned 481、smem 900+。

### 5.6 知识库校验脚本

`scripts/validate_knowledge.py`：

```python
from src.agents.knowledge import KnowledgeBase
kb = KnowledgeBase.load()
print(kb.stats())   # 各项计数
```

不写文件、不生成产物、不比较 hash。退出码非 0 表示知识库有格式错误。

---

## 6. Prompt 系统设计

### 6.1 Prompt 对象

```python
@dataclass(frozen=True)
class PromptSection:
    name: str
    text: str

@dataclass(frozen=True)
class Prompt:
    name: str
    sections: tuple[PromptSection, ...]
    text: str
    char_count: int
```

- builder 只拼非空 section；
- `char_count` 和每个 section 的长度写入 `prompts.jsonl`，用于审计 prompt
  膨胀；
- 测试可以对 `Prompt.sections` 做断言，不依赖整段字符串。

### 6.2 注入策略（硬约束）

```python
@dataclass(frozen=True)
class InjectionPolicy:
    strategy: Literal["none", "selection", "generation"]
    include_ncu: bool
    include_history: bool
    include_cheating: bool
    include_pitfalls: bool
    include_repair_contract: bool
```

| Prompt | strategy | ncu | history | cheating | pitfalls | repair contract |
|---|---|---|---|---|---|---|
| Bottleneck kernel | none | yes | yes | no | no | no |
| Bottleneck launcher | none | no | yes | no | no | no |
| Technique | selection | yes | yes | no | no | no |
| Generation | generation | yes | no | **yes（仅命中）** | **no** | no |
| Repair | none | no | no | **no** | **yes（top-2）** | yes |

结构性保证：

- `build_generation_prompt()` 的参数里没有 `pitfall`；
- `build_repair_prompt()` 的参数里没有 `technique` / `bottleneck` / `ncu`；
- 菜单只由 `prompts.py` 渲染；
- matcher 只在对应 builder 内部调用。

### 6.3 各 builder 的 section 顺序

#### Bottleneck kernel

```text
ROLE
STEP 1 — READ THE CODE FIRST
STEP 2 — IF THE CODE IS CLEAN, diagnose with NCU
OPERATOR TYPE
NCU PROFILE
HISTORICAL STATISTICS ANCHOR（BIND + type priors）
CURRENT KERNEL CODE
TEST HARNESS CONTRACT
HISTORY
TARGET GPU
AVAILABLE BOTTLENECK CATEGORIES（按 diagnosis_method 分组）
RESPONSE FORMAT
```

单 shape 适配：无 `{split_section}` / `{shape_section}` / 桶上下文。

#### Bottleneck launcher

```text
ROLE
MEASURED TIME SPLIT（e2e / kernel / non-kernel / share）
CATEGORY A — transfer_bandwidth_limited
CATEGORY B — api_overhead_dominant
LAUNCHER CODE（launch_gpu_implementation body）
HISTORY
TARGET GPU
RESPONSE FORMAT
```

无 NCU。launcher 分档 prior / escalation 属于 P2，本轮不做。

#### Technique

```text
ROLE
BOTTLENECK + DEFINITION + OPERATOR TYPE
NEVER-TRIED PREFERENCE
NCU PROFILE
CURRENT KERNEL CODE
TEST HARNESS CONTRACT
HISTORY
TARGET GPU
MEASURED SYNERGY（adjx / EV / true lever / position trap）
POSITION GUIDANCE
AVAILABLE OPTIMIZATIONS（selection excerpt + risk line）
COMBINED OPTIMIZATIONS（selection excerpt + risk line）
PICK ONLY FROM MENUS / off-menu idea
RESPONSE FORMAT
```

#### Generation

```text
ROLE
DIAGNOSIS（bottleneck / route / evidence）
APPLY THIS TECHNIQUE（generation excerpt）
EXAMPLE WARNING
PARAMETERIZE FOR THIS OPERATOR
NCU PROFILE
CURRENT KERNEL（完整文件）
TEST HARNESS（driver.cpp）
TARGET GPU
INPUT PRECISION
CODE CONTRACT
ANTI-CHEAT（match_cheating 命中段，可为空）
RESPONSE FORMAT
```

单 shape 适配：无 bucket context、无前缀契约、无 `ONE IMPLEMENTATION`、
无 `SHAPE→BUCKET`。

#### Repair

```text
ROLE
ERROR TYPE
ERROR REPORT（extract_error_report）
EXECUTION HARNESS / CONTRACT
CURRENT KERNEL IMPLEMENTATION
TARGET GPU
REPAIR CONTRACT（5c）
DEFECT GUIDANCE（5d 按 kind + attempt）
RELEVANT CODE PITFALLS（match_pitfall top-2，可为空）
RESPONSE FORMAT
```

**不含**：策略文档、bottleneck/route/evidence、NCU、history、反作弊 C 条。

### 6.4 应答解析

`llm.py`：

- `parse_field(text, "SELECTED_BOTTLENECK")`；
- `parse_block(text, "REASON")`；
- `parse_code_fence(text)`（```cuda / ```cu / ```cpp）；
- `parse_operator_type(text)`；
- `parse_optimal(text)`（`KERNEL_OPTIMAL`）；
- 解析失败 → 类型化 `ParseError`，由调用方决定重试/回退。

### 6.5 Prompt 预算

本轮**不做自动裁剪**，只记录 `char_count`。理由：没有任何证据表明当前 prompt
超限；先拿到 003 的真实大小，再决定是否做预算。P2 再评审。

---

## 7. 运行时设计

### 7.1 `KernelAgent.initialize()`

```text
load operator files
  → evaluator.evaluate(seed)
  → on failure: RepairLoop(seed, no strategy)
  → success: write repaired seed back to init.cu
  → commit V0 with driver e2e
```

- 初始化不做 NCU；
- 修复上限 10；
- 修复 prompt 无策略文本，只带 error + harness + code + GPU + 5d + 命中 Pitfall。

### 7.2 `KernelAgent.run()` 状态机

```text
for step in 1..N:
    measurement = selection.measure_and_route(current_code, current_e2e)
    diagnosis   = selection.diagnose(measurement, current_code)
    if diagnosis.optimal: break
    choice      = selection.choose_technique(diagnosis, measurement, current_code)
    candidate   = selection.generate(choice, diagnosis, measurement, current_code)
    validation  = selection.repair_until_valid(candidate, choice, diagnosis)
    if current_e2e / validation.e2e_ms > 1.02:
        commit(validation, choice, diagnosis)
        current_code, current_e2e = candidate.code, validation.e2e_ms
    else:
        record no-commit
```

失败处理：

- 选型/生成阶段异常：记录 step 失败，继续下一步；
- 修复预算耗尽：记录 technique failed，继续下一步；
- 提交失败/落盘失败：抛错，终止（不能静默丢版本）；
- 循环结束返回最后一个 committed 版本路径（现有行为）。

### 7.3 Router

`selection.measure_and_route()`：

```text
compile ncu_driver (or driver) with current code
  → NCU probe: durations for all kernels
  → kernel_ms = sum(durations)
  → share = max(0, e2e - kernel_ms) / e2e
  → route = launcher if share > 0.20 else kernel
  → if kernel: NCU detail top-1
  → return Measurement
```

- probe 失败：`probe_ok=False`，route 仍按 share 判断；kernel route 的 detail
  尝试不带 `-k`，从 CSV 重选 top-1；
- detail 失败：`ncu_summary=""`，诊断退回 code-only；
- `ncu_driver` 缺失：回退 `driver.cpp`，日志 warning；
- 路由阈值 20% 是单 shape 设计，不随公司统计的 40% 改。

### 7.4 诊断与选型

`selection.diagnose()`：

- kernel route：`prompts.build_bottleneck_prompt()`；
- launcher route：`prompts.build_launcher_prompt()`；
- 调 `ChatModel.complete()`；
- 解析字段，和菜单做 canonical name 匹配；
- `KERNEL_OPTIMAL` → `Diagnosis(optimal=True)`；
- 未知瓶颈：
  - 若允许提案，写 `proposals/bottlenecks.jsonl`，返回提案名；
  - 否则回退到菜单第一个；
- LLM 异常：回退到第一个候选，记录 warning。

`selection.choose_technique()`：

- 菜单 = 该瓶颈的 techniques + 全部 combinations（仅 kernel route）；
- 每个条目带 selection excerpt + risk line；
- 注入 synergy/position（仅该瓶颈）；
- 解析 `SELECTED_OPTIMIZATION`；
- 单技术：返回 `selection_excerpt` + `generation_excerpt`；
- 组合：返回成员概览 + `generation_excerpt`；
- 未知技术：提案落盘或回退第一个；
- LLM 异常：回退第一个。

名称匹配继续用现行的 `_match_name` 策略：精确 → 大小写/空格/下划线归一化 →
第一个 token。不要改成模糊编辑距离，避免误配。

### 7.5 生成与修复循环

`selection.generate()`：

- 构造 generation prompt；
- 调 LLM；
- 提取 code fence；失败时发一次 format retry prompt（**不算代码修复预算**）；
- 仍失败 → 记录 step 失败。

`selection.repair_until_valid()`：

```text
for attempt in 1..10:
    try:
        return evaluator.evaluate(candidate.code)
    except Failure as f:
        if attempt == 10: raise
        prompt = prompts.build_repair_prompt(
            failure=f, code=candidate.code, attempt=attempt,
            harness=driver_code, gpu_info=gpu_info,
            pitfalls=match_pitfall(f.report),   # 只有这个可选知识
        )
        candidate.code = llm.complete(prompt)
```

- 修复 prompt 不含策略文档；
- `match_pitfall(f.report)` top-2；
- 5d 指引由 `execution.repair_guidance(f.kind, attempt, code)` 生成；
- `REPAIR CONTRACT` 无条件注入；
- 每次失败都写 `optimization_log.jsonl` 的一行（step/retry/success/e2e/message）。

### 7.6 Commit 与 artifacts

`agent.py` + `artifacts.py`：

- 提交条件：`current_e2e / candidate_e2e > 1.02`；
- 提交时写 `V{n}/init.cu`，并追加 `versions.jsonl`；**不新增 `meta.json`**
  （现状没有这个文件，不发明产物）；
- 每步写 `step_input.cu`、`current.cu`、`run.log`（loguru）；
- `optimization_log.jsonl` 保持现有字段和顺序；
- `selection_history.txt` 追加 bottleneck/technique/result；
- `prompts.jsonl` 追加 prompt name / section sizes / char_count（新增，便于审计）；
- `proposals/*.jsonl` 保持现有格式。

---

## 8. 执行、稳定性、NCU 设计

### 8.1 Evaluator 流水线

`execution.evaluate()`：

```text
write candidate
  → lint（nvcc -fsyntax-only，共享服务）
  → compile（共享编译服务）
  → run（共享 GPU 服务）
  → parse passed / BENCH_LINE
  → numerics（FAIL/failed -> Numerics Failure）
  → stability stress（若 driver 可注入）
  → return Validation
```

失败映射：

| 现象 | FailureKind |
|---|---|
| lint 非零 | LINT |
| 编译服务非零 | COMPILE |
| 超时 / deadlock / hang | HANG |
| 有 `FAIL`/`failed:` 行 | NUMERICS |
| CUDA runtime / illegal access / launch failed | RUNTIME |
| 没有 `passed` / `BENCH_LINE` 契约 | PROTOCOL |
| 16 次压测失败 | STABILITY |

`Failure.report = extract_error_report(raw)`；`Failure.raw` 保留原异常。
`extract_error_report` 的规则原样迁移（numerics 优先、runtime 次之、compile
保留级联错误、无标记取尾部、120 行/400 字符上限）。

### 8.2 5d 修复策略

`execution.repair_guidance()`：

- HANG：挂起模板；
- NUMERICS attempt 1–2：mismatch count + first mismatch，精度/索引/未初始化/同步；
- NUMERICS attempt 3+：止损模板 + async 段（代码含 cp.async/mbarrier/pipeline）
  + accumulation precision；
- RUNTIME attempt 1–2：PTX 约束 → mbarrier/cluster → 动态 smem 48KB →
  launch geometry → OOB/misaligned；
- RUNTIME attempt 3+：全量审计 PTX/屏障/向量化访问；
- COMPILE/LINT：只修具体错误行；
- STABILITY：重复调用故障，修同步/访问模式，不要原样重发；
- PROTOCOL：检查 `passed`/`BENCH_LINE` 输出契约。

### 8.3 Stability stress

- snippet、判定、`STABILITY_FAIL` 常量归 `execution.py`；
- `src/servers/compile.py` 继续调用 `inject_stability_stress`（共享服务行为
  不变），只改 import 路径；
- **注入位置：`int main` 之后、花括号深度 > 0 的第一个
  `launch_gpu_implementation(...)` 语句**。这是按公司材料 §2 修正现行“包住
  每一次 launch”的偏差；不包 bench 循环，避免 ×16 放大导致超时；
- `ncu_driver.cpp` 不注入；
- 标记注释幂等（`STRESS_MARKER`），不依赖注入符号名；
- 判定四条：
  1. `STABILITY_FAIL` → 失败；
  2. 非零退出 + 无校验输出 → 失败；
  3. 非零退出 + 有校验输出 → 通过；
  4. 超时 → 失败。

### 8.4 NCU

`profiling.py`：

- `probe()`：1 指标 `gpu__time_duration.sum`，覆盖全部 kernel，选 top-1；
- `detail()`：30 指标，只采 top-1；`--section=SpeedOfLight`；
- `LaunchFailed` → `--replay-mode application`；
- 时钟：默认锁频，不做标称频率换算；
- 覆盖度注记 + 未采集注记；
- 只返回渲染后的 summary 字符串，不保留原始 metrics（无消费者）；
- `kernel_names`：**保持现有 `find_kernel_names` 正则**
  （`__global__ void name(` ∪ `name<<<`），不做 cuobjdump 交集（P2）；
- `-k` 参数用 `shlex.quote`，覆盖 `<unnamed>::kernel` 场景。

### 8.5 Protocol

`protocol.py` 迁移现有 `utils/protocol.py`：

- `find_kernel_names`（保持正则行为）；
- `find_kernel_launch_header`（driver 契约）；
- `has_passed`；
- `parse_bench_lines`；
- `e2e_geomean`。

`src/servers/compile.py` 的 `find_kernel_launch_header` import 改为
`src.agents.protocol`。

## 9. 迁移计划

### 9.1 旧模块 → 新模块映射

| 旧 | 新 | 处理 |
|---|---|---|
| `opt_agent.py` | `agent.py` + `selection.py` | 重写，删除旧文件 |
| `database.py` | `knowledge.py` + `prompts.py` | 重写：加载/切片/统计/matcher 归知识层，菜单归 prompt 层 |
| `anti_cheat.py` | `knowledge.py` | 重写，JSON 驱动 |
| `code_pitfalls.py` | `knowledge.py` | 重写，JSON 驱动 |
| `evaluator.py` | `execution.py` | 迁移 + 类型化 Failure |
| `ncu_profiler.py` | `profiling.py` | 迁移 |
| `utils/error.py` | `execution.py` | 迁移 |
| `utils/error_report.py` | `execution.py` | 迁移 |
| `utils/stability.py` | `execution.py` | 迁移 + 改为第一个 launch 注入 |
| `utils/protocol.py` | `protocol.py` | 迁移 |
| `utils/services.py` | `adapters.py` | 迁移（不是外层再包一层） |
| `utils/query.py` | `llm.py` | 迁移 |
| `utils/ncu.py` | `profiling.py` | 迁移 |
| `src/servers/*` | 行为不变 | 只改 `compile.py` 的两个 import |
| `scripts/run_optimization.py` | 构造 `KernelAgent` | Phase 4 更新 |
| `scripts/test_llm.py` | `src.agents.llm` | 随 `utils/query.py` 迁移一起改 |

**硬规则：任何文件移动/重命名，必须在同一个 commit 内更新所有引用者**，
包括旧 agent、`src/servers/compile.py` 和 `scripts/*.py`。不允许出现“新模块已
建、旧 import 还指着已删除文件”的中间状态。

### 9.2 分阶段

#### Phase 0 — 基线与冻结

- 打 tag，记录当前 003 smoke 基线（V0 2.1759 ms → V2 0.3681 ms，总 5.91x）；
- 记录 `versions.jsonl`、`optimization_log.jsonl`、`selection_history.txt`、
  `proposals/*.jsonl` 的字段与顺序；
- 确认 §11 的 9 个决策（本版已落定）；
- 不动代码。

验证：基线数据可复现；产物 schema 记录在 `oneshape-arch.md`。

#### Phase 1 — 执行与边界层

- 新建 `protocol.py`、`execution.py`、`profiling.py`、`adapters.py`；
- 从 `utils/` 迁移 `error` / `error_report` / `stability` / `protocol` /
  `services` / `ncu` 的实现；
- 同一 commit 更新 `opt_agent.py`、`evaluator.py`、`ncu_profiler.py`、
  `src/servers/compile.py` 的 import（只改路径，不改逻辑）；
- 稳定性注入改为“第一个 launch”，并加测试；
- fake Compiler / GpuRunner / NcuRunner 单测。

验证：

```text
lint/compile/hang/numerics/runtime/protocol/stability 七类 Failure 都能分类；
5d 分支 attempt 1/2/3 文案正确；
16 次压测四条判定正确；多 launch driver 只包第一个调用；
NCU probe/detail/replay/coverage 测试通过；<unnamed>::kernel 引号测试通过；
python -c "import src.servers.compile" 成功（共享服务 import 未断）。
```

#### Phase 2 — 知识与 prompt 层

- 新建 `knowledge.py`：加载/校验、8/6 段切片、统计、两个 matcher；
- 新建 `prompts.py`：Prompt / InjectionPolicy / 5 个 builder / 菜单渲染；
- 新建 `llm.py`：迁移 `utils/query.py`，加字段与 code fence 解析；
- 同一 commit 更新 `database.py`、`opt_agent.py`、`scripts/test_llm.py` 的
  import；
- `scripts/validate_knowledge.py`。

验证：

```text
19 / 147 / 102 / 30 篇 / 102 策略 / 39 synergy / 85+21 risk / 3 BIND / 6 type
C1–C10 齐全；19 条策略映射与附录 A 一致；12 条 Pitfall 齐全；
四个用户示例 + 额外候选全部命中；compiled 不存在也不影响加载；
generation 只含命中的 C 条；repair 只含 top-2 Pitfall；
repair 不含策略文档/NCU/history/反作弊；launcher 不含 NCU；technique 不含 Pitfall；
所有 builder 的 section 顺序和 policy 表一致；
OPERATOR_TYPE / KERNEL_OPTIMAL / REASON 解析测试通过；prompt char_count 被记录。
```

#### Phase 3 — 编排层与离线回放

- 新建 `selection.py`：measure/route、diagnose、choose、generate、repair loop；
- 新建 `agent.py`：initialize / run / commit；
- 新建 `artifacts.py`：版本、日志、history、proposal、prompt trace；
- fake LLM + fake compiler/GPU 跑通完整循环；
- **离线回放**：固定 003 的 driver/code、预置 NCU CSV、预置 LLM 应答，跑
  `initialize + 2 steps`，断言 prompt section、注入边界、提交/不提交、修复
  循环、`versions.jsonl` 和 `prompts.jsonl` 内容。

验证：

- initialize、commit、no-commit、repair、optimal stop、选型异常回退；
- 离线回放的 prompt 与 policy 表一致，产物字段与 Phase 0 记录一致；
- 不依赖真实 GPU/网络。

#### Phase 4 — 切换入口 + 003 smoke

- `scripts/run_optimization.py` 改用 `KernelAgent`；
- 旧 `SimpleOptimizationAgent` 保留在 git 历史，不再被 import；
- 跑 003，检查：
  - prompt policy 无违规；
  - 修复 prompt 无策略文档；
  - 稳定性无假失败；
  - NCU 正常；
  - 版本链/speedup 与旧基线对比。

验证：完整 003 跑通；至少 1 次 commit；日志和产物齐全。
出问题 revert 切换 commit，旧 agent 仍在。

#### Phase 5 — 021/037 + 删除旧模块 + 文档

- 跑 021、037；先用 `NUM_ITERATIONS=2` 做短 smoke，再按时间跑完整轮；
- 对比版本链、日志、最终 speedup；
- `rg` 确认无旧模块 import 后，删除 §3.2 列表；
- 更新 `oneshape-arch.md` 的模块结构/实现状态/知识库扩展点；
- 在旧 `REFACTOR_PLAN.md` 标注已被 V2 取代；
- 不触碰 `structure.md`。

验证：两个算子跑通；删除 commit 可独立回滚；全量单测通过。

### 9.3 删除标准

旧模块只有同时满足以下条件才删：

1. 新 `KernelAgent` 在 003/021/037 上跑通（021/037 至少短 smoke）；
2. `rg` 无生产 import 指向旧模块；
3. 新单测覆盖旧模块的关键行为（选型、修复、提交、NCU、稳定性）；
4. 删除是独立 commit。

### 9.4 回退

- Phase 4 前不改 `scripts/run_optimization.py`，随时可切回旧 agent；
- Phase 4 用独立 commit 切换入口，出问题 revert 该 commit；
- 旧模块删除单独 commit，便于回滚。

---

## 10. 测试计划

### 10.1 单元测试（stdlib `unittest`，不依赖 GPU/网络）

| 测试 | 内容 |
|---|---|
| `test_knowledge.py` | 计数、8/6 段、excerpt、缺失段报错、加载不依赖 compiled |
| `test_matchers.py` | 19 策略命中；组合并集；未知空；12 Pitfall；top-2；用户四例 |
| `test_prompts.py` | policy 表、section 顺序、注入边界、2 个 golden、char_count |
| `test_execution.py` | 七类 Failure；5d 分支；stability 四判定；第一个 launch 注入；error_report 截取 |
| `test_profiling.py` | probe/detail CSV 解析、top-1、coverage、replay fallback、引号 |
| `test_protocol.py` | BENCH_LINE、passed、kernel 名、launch 头 |
| `test_selection.py` | route 阈值、诊断回退、选型回退、提案落盘、format retry |
| `test_agent_loop.py` | fake LLM/compiler/GPU：initialize、commit、no-commit、repair、optimal |
| `test_offline_replay.py` | 固定 003 转录的完整 initialize + 2 steps |
| `test_artifacts.py` | V{n}/versions/history/proposals/prompt trace 字段与顺序 |

Fake 适配器：

```text
FakeChatModel：按 purpose 返回预设字段或代码块；
FakeCompiler：按输入 code 返回成功/编译错误；
FakeGpuRunner：返回 passed/BENCH_LINE/FAIL/超时；
FakeNcuRunner：返回固定 durations/CSV。
```

### 10.2 Prompt golden

只保留两个：

- `tests/golden/generation_with_cheating.txt`：策略命中反作弊，验证只出现命中 C；
- `tests/golden/repair_with_pitfall.txt`：错误命中 Pitfall，验证无策略文本、
  无 NCU、无 history、top-2。

其余 builder 用 section 级断言（section 名称、顺序、包含/不包含关键字段），
不维护整段 golden。`UPDATE_GOLDEN=1` 更新。

### 10.3 知识库门禁

`scripts/validate_knowledge.py` 作为提交前检查：

```text
19 bottlenecks / 147 entries / 102 unique techniques
102 strategy docs / 30 combination docs
39 synergy / 85 strategy risks / 21 combination risks / 3 BIND / 6 type priors
C1–C10 / 19 strategy mappings
12 pitfalls / regex compile
```

### 10.4 E2E

- 003 完整跑；021/037 先短 smoke；
- 记录 versions.jsonl、run.log、optimization_log.jsonl、prompts.jsonl；
- 验收：
  - 流程完成，至少 1 次 commit；
  - 无稳定性假失败；
  - 无 NCU 采集失败；
  - prompt policy 无违规；
  - 最终 speedup 与基线对比记录（不强制超过旧值）。

### 10.5 验收标准

```text
1. 功能：initialize/run/repair/commit/NCU/stability 全部可用；
2. 边界：作弊只在 generation、陷阱只在 repair、修复无策略文本；
3. 知识：19/102/30/39/85/21/3/6 计数正确；
4. 代码：旧模块删除后无 import 残留；
5. 实验：003 + 021/037 跑通并留日志；
6. 测试：unittest 全绿，离线回放通过。
```

---

## 11. 九个决策（已定，不再保留选项）

### 决策 1 — 包结构

**在 `src/agents/` 内做 10 个平铺模块，不建子包，不新建 `src/kernel_agent/`。**

理由：项目 5310 行、单入口、单开发者；真正的可维护性来自 `opt_agent.py` /
`database.py` 的职责拆分，而不是目录层级。10 个模块每个 150–650 行，足够内聚；
8 个子包 / 40 个文件只会增加跳转和循环 import。迁移后入口只改一次 import。

### 决策 2 — 知识库运行时

**启动时一次性加载 JSON + markdown，严格校验，失败即报错；不生成
`compiled/*.json`，不维护 manifest/hash，不新增构建阶段。**

理由：编译产物会制造第二份 source of truth 和“忘记重建”的漂移；文档解析代码
并不会消失，只是从运行时搬到构建时。实验以小时计，几十毫秒的启动解析没有
意义；真正的风险是“格式变了但静默丢数据”，严格校验直接解决。
`scripts/validate_knowledge.py` 只做同一个 `load()` 的薄 CLI。

### 决策 3 — 稳定性压测注入位置

**只包 `int main` 之后、花括号深度 > 0 的第一个
`launch_gpu_implementation(...)` 调用；`ncu_driver.cpp` 不注入。**

理由：公司 `stability_stress.md` §2 明确写的是第一个 launch 语句；现行代码包住
每一次调用，会把 bench 循环再 ×16，既放大耗时又可能触发 120s 超时。重复调用
故障是“同一调用点重复执行”暴露的，第一个调用点重复 16 次足够；默认校验趟仍
只跑 1 次，不影响有状态 kernel 的 golden 对比。这是本轮唯一有意的行为修正，
必须有测试覆盖多 launch driver。

### 决策 4 — `diagnosis_method` 口径

**按证据类型定档，不追 2/2/15 的计数：**

| method | 瓶颈 |
|---|---|
| `code` | `high_level_inefficiency`、`api_overhead_dominant`、`transfer_bandwidth_limited` |
| `code+ncu` | `insufficient_parallelism`、`thread_divergence_high`、`wave_quantization` |
| `ncu` | 其余 13 个（含 `instruction_mix_suboptimal`） |

合计 **3 code / 3 code+ncu / 13 ncu**。

理由：`company_database.json` 和 `upstream_bottlenecks.json` 都没有
`diagnosis_method` 字段，12 份材料里也没有“2/2/15”这个计数；为凑数把
`instruction_mix_suboptimal` 改成 code 会允许 LLM 在没有 NCU 的情况下选择
一个本质上是 NCU 信号的类别；把两个 launcher 瓶颈改成 ncu 更矛盾——host 侧
开销不是 NCU 能诊断的，launcher 路由靠的是 measured split + code。分档应服务
于“该类别需要什么证据”，而不是统计表好看。

### 决策 5 — 组合策略是否展开作弊历史

**展开：组合的 C 条 = 成员策略 C 编号的并集；标题明确标注“继承自成员策略，
组合本身未单独审计”；单策略仍按附录 A 精确匹配。**

理由：30 个组合占菜单的 23%，其中多个组合含有明确审计记录的成员
（`ampere_3xtf32_gemm` → C9，`algorithmic_changes` → C2/C4/C9，
`compression_techniques` → C1/C4）。并集是从审计数据确定性推导的，不是发明
数据；标注“继承、未单独审计”保持“标签是伪装、不是因果”的原意，不产生新禁令。
不展开会让组合成为反作弊提示的盲区，收益远大于多出的几行代码。

### 决策 6 — `strategy_measured_errors.md` 使用深度

**只用于 Pitfall 的 `exact` / `regex` / `priority`，不把首次尝试失败率注入
策略菜单或选型 prompt。**

理由：该文档的四种口径（风险画像、首次尝试失败率、编译失败计数、具体错误串）
明确“不可相加”；首次尝试失败率只覆盖 11 篇策略 / 10 篇组合，n 的口径与风险
画像不同。菜单里的 risk line 已经有 numerics/compile/cuda 三个可比较的比例；
再塞一个不可比的百分比，LLM 没有可执行的使用规则，只会增加选择噪声。错误串
和计数则正是 Pitfall 签名与优先级的依据。

### 决策 7 — P2 是否本轮做

**不做。本轮只做 Phase 0–5 的核心；P2 在 003/021/037 e2e 通过后单独评审。**

P2 清单（本轮明确不实现）：

- launcher share prior / 连续未提交 escalation；
- `cuobjdump -symbols ∩ __global__` 的 kernel 名解析；
- `PromptBudget` 自动裁剪；
- 确定性 BIND 判定；
- 5 个 builder 的全量 golden。

理由：这些点都没有对应的失败证据；先拿到真实 e2e 的 prompt 大小、NCU 覆盖和
选型行为，再决定是否值得做。核心的注入边界、知识校验、修复契约不能等。

### 决策 8 — LLM 提案是否保留

**保留，行为不变：`PROPOSED_BOTTLENECK` / `PROPOSED_STRATEGY` 仍落盘到
`proposals/*.jsonl`，仍可在本轮使用提案名，但不自动修改知识库。**

理由：这是现有功能，代码量小，产出的提案是后续知识库迭代的真实数据；自动
写回会让一次实验污染全局知识库，风险不可控。保持“提案是数据，不是配置”。

### 决策 9 — 稳定性注入归属

**snippet、判定、`STABILITY_FAIL` 常量归 `execution.py`；
`src/servers/compile.py` 改为
`from src.agents.execution import inject_stability_stress`，服务行为不变。**

理由：稳定性判定是业务逻辑，不属于 HTTP 编译服务；但注入必须发生在编译服务
拼文件时，所以保留调用点、只搬实现。移动和 import 更新必须同一 commit，
并用 `python -c "import src.servers.compile"` 做门禁。

---

## 12. 明确不做的事

- 不实现多 shape 分桶、`bucket_files`、`partition.json`、重分桶、桶内几何平均、
  桶文件文本合并；
- 不实现 `build_bucket_arm_prompt`、`SHAPE→BUCKET` 映射、桶前缀契约、
  “一个桶一个实现”、早停投票；
- 不修改 `structure.md`；
- 不修改 driver 协议、编译/GPU 服务协议、输出目录布局、提交判据；
- 不重写 102 篇策略/30 篇组合文档；
- 不生成 `compiled/*.json`，不维护 manifest/hash；
- 不新增 `meta.json` 或其他现状不存在的产物；
- 不把 `strategy_measured_errors.md` 的首次尝试失败率塞进菜单；
- 不在本轮做 P2（launcher prior/escalation、cuobjdump、prompt budget、
  确定性 BIND、全量 golden）；
- 不在本轮顺手改 launcher 路由阈值（20% 是单 shape 设计）。

---

## 13. 开工与验收

决策已在本版落定，不再需要逐条确认。开工顺序按 §9.2：

1. Phase 0 记录基线；
2. Phase 1 执行层 + 原子 import；
3. Phase 2 知识/prompt；
4. Phase 3 编排 + 离线回放；
5. Phase 4 切换 003；
6. Phase 5 021/037 + 删除 + 文档。

每个 Phase 的验证项必须全部通过才进入下一个 Phase；任何一步失败，先看日志，
不跳过。


